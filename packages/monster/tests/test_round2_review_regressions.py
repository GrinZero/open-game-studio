#!/usr/bin/env python3
"""Automated regression tests for ALL 9 Round 2 convergence-review findings.

Each test reproduces the exact counterexample from `/tmp/ogs-monster-round2-task_426bb9ce29a7.md`
without contacting paid Colab/GPU runtimes or mutating global user state.
"""

from __future__ import annotations

import errno
import http.server
import importlib.util
import json
import os
import subprocess
import sys
import tempfile
import threading
import time
import types
import unittest
from pathlib import Path
from unittest.mock import patch

PACKAGE_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = PACKAGE_ROOT.parents[1]
for rel in ("worker", "integration", "scripts", "skills/monster-workflow/scripts"):
    p = str(PACKAGE_ROOT / rel)
    if p not in sys.path:
        sys.path.insert(0, p)


def _load_module(name: str, rel_path: str):
    spec = importlib.util.spec_from_file_location(name, PACKAGE_ROOT / rel_path)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


class Round2ReviewRegressionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.tp = _load_module("r2_task_progress", "worker/task_progress.py")
        cls.pr = _load_module("r2_pipeline_runner", "worker/pipeline_runner.py")
        cls.client_mod = _load_module("r2_monster_client", "integration/monster_client.py")
        cls.guard_mod = _load_module("r2_sop_guard", "skills/monster-workflow/scripts/sop_colab_guard.py")
        cls.env_mod = _load_module("r2_monster_env", "scripts/monster_env.py")

    def _fresh_server(self, suffix: str):
        mod = _load_module(f"r2_worker_server_{suffix}_{time.time_ns()}", "worker/colab_g4_worker_server.py")
        mod.GUARD.stopped = True
        mod.GUARD.busy = False
        mod.GUARD.accepting_jobs = True
        mod.GUARD.exclusive_boot = True
        mod.GUARD.shutdown_state = "ONLINE"
        mod.ASYNC_JOBS.clear()
        mod.ASYNC_CANCEL_CTXS.clear()
        mod._PERSIST_HIGH_WATER.clear()
        mod._reset_progress_throttle_cache()
        return mod

    # ------------------------------------------------------------------
    # Item 1 (New P0): Production `exam_frames/exam_0000.jpg` layout, reuse, missing frame fail-fast, & cancel
    # ------------------------------------------------------------------
    def test_r2_01_production_exam_frames_first_run_reuse_missing_frame_and_cancel(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            drive = root / "drive"
            work = root / "work"
            m_drive = drive / "monsters" / "wolf_prod"
            m_work = work / "work" / "wolf_prod"
            m_drive.mkdir(parents=True, exist_ok=True)
            (m_drive / "rigged_pruned.blend").write_bytes(b"blend_prod")
            (m_drive / "studio_rig_meta.json").write_text(json.dumps({"bones": {"ROOT": {}}}), encoding="utf-8")
            (m_drive / "dinov2_head.pt").write_bytes(b"ckpt_prod")

            modes_seen: list[str] = []

            def prod_render_and_run(cmd, *, drop_frame_idx: int | None = None):
                mode = cmd[cmd.index("--mode") + 1]
                modes_seen.append(mode)
                if mode == "render_exam":
                    out_dir = Path(cmd[cmd.index("--out_dir") + 1])
                    frames_dir = out_dir / "exam_frames"
                    frames_dir.mkdir(parents=True, exist_ok=True)
                    gt_frames = []
                    for i in range(4):
                        fname = f"exam_{i:04d}.jpg"
                        if drop_frame_idx != i:
                            (frames_dir / fname).write_bytes(f"JPEG_{i}".encode("utf-8"))
                        gt_frames.append({"frame": i, "image": fname, "bones": {"ROOT": {}}})
                    (out_dir / "exam_gt.json").write_text(json.dumps({"frames": gt_frames}), encoding="utf-8")
                elif mode == "exam":
                    ex_dir = Path(cmd[cmd.index("--exam_dir") + 1])
                    # Verify real dinov2_pose_trainer.py path works: exam_dir / "exam_frames" / item["image"]!
                    gt = json.loads((ex_dir / "exam_gt.json").read_text(encoding="utf-8"))
                    for item in gt["frames"]:
                        img_p = ex_dir / "exam_frames" / item["image"]
                        self.assertTrue(img_p.is_file(), f"Trainer expects {img_p} to exist!")
                    Path(cmd[cmd.index("--out_json") + 1]).write_text(
                        json.dumps({"exam_passed": True, "mpjre_deg": 1.2}), encoding="utf-8"
                    )
                    (ex_dir / "exam_pred_traj.json").write_text(
                        json.dumps({"frames": [0, 1, 2, 3], "nonce": time.time_ns()}), encoding="utf-8"
                    )
                elif mode == "bake_ik":
                    Path(cmd[cmd.index("--out_glb") + 1]).write_bytes(b"GLB_PROD")
                elif mode == "verify_exam_glb":
                    Path(cmd[cmd.index("--out_report") + 1]).write_text(
                        json.dumps(
                            {
                                "glb_roundtrip_verified": True,
                                "exam_passed": True,
                                "baked_glb": "stage4_reexam_fixed.glb",
                            }
                        ),
                        encoding="utf-8",
                    )

            with patch.object(self.pr, "DRIVE_ROOT", drive), patch.object(self.pr, "WORK_ROOT", work):
                # 1. First run on fresh WORK with real `exam_frames/exam_0000..0003.jpg` succeeds!
                rep1 = self.pr.reexam_existing_monster("wolf_prod", rerender_exam=True, run_cmd_fn=prod_render_and_run)
                self.assertTrue(rep1["verification_complete"])
                self.assertTrue(rep1["quality_gate_passed"])
                self.assertEqual(modes_seen, ["render_exam", "exam", "bake_ik", "verify_exam_glb"])
                self.assertTrue((m_work / "studio_exam" / "exam_frames" / "exam_0003.jpg").is_file())

                # 2. Second run (solver-only change) reuses compatible `exam_frames/` with 0 render_exam!
                modes_seen.clear()
                with patch.dict(os.environ, {"MONSTER_SOLVER_FINGERPRINT_SALT": "solver_v2"}):
                    rep2 = self.pr.reexam_existing_monster(
                        "wolf_prod", rerender_exam=False, run_cmd_fn=prod_render_and_run
                    )
                self.assertTrue(rep2["reused_exam_frames"])
                self.assertTrue(rep2["verification_complete"])
                self.assertEqual(modes_seen, ["exam", "bake_ik", "verify_exam_glb"])

                # 3. Missing 1 frame during re-render -> MUST fail fast immediately (NO fallback to stale studio_exam, 0 exam calls!)
                modes_seen.clear()
                rep_miss = self.pr.reexam_existing_monster(
                    "wolf_prod",
                    rerender_exam=True,
                    run_cmd_fn=lambda cmd: prod_render_and_run(cmd, drop_frame_idx=2),
                )
                self.assertFalse(rep_miss["verification_complete"])
                self.assertEqual(rep_miss["execution_status"], "failed")
                self.assertEqual(
                    modes_seen, ["render_exam"], "Must NOT run exam inference after frame validation fails!"
                )
                self.assertIn("missing_exam_frame:exam_frames/exam_0002.jpg", rep_miss["reuse_reason"])

                # 4. Mid-render cancellation propagates cleanly without corrupting previous verified frames.
                class _CancelErr(RuntimeError):
                    pass

                def cancel_mid_render(cmd):
                    mode = cmd[cmd.index("--mode") + 1]
                    if mode == "render_exam":
                        out_dir = Path(cmd[cmd.index("--out_dir") + 1])
                        (out_dir / "exam_frames").mkdir(parents=True, exist_ok=True)
                        (out_dir / "exam_frames" / "exam_0000.jpg").write_bytes(b"HALF")
                        raise _CancelErr("cancelled_mid_render")

                with self.assertRaises(_CancelErr):
                    self.pr.reexam_existing_monster("wolf_prod", rerender_exam=True, run_cmd_fn=cancel_mid_render)
                self.assertEqual((m_work / "studio_exam" / "exam_frames" / "exam_0000.jpg").read_bytes(), b"JPEG_0")

    # ------------------------------------------------------------------
    # Item 2 (P0 #2): After single EIO recovers, first RPC being `cancel` MUST NOT overwrite Drive `completed`
    # ------------------------------------------------------------------
    def test_r2_02_eio_recovery_first_rpc_cancel_never_overwrites_drive_completed(self):
        server = self._fresh_server("r2_02")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            drive = root / "drive"
            work = root / "work"
            jid = "mjob_r2_02_cancel"
            local_job = work / "runtime" / "jobs" / f"{jid}.json"
            drive_job = drive / "runtime" / "jobs" / f"{jid}.json"
            local_job.parent.mkdir(parents=True, exist_ok=True)
            drive_job.parent.mkdir(parents=True, exist_ok=True)

            # Old boot WORK has queued/seq=3; Drive has completed/seq=4 with result="OK"!
            local_job.write_text(
                json.dumps(
                    {
                        "job_id": jid,
                        "job_type": "reexam_only",
                        "monster_id": "wolf_01",
                        "attempt": 1,
                        "seq": 3,
                        "status": "queued",
                        "stage": "queued",
                        "worker_boot_id": "boot_old",
                        "created_at": "2026-12-31T00:00:00+08:00",
                        "updated_unix": 100.0,
                    }
                ),
                encoding="utf-8",
            )
            drive_job.write_text(
                json.dumps(
                    {
                        "job_id": jid,
                        "job_type": "reexam_only",
                        "monster_id": "wolf_01",
                        "attempt": 1,
                        "seq": 4,
                        "status": "completed",
                        "stage": "awaiting_reexam_review",
                        "overall_pct": 100.0,
                        "result": "OK",
                        "worker_boot_id": "boot_old",
                        "created_at": "2026-12-31T00:00:00+08:00",
                        "updated_unix": 200.0,
                    }
                ),
                encoding="utf-8",
            )

            real_read = server.read_json_detailed
            drive_reads = {"n": 0}
            eio_once = {"armed": True}

            def flaky_read(path: Path):
                if path.resolve() == drive_job.resolve():
                    drive_reads["n"] += 1
                    if eio_once["armed"] and drive_reads["n"] == 2:
                        eio_once["armed"] = False
                        return {
                            "path": str(path),
                            "state": "unreadable",
                            "data": None,
                            "error": f"OSError: [Errno {errno.EIO}] Input/output error",
                        }
                return real_read(path)

            with (
                patch.object(server, "DRIVE_ROOT", drive),
                patch.object(server, "WORK_ROOT", work),
                patch.object(server, "read_json_detailed", side_effect=flaky_read),
            ):
                summary = server.reconcile_persisted_state_on_startup()
                self.assertIn(jid, summary["unverified_read_jobs"])

                # Storage has now recovered; FIRST RPC is api_cancel_job (NOT api_poll_job)!
                cancel_resp = json.loads(server.api_cancel_job(jid))
                self.assertEqual(cancel_resp["status"], "completed")
                self.assertEqual(cancel_resp["result"], "OK")
                self.assertEqual(cancel_resp["cancel_ack"], "already_terminal")
                self.assertFalse(cancel_resp["cancel_confirmed"])

                # Drive file MUST remain untouched completed with result="OK"!
                drive_after = json.loads(drive_job.read_text(encoding="utf-8"))
                self.assertEqual(drive_after["status"], "completed")
                self.assertEqual(drive_after["result"], "OK")

    # ------------------------------------------------------------------
    # Item 3 (P0 #3): Autonomous lease renewal during poll-only long job + ownership-loss fencing
    # ------------------------------------------------------------------
    def test_r2_03_two_independent_workers_short_ttl_poll_only_autonomously_renews_and_fences_after_loss(self):
        old_w = self._fresh_server("r2_03_old")
        new_w = self._fresh_server("r2_03_new")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            drive = root / "drive"
            work_old = root / "work_old"
            work_new = root / "work_new"
            reg_path = drive / "runtime" / "endpoint_registry.json"

            job_release = threading.Event()
            job_started = threading.Event()

            def slow_anim(cmd, *, cancel_ctx=None, env=None, cwd=None):
                job_started.set()
                job_release.wait(timeout=3.0)
                return None

            try:
                with (
                    patch.object(old_w, "DRIVE_ROOT", drive),
                    patch.object(old_w, "WORK_ROOT", work_old),
                    patch.object(old_w, "BOOT_LEASE_TTL_SEC", 0.25),
                    patch.object(old_w, "_run_managed_subprocess", side_effect=slow_anim),
                    patch.object(new_w, "DRIVE_ROOT", drive),
                    patch.object(new_w, "WORK_ROOT", work_new),
                    patch.object(new_w, "BOOT_LEASE_TTL_SEC", 0.25),
                ):
                    # Old Worker registers lease -> starts autonomous background renewer!
                    old_w.register_boot_lease({"url": "https://old.example", "token": "t1"}, drive_root=drive)
                    sub = json.loads(
                        old_w.api_submit_job(
                            "generate_actions_batch", "wolf_01", json.dumps({"actions_csv": "idle:loop"})
                        )
                    )
                    jid = sub["job_id"]
                    self.assertTrue(job_started.wait(timeout=2.0))

                    # Caller ONLY polls every 0.1s for 0.55s (> 2x 0.25s TTL!) with ZERO external heartbeats!
                    for _ in range(5):
                        time.sleep(0.11)
                        polled = json.loads(old_w.api_poll_job(jid))
                        self.assertEqual(polled["status"], "running")

                    # New Worker starts while old Worker is still running -> MUST see old Worker's autonomously renewed lease!
                    new_rec = new_w.reconcile_persisted_state_on_startup()
                    self.assertFalse(new_rec["exclusive_boot"])
                    self.assertFalse(new_w.GUARD.accepting_jobs)
                    self.assertEqual(new_rec["interrupted_jobs"], [])
                    drive_job = drive / "runtime" / "jobs" / f"{jid}.json"
                    self.assertEqual(json.loads(drive_job.read_text(encoding="utf-8"))["status"], "running")

                    # Now simulate new Worker legitimately taking ownership (e.g. old lease stopped & new boot registered).
                    old_w.stop_boot_lease_renewer()
                    new_w.GUARD.exclusive_boot = True
                    new_w.GUARD.accepting_jobs = True
                    reg_path.write_text(
                        json.dumps(
                            {
                                "status": "ONLINE",
                                "worker_boot_id": new_w.WORKER_BOOT_ID,
                                "started_at": time.time(),
                                "last_heartbeat_unix": time.time(),
                                "lease_expires_unix": time.time() + 10.0,
                            }
                        ),
                        encoding="utf-8",
                    )
                    # Mark Drive job as failed by new owner.
                    new_w_rec = new_w.reconcile_persisted_state_on_startup()
                    self.assertTrue(new_w_rec["exclusive_boot"])
                    self.assertIn(jid, new_w_rec["interrupted_jobs"])
                    self.assertEqual(json.loads(drive_job.read_text(encoding="utf-8"))["status"], "failed")

                    # Old Worker MUST immediately fence on heartbeat AND reject new job submits!
                    hb_old = json.loads(old_w.api_heartbeat())
                    self.assertFalse(hb_old["accepting_jobs"])
                    self.assertFalse(hb_old["exclusive_boot"])
                    rej_old = json.loads(old_w.api_submit_job("noop", "wolf_02", "{}"))
                    self.assertEqual(rej_old["status"], "rejected")
                    self.assertEqual(rej_old["error"], "worker_non_exclusive_read_only")

                    # Release old Worker's running job -> old Worker MUST NOT overwrite Drive's `failed` with `completed`!
                    job_release.set()
                    deadline = time.time() + 3.0
                    while time.time() < deadline:
                        if old_w.ASYNC_JOBS[jid]["status"] in ("completed", "failed"):
                            break
                        time.sleep(0.02)
                    self.assertEqual(json.loads(drive_job.read_text(encoding="utf-8"))["status"], "failed")
            finally:
                job_release.set()
                old_w.stop_boot_lease_renewer()
                new_w.stop_boot_lease_renewer()

    # ------------------------------------------------------------------
    # Item 4 (P0 #5): Action batch unapproved / WORK-only / terminal double-write fail / lease EIO / CLI null+null => 0 unassign
    # ------------------------------------------------------------------
    def test_r2_04_post_job_and_cli_shutdown_block_unapproved_work_only_persist_fail_lease_eio_and_null_null(self):
        server = self._fresh_server("r2_04")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            drive = root / "drive"
            work = root / "work"
            m_drive = drive / "monsters" / "wolf_01"
            m_work = work / "work" / "wolf_01"
            (m_drive / "animations").mkdir(parents=True, exist_ok=True)
            (m_drive / "animations" / "idle_animated.glb").write_bytes(b"GLB")
            (m_work / "actions" / "idle").mkdir(parents=True, exist_ok=True)
            (m_work / "actions" / "idle" / "joints_3d_traj.json").write_text("{}", encoding="utf-8")

            unassign_calls = {"n": 0}
            orig_sd = server.GUARD.request_safe_shutdown

            def tracked_sd(*args, **kwargs):
                kwargs.setdefault(
                    "external_unassign_fn", lambda: unassign_calls.__setitem__("n", unassign_calls["n"] + 1)
                )
                return orig_sd(*args, **kwargs)

            with (
                patch.object(server, "DRIVE_ROOT", drive),
                patch.object(server, "WORK_ROOT", work),
                patch.object(server.GUARD, "request_safe_shutdown", side_effect=tracked_sd),
                patch.object(server, "_run_managed_subprocess", return_value=None),
            ):
                # (a) Async generate_actions_batch with auto_shutdown_after=True & NO final_batch approval -> 0 unassign!
                sub = json.loads(
                    server.api_submit_job(
                        "generate_actions_batch",
                        "wolf_01",
                        json.dumps({"actions_csv": "idle:loop", "auto_shutdown_after": True}),
                    )
                )
                jid = sub["job_id"]
                deadline = time.time() + 3.0
                while time.time() < deadline:
                    if json.loads(server.api_poll_job(jid))["status"] == "completed":
                        break
                    time.sleep(0.02)
                self.assertEqual(unassign_calls["n"], 0)

                # Write approved final_batch ledger for (b) and (c) tests!
                (m_drive / "audit_ledger.json").write_text(
                    json.dumps(
                        {
                            "gates": {
                                "final_batch": {
                                    "status": "approved",
                                    "user_decision": "approved",
                                    "clips": {"idle": {"decision": "approved"}},
                                }
                            }
                        }
                    ),
                    encoding="utf-8",
                )

                # (b) Sync bake_glb_on_cloud=False with trajectories ONLY in WORK (no Drive archive) -> 0 unassign!
                server.api_generate_actions_batch("wolf_01", "idle:loop", False, auto_shutdown_after=True)
                self.assertEqual(unassign_calls["n"], 0)

                # (c) Sync with Drive GLB + approved final_batch, but terminal job persist fails on BOTH roots -> 0 unassign!
                real_persist = server._persist_job_record

                def fail_completed_persist(rec, **kwargs):
                    if rec.get("status") == "completed":
                        return {"ok": False, "durability": "failed", "warnings": ["both_failed"]}
                    return real_persist(rec, **kwargs)

                with patch.object(server, "_persist_job_record", side_effect=fail_completed_persist):
                    server.api_generate_actions_batch("wolf_01", "idle:loop", True, auto_shutdown_after=True)
                self.assertEqual(unassign_calls["n"], 0)

                # (d) Lease file EIO on read -> 0 unassign!
                lease_file = drive / "runtime" / "active_sessions.json"
                lease_file.parent.mkdir(parents=True, exist_ok=True)
                lease_file.write_text(json.dumps({"sessions": {"other": {"status": "ACTIVE"}}}), encoding="utf-8")
                real_read = server.read_json_detailed

                def lease_eio(path: Path):
                    if path.resolve() == lease_file.resolve():
                        return {"path": str(path), "state": "unreadable", "data": None, "error": "OSError: EIO"}
                    return real_read(path)

                with patch.object(server, "read_json_detailed", side_effect=lease_eio):
                    sd_eio = json.loads(
                        server.api_shutdown(
                            json.dumps(
                                {
                                    "reason": "final_batch_approved",
                                    "stage_gate_verified": True,
                                    "archive_verified": True,
                                }
                            )
                        )
                    )
                self.assertFalse(sd_eio["allowed"])
                self.assertEqual(unassign_calls["n"], 0)

                # (e) Direct CLI null/null request -> 0 unassign on BOTH server api_shutdown AND MonsterClient.shutdown!
                lease_file.unlink()
                sd_null = json.loads(
                    server.api_shutdown(
                        json.dumps(
                            {
                                "reason": "local_scheduler_explicit_shutdown",
                                "stage_gate_verified": None,
                                "archive_verified": None,
                            }
                        )
                    )
                )
                self.assertFalse(sd_null["allowed"])
                self.assertEqual(unassign_calls["n"], 0)

                cli = object.__new__(self.client_mod.MonsterClient)
                cli._last_heartbeat = {"worker_boot_id": server.WORKER_BOOT_ID}
                cli._capabilities = {"verified_shutdown": True}
                cli._client = types.SimpleNamespace(
                    predict=lambda *a, api_name="": (
                        json.dumps(
                            {
                                "status": "READY",
                                "active_job_count": 0,
                                "queued_job_count": 0,
                                "worker_boot_id": server.WORKER_BOOT_ID,
                            }
                        )
                        if api_name == "/heartbeat"
                        else (_ for _ in ()).throw(
                            AssertionError("Client must block null/null before calling /shutdown!")
                        )
                    )
                )
                cli_res = cli.shutdown(reason="local_scheduler_explicit_shutdown", drive_root=drive)
                self.assertFalse(cli_res["allowed"])

    # ------------------------------------------------------------------
    # Item 5 (P0 #7): Pre-POST ComfyUI client_id registration + sync unverified cancel re-verify to cancelled
    # ------------------------------------------------------------------
    def test_r2_05_comfyui_pre_post_submitting_cancel_unverified_and_sync_reverify_to_cancelled(self):
        server = self._fresh_server("r2_05")
        post_received = threading.Event()
        hold_post_response = threading.Event()
        comfy_state = {"running": [], "ignore_interrupt": True}

        class SlowPromptComfyHandler(http.server.BaseHTTPRequestHandler):
            def log_message(self, format, *args):
                return

            def do_GET(self):
                if self.path == "/queue":
                    body = json.dumps(
                        {
                            "queue_running": [
                                [0, item["pid"], {}, {"client_id": item["cid"]}, []] for item in comfy_state["running"]
                            ],
                            "queue_pending": [],
                        }
                    ).encode("utf-8")
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.end_headers()
                    self.wfile.write(body)
                else:
                    self.send_response(404)
                    self.end_headers()

            def do_POST(self):
                length = int(self.headers.get("Content-Length", "0") or 0)
                raw = self.rfile.read(length) if length else b"{}"
                if self.path == "/prompt":
                    req_obj = json.loads(raw.decode("utf-8"))
                    comfy_state["running"].append({"pid": "pid_inflight_1", "cid": req_obj.get("client_id")})
                    post_received.set()
                    # Hold HTTP response until test releases (simulates cancel arriving BEFORE prompt_id returned!)
                    hold_post_response.wait(timeout=5.0)
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.end_headers()
                    self.wfile.write(json.dumps({"prompt_id": "pid_inflight_1"}).encode("utf-8"))
                elif self.path == "/interrupt":
                    if not comfy_state["ignore_interrupt"]:
                        comfy_state["running"].clear()
                    self.send_response(200)
                    self.end_headers()
                    self.wfile.write(b"{}")
                else:
                    self.send_response(404)
                    self.end_headers()

        httpd = http.server.ThreadingHTTPServer(("127.0.0.1", 0), SlowPromptComfyHandler)
        comfy_url = f"http://127.0.0.1:{httpd.server_port}"
        threading.Thread(target=httpd.serve_forever, daemon=True).start()
        try:
            with tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                drive = root / "drive"
                work = root / "work"

                # Real child Python script invoking production pipeline_runner.submit_minimax_h3_comfy_job
                # (with lightweight stdlib urllib requests shim so it runs in both system Python 3.15 & venv 3.13!).
                idle_png = root / "idle_split.png"
                idle_png.write_bytes(b"\x89PNG\r\n\x1a\nFAKEPNG")
                comfy_dir = root / "fake_comfy"
                (comfy_dir / "input").mkdir(parents=True, exist_ok=True)
                child_code = (
                    "import json, os, sys, types, urllib.request\n"
                    "from pathlib import Path\n"
                    f"sys.path.insert(0, {str(PACKAGE_ROOT / 'worker')!r})\n"
                    "class _Resp:\n"
                    "    def __init__(self, code, text): self.status_code=code; self.ok=(200<=code<300); self.text=text\n"
                    "    def json(self): return json.loads(self.text)\n"
                    "    def raise_for_status(self):\n"
                    "        if not self.ok: raise RuntimeError(self.text)\n"
                    "def _post(url, json=None, timeout=30, **kw):\n"
                    "    import json as _j\n"
                    "    data = _j.dumps(json).encode('utf-8') if json is not None else b''\n"
                    "    req = urllib.request.Request(url, data=data, headers={'Content-Type':'application/json'}, method='POST')\n"
                    "    with urllib.request.urlopen(req, timeout=timeout) as r: return _Resp(r.status, r.read().decode('utf-8'))\n"
                    "def _get(url, timeout=30, **kw):\n"
                    "    with urllib.request.urlopen(url, timeout=timeout) as r: return _Resp(r.status, r.read().decode('utf-8'))\n"
                    "sys.modules['requests'] = types.SimpleNamespace(post=_post, get=_get)\n"
                    "import pipeline_runner as pr\n"
                    f"pr.COMFY_URL = {comfy_url!r}\n"
                    f"pr.COMFY_DIR = Path({str(comfy_dir)!r})\n"
                    "pr.ensure_comfyui_server_running = lambda *a, **k: None\n"
                    f"pr.submit_minimax_h3_comfy_job(Path({str(idle_png)!r}), 'walk', True, 42, Path(os.environ['MONSTER_WORK_ROOT']) / 'out.mp4')\n"
                )

                # Part A: Async job cancelled BEFORE /prompt returns prompt_id -> MUST stay cancelling/unverified!
                with (
                    patch.object(server, "DRIVE_ROOT", drive),
                    patch.object(server, "WORK_ROOT", work),
                    patch.object(server, "COMFY_URL", comfy_url),
                ):
                    orig_run_sub = server._run_managed_subprocess

                    def redirect_to_child(cmd, *, cancel_ctx=None, env=None, cwd=None):
                        return orig_run_sub([sys.executable, "-c", child_code], cancel_ctx=cancel_ctx, env=env, cwd=cwd)

                    with patch.object(server, "_run_managed_subprocess", side_effect=redirect_to_child):
                        sub = json.loads(
                            server.api_submit_job(
                                "generate_actions_batch",
                                "wolf_01",
                                json.dumps({"actions_csv": "walk:loop"}),
                            )
                        )
                        jid = sub["job_id"]
                        self.assertTrue(post_received.wait(timeout=4.0))
                        # Cancel BEFORE /prompt returns prompt_id!
                        server.api_cancel_job(jid)
                        deadline = time.time() + 5.0
                        polled = {}
                        while time.time() < deadline:
                            polled = json.loads(server.api_poll_job(jid))
                            if polled.get("cancel_ack") == "cancel_unverified_external_service":
                                break
                            time.sleep(0.05)
                        self.assertEqual(polled["status"], "cancelling")
                        self.assertFalse(polled["cancel_confirmed"])
                        self.assertEqual(polled["cancel_ack"], "cancel_unverified_external_service")

                        # Now ComfyUI stops pid_inflight_1 -> next poll confirms cancelled!
                        comfy_state["ignore_interrupt"] = False
                        confirmed = json.loads(server.api_poll_job(jid))
                        self.assertEqual(confirmed["status"], "cancelled")
                        self.assertTrue(confirmed["cancel_confirmed"])

                    # Part B: Sync api_generate_actions_batch uses identical cancel_ack & re-verifies via poll!
                    post_received.clear()
                    comfy_state["running"].clear()
                    comfy_state["ignore_interrupt"] = True
                    sync_err: list[BaseException] = []

                    def _run_sync():
                        try:
                            with patch.object(server, "_run_managed_subprocess", side_effect=redirect_to_child):
                                server.api_generate_actions_batch("wolf_01", "walk:loop")
                        except BaseException as exc:
                            sync_err.append(exc)

                    t_sync = threading.Thread(target=_run_sync, daemon=True)
                    t_sync.start()
                    self.assertTrue(post_received.wait(timeout=4.0))
                    sync_jid = next(k for k in server.ASYNC_JOBS if k.startswith("msync_"))
                    server.api_cancel_job(sync_jid)
                    t_sync.join(timeout=5.0)
                    self.assertTrue(sync_err and isinstance(sync_err[0], server.JobCancelledError))

                    p_unver = json.loads(server.api_poll_job(sync_jid))
                    self.assertEqual(p_unver["status"], "cancelling")
                    self.assertFalse(p_unver["cancel_confirmed"])
                    self.assertEqual(p_unver["cancel_ack"], "cancel_unverified_external_service")

                    comfy_state["ignore_interrupt"] = False
                    p_done = json.loads(server.api_poll_job(sync_jid))
                    self.assertEqual(p_done["status"], "cancelled")
                    self.assertTrue(p_done["cancel_confirmed"])
        finally:
            hold_post_response.set()
            httpd.shutdown()
            httpd.server_close()

    # ------------------------------------------------------------------
    # Item 6 (P0 #8): Sync api_reexam_only cancelled while waiting on GPU lock transitions cleanly to cancelled
    # ------------------------------------------------------------------
    def test_r2_06_sync_reexam_cancelled_while_waiting_on_gpu_lock_transitions_to_cancelled_and_unblocks_shutdown(self):
        server = self._fresh_server("r2_06")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            drive = root / "drive"
            work = root / "work"
            with patch.object(server, "DRIVE_ROOT", drive), patch.object(server, "WORK_ROOT", work):
                # Hold GUARD.lock in main thread & write Job 1 global progress
                server.GUARD.lock.acquire()
                try:
                    server.GUARD.busy = True
                    server.write_task_progress(
                        monster_id="wolf_holder",
                        job_id="mjob_holder",
                        job_type="train_monster_probe",
                        stage="training",
                        stage_display="训练中",
                        status="running",
                        detail="Holding GPU lock",
                        overall_pct=30.0,
                        worker_busy=True,
                        force_drive_sync=True,
                    )

                    sync_exc: list[BaseException] = []

                    def _sync_waiter():
                        try:
                            server.api_reexam_only("wolf_waiter")
                        except BaseException as exc:
                            sync_exc.append(exc)

                    t = threading.Thread(target=_sync_waiter, daemon=True)
                    t.start()

                    # Wait until sync job is admitted and waiting on GUARD.lock
                    deadline = time.time() + 2.0
                    sync_jid = None
                    while time.time() < deadline:
                        with server.ASYNC_JOB_LOCK:
                            for k in server.ASYNC_JOBS:
                                if k.startswith("msync_"):
                                    sync_jid = k
                                    break
                        if sync_jid:
                            break
                        time.sleep(0.02)
                    self.assertIsNotNone(sync_jid)

                    # Cancel while GUARD.lock is STILL held!
                    server.api_cancel_job(sync_jid)
                    t.join(timeout=3.0)
                    self.assertFalse(t.is_alive())
                    self.assertTrue(sync_exc and isinstance(sync_exc[0], server.JobCancelledError))
                    self.assertTrue(server._flush_ordered_writer(timeout=3.0))

                    # Global progress MUST still belong to holder!
                    g_prog = json.loads((work / "runtime" / "current_task_progress.json").read_text(encoding="utf-8"))
                    self.assertEqual(g_prog["job_id"], "mjob_holder")
                    self.assertEqual(g_prog["status"], "running")
                finally:
                    server.GUARD.busy = False
                    server.GUARD.lock.release()

                # Poll sync job -> MUST be terminal `cancelled` and cancel context cleaned up!
                polled = json.loads(server.api_poll_job(sync_jid))
                self.assertEqual(polled["status"], "cancelled")
                self.assertTrue(polled["cancel_confirmed"])
                self.assertNotIn(sync_jid, server.ASYNC_CANCEL_CTXS)

                # Subsequent idle shutdown MUST NOT be blocked by the cancelled sync job!
                sd = server.GUARD.request_safe_shutdown(
                    reason="stage1_candidates_fetched",
                    stage_gate_verified=True,
                    archive_verified=True,
                    require_evidence=True,
                    external_unassign_fn=lambda: None,
                )
                self.assertTrue(sd["allowed"])

    # ------------------------------------------------------------------
    # Item 7 (P0 #11): Corrupt `warnings: 1` never crashes startup; neighboring valid job remains readable
    # ------------------------------------------------------------------
    def test_r2_07_corrupt_warnings_int_never_crashes_startup_and_neighbor_job_remains_readable(self):
        server = self._fresh_server("r2_07")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            drive = root / "drive"
            work = root / "work"
            jobs_dir = drive / "runtime" / "jobs"
            jobs_dir.mkdir(parents=True, exist_ok=True)

            bad_file = jobs_dir / "x.json"
            bad_payload = {
                "job_id": "x",
                "job_type": "noop",
                "monster_id": "wolf",
                "status": "completed",
                "seq": 4,
                "warnings": 1,
            }
            bad_file.write_text(json.dumps(bad_payload), encoding="utf-8")

            good_file = jobs_dir / "y.json"
            good_file.write_text(
                json.dumps(
                    {
                        "job_id": "y",
                        "job_type": "noop",
                        "monster_id": "wolf",
                        "status": "completed",
                        "seq": 2,
                        "attempt": 1,
                        "result": {"ok": True},
                        "worker_boot_id": "boot_old",
                        "created_at": "2026-12-31T00:00:00+08:00",
                        "updated_unix": 123.0,
                    }
                ),
                encoding="utf-8",
            )

            with patch.object(server, "DRIVE_ROOT", drive), patch.object(server, "WORK_ROOT", work):
                rec_res = server.reconcile_persisted_state_on_startup()
                self.assertIn("x", rec_res["corrupt_jobs"])
                self.assertIn("y", rec_res["preserved_terminal_jobs"])
                # Bad file preserved untouched on disk for forensic inspection!
                self.assertEqual(json.loads(bad_file.read_text(encoding="utf-8")), bad_payload)
                # Neighboring valid job y is cleanly readable!
                polled_y = json.loads(server.api_poll_job("y"))
                self.assertEqual(polled_y["status"], "completed")
                self.assertEqual(polled_y["result"], {"ok": True})

    # ------------------------------------------------------------------
    # Item 8 (P1 #4): Invalid/directory MONSTER_PYTHON consistent across Node & direct SOP + venv symlink preserved
    # ------------------------------------------------------------------
    def test_r2_08_d1_directory_and_missing_monster_python_consistent_across_node_and_direct_sop_plus_venv_symlink(
        self,
    ):
        sop_script = str(PACKAGE_ROOT / "skills" / "monster-workflow" / "scripts" / "monster_sop.py")
        run_mjs = str(PACKAGE_ROOT / "scripts" / "run-python.mjs")

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            dir_as_py = root / "not_a_python_binary_dir"
            dir_as_py.mkdir()

            for label, bad_val in (("missing", "/missing/review-python"), ("directory", str(dir_as_py))):
                with self.subTest(case=label):
                    env = os.environ.copy()
                    env["MONSTER_PYTHON"] = bad_val
                    env.pop("MONSTER_SOP_REEXEC", None)

                    # 1. Node --doctor MUST output structured JSON (NO EACCES, non-empty stdout!)
                    doc_node = subprocess.run(
                        ["node", run_mjs, "--doctor"],
                        cwd=str(REPO_ROOT),
                        env=env,
                        capture_output=True,
                        text=True,
                        check=False,
                    )
                    self.assertTrue(doc_node.stdout.strip(), f"Empty stdout for {label}: stderr={doc_node.stderr}")
                    parsed_doc = json.loads(doc_node.stdout)
                    self.assertEqual(parsed_doc["python"]["source"], "explicit_env_invalid")
                    self.assertFalse(parsed_doc["python"]["valid"])

                    # 2. Node non-doctor command rejects with exit 1
                    node_gate = subprocess.run(
                        ["node", run_mjs, sop_script, "gate", "status", "--monster-id", "wolf_01"],
                        cwd=str(REPO_ROOT),
                        env=env,
                        capture_output=True,
                        text=True,
                        check=False,
                    )
                    self.assertNotEqual(node_gate.returncode, 0)

                    # 3. Direct Python monster_sop.py non-doctor command ALSO rejects with exit 1!
                    direct_gate = subprocess.run(
                        [sys.executable, sop_script, "gate", "status", "--monster-id", "wolf_01"],
                        cwd=str(REPO_ROOT),
                        env=env,
                        capture_output=True,
                        text=True,
                        check=False,
                    )
                    self.assertNotEqual(direct_gate.returncode, 0)
                    self.assertIn("MONSTER_PYTHON", direct_gate.stderr)

            # 4. Venv python symlink path MUST be preserved (NOT dereferenced via .resolve() to sys.executable!)
            pkg = root / "pkg"
            pkg.mkdir()
            (pkg / "package.json").write_text(json.dumps({"name": "@open-game-studio/monster"}), encoding="utf-8")
            venv_py = pkg / ".venv" / "bin" / "python"
            venv_py.parent.mkdir(parents=True, exist_ok=True)
            os.symlink(sys.executable, venv_py)
            sel = self.env_mod.resolve_python_environment(package_root=pkg, env={}, home=root)
            self.assertEqual(sel["source"], "package_venv")
            self.assertEqual(sel["executable"], os.path.abspath(str(pkg.resolve() / ".venv" / "bin" / "python")))
            self.assertTrue(sel["executable"].endswith(".venv/bin/python"))
            self.assertNotEqual(sel["executable"], os.path.realpath(sys.executable))

    # ------------------------------------------------------------------
    # Item 9 (P1 #5): Mid-publish EIO on 2nd or 3rd Drive fixed file NEVER leaves mixed v2/v1 bundle
    # ------------------------------------------------------------------
    def test_r2_09_reexam_drive_publish_eio_on_second_and_third_file_never_produces_mixed_bundle(self):
        for fail_target_name in ("stage4_reexam_fixed.glb", "exam_glb_roundtrip_report.json"):
            with self.subTest(fail_on=fail_target_name), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                drive = root / "drive"
                work = root / "work"
                m_drive = drive / "monsters" / "wolf_mix"
                m_drive.mkdir(parents=True, exist_ok=True)
                (m_drive / "rigged_pruned.blend").write_bytes(b"blend")
                (m_drive / "studio_rig_meta.json").write_text(json.dumps({"bones": {"ROOT": {}}}), encoding="utf-8")
                (m_drive / "dinov2_head.pt").write_bytes(b"ckpt")

                def make_runner(tag: str, glb_bytes: bytes):
                    def _run(cmd):
                        mode = cmd[cmd.index("--mode") + 1]
                        if mode == "render_exam":
                            out_dir = Path(cmd[cmd.index("--out_dir") + 1])
                            (out_dir / "exam_frames").mkdir(parents=True, exist_ok=True)
                            (out_dir / "exam_frames" / "exam_0000.jpg").write_bytes(b"JPG0")
                            (out_dir / "exam_gt.json").write_text(
                                json.dumps({"frames": [{"frame": 0, "image": "exam_0000.jpg", "bones": {}}]}),
                                encoding="utf-8",
                            )
                        elif mode == "exam":
                            ex_dir = Path(cmd[cmd.index("--exam_dir") + 1])
                            Path(cmd[cmd.index("--out_json") + 1]).write_text(
                                json.dumps({"exam_passed": True, "version": tag}), encoding="utf-8"
                            )
                            (ex_dir / "exam_pred_traj.json").write_text(
                                json.dumps({"version": tag, "nonce": time.time_ns()}), encoding="utf-8"
                            )
                        elif mode == "bake_ik":
                            Path(cmd[cmd.index("--out_glb") + 1]).write_bytes(glb_bytes)
                        elif mode == "verify_exam_glb":
                            Path(cmd[cmd.index("--out_report") + 1]).write_text(
                                json.dumps(
                                    {
                                        "glb_roundtrip_verified": True,
                                        "exam_passed": True,
                                        "baked_glb": "stage4_reexam_fixed.glb",
                                        "version": tag,
                                    }
                                ),
                                encoding="utf-8",
                            )

                    return _run

                with patch.object(self.pr, "DRIVE_ROOT", drive), patch.object(self.pr, "WORK_ROOT", work):
                    # Publish v1 cleanly
                    rep1 = self.pr.reexam_existing_monster(
                        "wolf_mix", rerender_exam=True, run_cmd_fn=make_runner("v1", b"GLB_V1")
                    )
                    self.assertTrue(rep1["published_to_drive"])
                    b1 = self.pr.load_latest_verified_reexam_bundle(m_drive)
                    self.assertTrue(b1["ok"])
                    self.assertEqual(b1["attempt_id"], rep1["attempt_id"])
                    self.assertTrue(b1["legacy_fixed_mirror_consistent"])

                    # Run v2 and inject EIO ONLY on replacing the legacy fixed target file!
                    orig_replace = Path.replace
                    injected = {"done": False}

                    def eio_on_fixed_target(self_path: Path, target):
                        t_path = Path(target)
                        if (
                            not injected["done"]
                            and t_path.parent.resolve() == m_drive.resolve()
                            and t_path.name == fail_target_name
                        ):
                            injected["done"] = True
                            raise OSError(errno.EIO, f"Simulated EIO replacing {fail_target_name}")
                        return orig_replace(self_path, target)

                    with patch.object(Path, "replace", eio_on_fixed_target):
                        rep2 = self.pr.reexam_existing_monster(
                            "wolf_mix", rerender_exam=False, run_cmd_fn=make_runner("v2", b"GLB_V2")
                        )
                    self.assertTrue(injected["done"])
                    self.assertFalse(rep2["published_to_drive"])
                    self.assertIsNotNone(rep2["publish_error"])

                    # Atomic version pointer AND all 3 legacy fixed files MUST remain 100% consistent v1 (ZERO mix!)
                    b_after = self.pr.load_latest_verified_reexam_bundle(m_drive)
                    self.assertTrue(b_after["ok"])
                    self.assertEqual(b_after["attempt_id"], rep1["attempt_id"])
                    self.assertTrue(b_after["legacy_fixed_mirror_consistent"])
                    self.assertEqual(
                        json.loads((m_drive / "exam_report.json").read_text(encoding="utf-8"))["version"], "v1"
                    )
                    self.assertEqual((m_drive / "stage4_reexam_fixed.glb").read_bytes(), b"GLB_V1")
                    self.assertEqual(
                        json.loads((m_drive / "exam_glb_roundtrip_report.json").read_text(encoding="utf-8"))["version"],
                        "v1",
                    )


if __name__ == "__main__":
    unittest.main()
