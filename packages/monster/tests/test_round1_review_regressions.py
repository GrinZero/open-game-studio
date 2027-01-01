#!/usr/bin/env python3
"""Automated regression tests for ALL Round 1 blind-review findings (12 P0 + 5 P1 + 2 observations).

Every test reproduces the exact counterexample reported in Round 1 blind review and asserts
the closed-loop fix without ever contacting paid Colab/GPU runtimes or modifying global state.
"""

from __future__ import annotations

import errno
import http.server
import importlib.util
import io
import json
import os
import subprocess
import sys
import tempfile
import threading
import time
import types
import unittest
from contextlib import redirect_stdout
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


class Round1BlindReviewRegressionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.tp = _load_module("r1_task_progress", "worker/task_progress.py")
        cls.runtime = _load_module("r1_colab_runtime", "scripts/colab_runtime.py")
        cls.client_mod = _load_module("r1_monster_client", "integration/monster_client.py")
        cls.guard_mod = _load_module("r1_sop_guard", "skills/monster-workflow/scripts/sop_colab_guard.py")
        cls.env_mod = _load_module("r1_monster_env", "scripts/monster_env.py")

    def _fresh_server(self, suffix: str):
        mod = _load_module(f"r1_worker_server_{suffix}_{time.time_ns()}", "worker/colab_g4_worker_server.py")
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
    # P0 #1: CLI shutdown --dry-run must NEVER invoke RPC, create dirs, or write ledger
    # ------------------------------------------------------------------
    def test_p0_01_cli_shutdown_dry_run_never_rpcs_or_creates_dirs_or_ledger(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            scratch_base = root / "scratch_root"
            dl_dir = root / "downloads_should_not_exist"
            ws_root = root / "characters_ws"

            rpc_calls: list[tuple[str, tuple]] = []

            class ForbiddenClient:
                def __init__(self, *args, **kwargs):
                    rpc_calls.append(("__init__", args))
                    raise AssertionError("MonsterClient must NEVER be instantiated during --dry-run!")

            combos = [
                (["--output", str(dl_dir), "shutdown", "--dry-run"], 0),
                (["--output", str(dl_dir), "shutdown", "--dry-run", "--reason", "typo_bad_reason"], 0),
                (
                    [
                        "--output",
                        str(dl_dir),
                        "shutdown",
                        "--dry-run",
                        "--monster-id",
                        "wolf_01",
                        "--reason",
                        "stage1_candidates_fetched",
                    ],
                    0,
                ),
                (
                    [
                        "--output",
                        str(dl_dir),
                        "shutdown",
                        "--dry-run",
                        "--monster-id",
                        "wolf_01",
                        "--reason",
                        "typo_bad_reason",
                    ],
                    2,
                ),
                (["--output", str(dl_dir), "shutdown", "--dry-run", "--force"], 0),
            ]
            with (
                patch.object(self.client_mod, "MonsterClient", ForbiddenClient),
                patch.dict(
                    os.environ,
                    {
                        "MONSTER_WORKSPACE_ROOT": str(ws_root),
                        "MONSTER_DRIVE_ROOT": str(root / "drive"),
                        "MONSTER_WORK_ROOT": str(root / "work"),
                        "TMPDIR": str(scratch_base),
                    },
                ),
            ):
                for argv, expected_exit in combos:
                    buf = io.StringIO()
                    if expected_exit != 0:
                        with self.assertRaises(SystemExit) as ctx:
                            with redirect_stdout(buf):
                                self.client_mod.main(argv)
                        self.assertEqual(ctx.exception.code, expected_exit)
                    else:
                        with redirect_stdout(buf):
                            self.client_mod.main(argv)
                        out = json.loads(buf.getvalue())
                        self.assertTrue(out.get("dry_run"))
                        self.assertFalse(out.get("verified_terminated", False))

            self.assertEqual(rpc_calls, [])
            self.assertFalse(dl_dir.exists(), "download_dir must NOT be created in dry-run!")
            self.assertFalse(ws_root.exists(), "workspace/scratch dirs must NOT be created in dry-run!")
            self.assertFalse((root / "drive").exists(), "Drive ledger must NOT be written in dry-run!")

    # ------------------------------------------------------------------
    # P0 #2: Transient EIO read fault must NEVER overwrite unique completed -> failed
    # ------------------------------------------------------------------
    def test_p0_02_transient_eio_never_overwrites_completed_and_recovers(self):
        server = self._fresh_server("p0_02")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            drive = root / "drive"
            work = root / "work"
            jid = "mjob_p0_02"
            local_job = work / "runtime" / "jobs" / f"{jid}.json"
            drive_job = drive / "runtime" / "jobs" / f"{jid}.json"
            local_job.parent.mkdir(parents=True, exist_ok=True)
            drive_job.parent.mkdir(parents=True, exist_ok=True)

            local_job.write_text(
                json.dumps(
                    {
                        "job_id": jid,
                        "job_type": "train_monster_probe",
                        "monster_id": "wolf_01",
                        "attempt": 1,
                        "seq": 3,
                        "status": "running",
                        "stage": "training",
                        "worker_boot_id": "boot_old",
                        "created_at": "2026-12-31T00:00:00+08:00",
                        "updated_unix": 100.0,
                    }
                ),
                encoding="utf-8",
            )
            completed_payload = {
                "job_id": jid,
                "job_type": "train_monster_probe",
                "monster_id": "wolf_01",
                "attempt": 1,
                "seq": 4,
                "status": "completed",
                "stage": "awaiting_exam_review",
                "overall_pct": 100.0,
                "result": {"exam_passed": True, "artifact": "ok"},
                "worker_boot_id": "boot_old",
                "created_at": "2026-12-31T00:00:00+08:00",
                "updated_unix": 200.0,
            }
            drive_job.write_text(json.dumps(completed_payload), encoding="utf-8")

            real_read_detailed = server.read_json_detailed
            drive_read_count = {"n": 0}
            inject_eio = {"active": True}

            def flaky_read(path: Path):
                if path.resolve() == drive_job.resolve():
                    drive_read_count["n"] += 1
                    # Fail 2nd+ Drive read while active (simulates Phase 1 OK -> Phase 2 EIO!)
                    if inject_eio["active"] and drive_read_count["n"] >= 2:
                        return {
                            "path": str(path),
                            "state": "unreadable",
                            "data": None,
                            "error": f"OSError: [Errno {errno.EIO}] Input/output error",
                        }
                return real_read_detailed(path)

            with (
                patch.object(server, "DRIVE_ROOT", drive),
                patch.object(server, "WORK_ROOT", work),
                patch.object(server, "read_json_detailed", side_effect=flaky_read),
            ):
                summary = server.reconcile_persisted_state_on_startup()
                self.assertIn(jid, summary["unverified_read_jobs"])
                self.assertEqual(summary["interrupted_jobs"], [])

                # Drive file MUST remain untouched completed!
                drive_on_disk = json.loads(drive_job.read_text(encoding="utf-8"))
                self.assertEqual(drive_on_disk["status"], "completed")
                self.assertEqual(drive_on_disk["result"]["artifact"], "ok")

                # Polling during transient EIO MUST stay read-only and NOT overwrite to failed.
                polled_eio = json.loads(server.api_poll_job(jid))
                self.assertNotEqual(polled_eio["status"], "failed")
                self.assertTrue(polled_eio.get("read_unverified"))

                # Storage recovers -> next poll resolves authoritative completed record + result!
                inject_eio["active"] = False
                polled_ok = json.loads(server.api_poll_job(jid))
                self.assertEqual(polled_ok["status"], "completed")
                self.assertEqual(polled_ok["result"], {"exam_passed": True, "artifact": "ok"})
                self.assertFalse(polled_ok.get("read_unverified", False))

    # ------------------------------------------------------------------
    # P0 #3: Non-exclusive startup locks read-only + renewable boot lease + old boot finishes
    # ------------------------------------------------------------------
    def test_p0_03_non_exclusive_lockdown_renewable_lease_and_old_boot_completion(self):
        old_server = self._fresh_server("p0_03_old")
        new_server = self._fresh_server("p0_03_new")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            drive = root / "drive"
            work = root / "work"
            reg_path = drive / "runtime" / "endpoint_registry.json"
            reg_path.parent.mkdir(parents=True, exist_ok=True)

            # Old boot started 900s ago (>300s), but renews lease via api_heartbeat()!
            reg_path.write_text(
                json.dumps(
                    {
                        "status": "ONLINE",
                        "worker_boot_id": old_server.WORKER_BOOT_ID,
                        "started_at": time.time() - 900.0,
                        "last_heartbeat_unix": time.time() - 900.0,
                        "url": "https://old.example",
                    }
                ),
                encoding="utf-8",
            )
            with patch.object(old_server, "DRIVE_ROOT", drive), patch.object(old_server, "WORK_ROOT", work):
                old_server.GUARD.stopped = False
                old_server.api_heartbeat()
                reg_after_hb = json.loads(reg_path.read_text(encoding="utf-8"))
                self.assertGreater(reg_after_hb["lease_expires_unix"], time.time())

            jid = "mjob_p0_03_live"
            local_job = work / "runtime" / "jobs" / f"{jid}.json"
            drive_job = drive / "runtime" / "jobs" / f"{jid}.json"
            local_job.parent.mkdir(parents=True, exist_ok=True)
            drive_job.parent.mkdir(parents=True, exist_ok=True)
            running_rec = {
                "job_id": jid,
                "job_type": "train_monster_probe",
                "monster_id": "wolf_01",
                "attempt": 1,
                "seq": 2,
                "status": "running",
                "stage": "training",
                "worker_boot_id": old_server.WORKER_BOOT_ID,
                "created_at": "2026-12-31T00:00:00+08:00",
                "updated_unix": time.time(),
            }
            local_job.write_text(json.dumps(running_rec), encoding="utf-8")
            drive_job.write_text(json.dumps(running_rec), encoding="utf-8")

            with patch.object(new_server, "DRIVE_ROOT", drive), patch.object(new_server, "WORK_ROOT", work):
                # New boot reconciles -> sees old boot's renewed lease -> read-only lockdown!
                rec_res = new_server.reconcile_persisted_state_on_startup()
                self.assertFalse(rec_res["exclusive_boot"])
                self.assertTrue(rec_res["read_only"])
                self.assertFalse(new_server.GUARD.accepting_jobs)

                # New boot refuses to accept new jobs while non-exclusive.
                rej = json.loads(new_server.api_submit_job("noop", "wolf_01", "{}"))
                self.assertEqual(rej["status"], "rejected")
                self.assertEqual(rej["error"], "worker_non_exclusive_read_only")

                # launch_headless_worker refuses to overwrite registry!
                fake_gradio = types.ModuleType("gradio")
                with patch.dict(sys.modules, {"gradio": fake_gradio}):
                    with self.assertRaises(RuntimeError):
                        new_server.launch_headless_worker()
                reg_still_old = json.loads(reg_path.read_text(encoding="utf-8"))
                self.assertEqual(reg_still_old["worker_boot_id"], old_server.WORKER_BOOT_ID)

                # Old boot finishes and writes completed to Drive!
                done_rec = {
                    **running_rec,
                    "seq": 3,
                    "status": "completed",
                    "stage": "awaiting_exam_review",
                    "overall_pct": 100.0,
                    "result": {"ok": True},
                    "updated_unix": time.time() + 1.0,
                }
                drive_job.write_text(json.dumps(done_rec), encoding="utf-8")

                # New boot polls -> MUST return completed (NEVER mark failed)!
                polled = json.loads(new_server.api_poll_job(jid))
                self.assertEqual(polled["status"], "completed")
                self.assertEqual(polled["result"], {"ok": True})

    # ------------------------------------------------------------------
    # P0 #4: Sync & async unified atomic admission + double write failure blocks execution
    # ------------------------------------------------------------------
    def test_p0_04_sync_and_async_atomic_admission_and_double_write_rejection(self):
        server = self._fresh_server("p0_04")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            drive = root / "drive"
            work = root / "work"
            exec_called = {"n": 0}

            def spy_reexam(*args, **kwargs):
                exec_called["n"] += 1
                return {"exam_passed": True}

            with (
                patch.object(server, "DRIVE_ROOT", drive),
                patch.object(server, "WORK_ROOT", work),
                patch("pipeline_runner.reexam_existing_monster", side_effect=spy_reexam),
            ):
                # 1. accepting_jobs=False -> sync api_reexam_only MUST reject before execution!
                server.GUARD.accepting_jobs = False
                with self.assertRaises(RuntimeError) as ctx1:
                    server.api_reexam_only("wolf_01")
                self.assertIn("worker_shutting_down", str(ctx1.exception))
                self.assertEqual(exec_called["n"], 0)
                self.assertEqual(server.ASYNC_JOBS, {})
                self.assertEqual(server.ASYNC_CANCEL_CTXS, {})

                # 2. Double write failure -> sync api_reexam_only MUST reject & clean up placeholders!
                server.GUARD.accepting_jobs = True
                with patch.object(server, "atomic_write_json", return_value=False):
                    with self.assertRaises(RuntimeError) as ctx2:
                        server.api_reexam_only("wolf_01")
                    self.assertIn("persistence_failed", str(ctx2.exception))
                self.assertEqual(exec_called["n"], 0)
                self.assertEqual(server.ASYNC_JOBS, {})
                self.assertEqual(server.ASYNC_CANCEL_CTXS, {})

                # 3. Interleaving submit vs shutdown: once shutdown succeeds, ZERO new jobs admitted.
                server.GUARD.stopped = False
                sd_rep = server.GUARD.request_safe_shutdown(
                    reason="test_atomic_interleave",
                    external_unassign_fn=lambda: None,
                )
                self.assertTrue(sd_rep["allowed"])
                self.assertFalse(server.GUARD.accepting_jobs)
                after_sub = json.loads(server.api_submit_job("noop", "wolf_01", "{}"))
                self.assertEqual(after_sub["status"], "rejected")
                self.assertEqual(after_sub["error"], "worker_shutting_down")

    # ------------------------------------------------------------------
    # P0 #5: Post-job shutdown evidence gate, SHUTDOWN_UNVERIFIED lease, no external bypass
    # ------------------------------------------------------------------
    def test_p0_05_post_job_shutdown_evidence_gate_leases_and_no_external_bypass(self):
        server = self._fresh_server("p0_05")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            drive = root / "drive"
            work = root / "work"
            unassign_calls = {"n": 0}
            orig_req_sd = server.GUARD.request_safe_shutdown

            def tracked_shutdown(*args, **kwargs):
                kwargs.setdefault(
                    "external_unassign_fn", lambda: unassign_calls.__setitem__("n", unassign_calls["n"] + 1)
                )
                return orig_req_sd(*args, **kwargs)

            with (
                patch.object(server, "DRIVE_ROOT", drive),
                patch.object(server, "WORK_ROOT", work),
                patch.object(server.GUARD, "request_safe_shutdown", side_effect=tracked_shutdown),
            ):
                # 1. Failed generate_actions_batch with auto_shutdown_after=True -> 0 unassign!
                with patch.object(server, "_run_managed_subprocess", side_effect=RuntimeError("boom")):
                    with self.assertRaises(RuntimeError):
                        server.api_generate_actions_batch("wolf_01", "idle:loop", True, auto_shutdown_after=True)
                self.assertEqual(unassign_calls["n"], 0)

                # 2. Cancelled generate_actions_batch with auto_shutdown_after=True -> 0 unassign!
                with patch.object(server, "_run_managed_subprocess", side_effect=server.JobCancelledError("cancelled")):
                    with self.assertRaises(server.JobCancelledError):
                        server.api_generate_actions_batch("wolf_01", "idle:loop", True, auto_shutdown_after=True)
                self.assertEqual(unassign_calls["n"], 0)

                # 3. Completed reexam_only (review_status=pending awaiting G3) with auto_shutdown_after=True -> 0 unassign!
                m_drive = drive / "monsters" / "wolf_01"
                m_drive.mkdir(parents=True, exist_ok=True)
                (m_drive / "exam_report.json").write_text(json.dumps({"exam_passed": True}), encoding="utf-8")
                (m_drive / "stage4_reexam_fixed.glb").write_bytes(b"glb")
                (m_drive / "exam_glb_roundtrip_report.json").write_text(
                    json.dumps({"glb_roundtrip_verified": True, "exam_passed": True}), encoding="utf-8"
                )
                with patch(
                    "pipeline_runner.reexam_existing_monster",
                    return_value={"exam_passed": True, "verification_complete": True, "execution_status": "completed"},
                ):
                    server.api_reexam_only("wolf_01", rerender_exam=False, auto_shutdown_after=True)
                self.assertEqual(unassign_calls["n"], 0)

                # 4. Completed generate_actions_batch when SHUTDOWN_UNVERIFIED lease exists -> 0 unassign!
                anim_dir = m_drive / "animations"
                anim_dir.mkdir(parents=True, exist_ok=True)
                (anim_dir / "idle_animated.glb").write_bytes(b"glb_anim")
                lease_file = drive / "runtime" / "active_sessions.json"
                lease_file.parent.mkdir(parents=True, exist_ok=True)
                lease_file.write_text(
                    json.dumps(
                        {
                            "sessions": {
                                "sess_unverified": {
                                    "session_id": "sess_unverified",
                                    "status": "SHUTDOWN_UNVERIFIED",
                                    "updated_unix": time.time(),
                                }
                            }
                        }
                    ),
                    encoding="utf-8",
                )
                with patch.object(server, "_run_managed_subprocess", return_value=None):
                    server.api_generate_actions_batch("wolf_01", "idle:loop", True, auto_shutdown_after=True)
                self.assertEqual(unassign_calls["n"], 0)

                # 5. External api_shutdown CANNOT spoof force / exclude_job_id / check_leases!
                server.ASYNC_JOBS["mjob_active_blk"] = {
                    "job_id": "mjob_active_blk",
                    "job_type": "reexam_only",
                    "monster_id": "wolf_01",
                    "status": "running",
                    "worker_boot_id": server.WORKER_BOOT_ID,
                    "created_at": "2026-12-31T00:00:00+08:00",
                    "updated_unix": time.time(),
                }
                spoof = json.loads(
                    server.api_shutdown(
                        json.dumps(
                            {
                                "reason": "spoof_attempt",
                                "force": True,
                                "exclude_job_id": "mjob_active_blk",
                                "check_leases": False,
                            }
                        )
                    )
                )
                self.assertFalse(spoof["allowed"])
                self.assertEqual(set(spoof["ignored_external_overrides"]), {"force", "exclude_job_id", "check_leases"})
                self.assertEqual(unassign_calls["n"], 0)

    # ------------------------------------------------------------------
    # P0 #6: Strict roundtrip report validation (quality fail vs incomplete vs success)
    # ------------------------------------------------------------------
    def test_p0_06_reexam_strict_roundtrip_schema_and_quality_vs_execution_split(self):
        pr = _load_module("r1_pipeline_runner_p0_06", "worker/pipeline_runner.py")
        cases = [
            (
                "roundtrip_verified_but_quality_failed",
                json.dumps(
                    {"glb_roundtrip_verified": True, "exam_passed": False, "baked_glb": "stage4_reexam_fixed.glb"}
                ),
                "completed",
                True,
                False,
            ),
            ("empty_object", "{}", "partial", False, False),
            ("json_array", "[]", "partial", False, False),
            (
                "real_production_success",
                json.dumps(
                    {
                        "glb_roundtrip_verified": True,
                        "exam_passed": True,
                        "baked_glb": "stage4_reexam_fixed.glb",
                        "max_pos_err_m": 0.0012,
                    }
                ),
                "completed",
                True,
                True,
            ),
        ]
        for label, rt_text, exp_exec, exp_verified, exp_quality in cases:
            with self.subTest(case=label), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                drive = root / "drive"
                work = root / "work"
                m_drive = drive / "monsters" / "wolf_rt"
                m_drive.mkdir(parents=True, exist_ok=True)
                (m_drive / "rigged_pruned.blend").write_bytes(b"blend")
                (m_drive / "studio_rig_meta.json").write_text(json.dumps({"bones": {"ROOT": {}}}), encoding="utf-8")
                (m_drive / "dinov2_head.pt").write_bytes(b"ckpt")

                def fake_cmd(cmd):
                    mode = cmd[cmd.index("--mode") + 1]
                    if mode == "render_exam":
                        out_dir = Path(cmd[cmd.index("--out_dir") + 1])
                        frames_dir = out_dir / "exam_frames"
                        frames_dir.mkdir(parents=True, exist_ok=True)
                        (frames_dir / "exam_0000.jpg").write_bytes(b"JPG_RT_0")
                        (out_dir / "exam_gt.json").write_text(
                            json.dumps({"frames": [{"frame": 0, "image": "exam_0000.jpg", "bones": {}}]}),
                            encoding="utf-8",
                        )
                    elif mode == "exam":
                        out_json = Path(cmd[cmd.index("--out_json") + 1])
                        ex_dir = Path(cmd[cmd.index("--exam_dir") + 1])
                        out_json.write_text(json.dumps({"exam_passed": True, "mpjre_deg": 1.5}), encoding="utf-8")
                        (ex_dir / "exam_pred_traj.json").write_text(json.dumps({"frames": [1]}), encoding="utf-8")
                    elif mode == "bake_ik":
                        out_glb = Path(cmd[cmd.index("--out_glb") + 1])
                        out_glb.write_bytes(b"glb_bytes")
                    elif mode == "verify_exam_glb":
                        out_rep = Path(cmd[cmd.index("--out_report") + 1])
                        out_rep.write_text(rt_text, encoding="utf-8")

                with patch.object(pr, "DRIVE_ROOT", drive), patch.object(pr, "WORK_ROOT", work):
                    rep = pr.reexam_existing_monster("wolf_rt", rerender_exam=True, run_cmd_fn=fake_cmd)
                self.assertEqual(rep["execution_status"], exp_exec)
                self.assertEqual(rep["verification_complete"], exp_verified)
                self.assertEqual(rep["quality_gate_passed"], exp_quality)
                self.assertEqual(rep["review_status"], "pending")
                self.assertEqual(rep["user_decision"], "pending")

    # ------------------------------------------------------------------
    # P0 #7: Independent ComfyUI cancel verification + SkinTokens managed runner
    # ------------------------------------------------------------------
    def test_p0_07_independent_comfyui_cancel_verification_and_skintokens_managed_runner(self):
        server = self._fresh_server("p0_07")
        comfy_state = {"running": ["prompt_stubborn_1"], "pending": [], "ignore_interrupt": True, "interrupts": 0}

        class FakeComfyHandler(http.server.BaseHTTPRequestHandler):
            def log_message(self, format, *args):
                return

            def do_GET(self):
                if self.path == "/queue":
                    body = json.dumps(
                        {
                            "queue_running": [[0, pid] for pid in comfy_state["running"]],
                            "queue_pending": [[0, pid] for pid in comfy_state["pending"]],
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
                if length:
                    self.rfile.read(length)
                if self.path == "/interrupt":
                    comfy_state["interrupts"] += 1
                    if not comfy_state["ignore_interrupt"]:
                        comfy_state["running"].clear()
                    self.send_response(200)
                    self.end_headers()
                    self.wfile.write(b"{}")
                elif self.path == "/queue":
                    self.send_response(200)
                    self.end_headers()
                    self.wfile.write(b"{}")
                else:
                    self.send_response(404)
                    self.end_headers()

        httpd = http.server.HTTPServer(("127.0.0.1", 0), FakeComfyHandler)
        comfy_url = f"http://127.0.0.1:{httpd.server_port}"
        srv_thread = threading.Thread(target=httpd.serve_forever, daemon=True)
        srv_thread.start()
        try:
            with tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                drive = root / "drive"
                work = root / "work"
                entered = threading.Event()

                def fake_animate_subproc(cmd, *, cancel_ctx=None, env=None, cwd=None):
                    # Register independent ComfyUI prompt into registry file, then block until cancelled.
                    reg_file = Path(env["MONSTER_COMFY_PROMPT_REGISTRY"])
                    reg_file.parent.mkdir(parents=True, exist_ok=True)
                    reg_file.write_text(
                        json.dumps(
                            {
                                "job_id": env["MONSTER_ACTIVE_JOB_ID"],
                                "prompts": [
                                    {
                                        "prompt_id": "prompt_stubborn_1",
                                        "comfy_url": comfy_url,
                                        "status": "submitted",
                                    }
                                ],
                            }
                        ),
                        encoding="utf-8",
                    )
                    entered.set()
                    while True:
                        if cancel_ctx is not None:
                            cancel_ctx.check_cancelled()
                        time.sleep(0.02)

                with (
                    patch.object(server, "DRIVE_ROOT", drive),
                    patch.object(server, "WORK_ROOT", work),
                    patch.object(server, "COMFY_URL", comfy_url),
                    patch.object(server, "_run_managed_subprocess", side_effect=fake_animate_subproc),
                ):
                    sub = json.loads(
                        server.api_submit_job(
                            "generate_actions_batch",
                            "wolf_01",
                            json.dumps({"actions_csv": "idle:loop"}),
                        )
                    )
                    jid = sub["job_id"]
                    self.assertTrue(entered.wait(timeout=3.0))
                    server.api_cancel_job(jid)
                    # Wait for runner thread to catch JobCancelledError and verify ComfyUI.
                    deadline = time.time() + 4.0
                    polled = {}
                    while time.time() < deadline:
                        polled = json.loads(server.api_poll_job(jid))
                        if polled.get("cancel_ack") == "cancel_unverified_external_service":
                            break
                        time.sleep(0.05)

                    # Independent ComfyUI prompt is STILL running -> MUST NOT mark cancel_confirmed=True!
                    self.assertEqual(polled["status"], "cancelling")
                    self.assertFalse(polled["cancel_confirmed"])
                    self.assertEqual(polled["cancel_ack"], "cancel_unverified_external_service")
                    self.assertGreaterEqual(comfy_state["interrupts"], 1)

                    # Once ComfyUI actually stops the prompt -> re-poll confirms cancelled!
                    comfy_state["ignore_interrupt"] = False
                    confirmed = json.loads(server.api_poll_job(jid))
                    self.assertEqual(confirmed["status"], "cancelled")
                    self.assertTrue(confirmed["cancel_confirmed"])
                    self.assertEqual(confirmed["cancel_ack"], "cancelled_confirmed")

                # SkinTokens candidate generation MUST receive managed run_cmd_fn.
                seen_run_cmd = {"fn": None}

                def spy_skintokens(inp, out_dir, num_candidates=4, run_cmd_fn=None):
                    seen_run_cmd["fn"] = run_cmd_fn
                    raise server.JobCancelledError("cancelled_inside_skintokens")

                in_glb = root / "src_input_mesh.glb"
                in_glb.write_bytes(b"glb")
                with (
                    patch.object(server, "DRIVE_ROOT", drive),
                    patch.object(server, "WORK_ROOT", work),
                    patch("pipeline_runner.run_stage1_skintokens_candidates", side_effect=spy_skintokens),
                ):
                    with self.assertRaises(server.JobCancelledError):
                        server.api_rig_candidates("wolf_rig", str(in_glb), run_auto_audit=False)
                self.assertIsNotNone(seen_run_cmd["fn"])
        finally:
            httpd.shutdown()
            httpd.server_close()

    # ------------------------------------------------------------------
    # P0 #8: Queued job waiting on GPU lock cancels immediately without clobbering active global progress
    # ------------------------------------------------------------------
    def test_p0_08_queued_job_waiting_on_gpu_lock_cancels_immediately_without_clobbering_global(self):
        server = self._fresh_server("p0_08")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            drive = root / "drive"
            work = root / "work"
            with patch.object(server, "DRIVE_ROOT", drive), patch.object(server, "WORK_ROOT", work):
                # Job 1 holds GUARD.lock and owns global current_task_progress.json.
                server.GUARD.lock.acquire()
                try:
                    server.GUARD.busy = True
                    server.write_task_progress(
                        monster_id="wolf_a",
                        job_id="mjob_holder_1",
                        job_type="train_monster_probe",
                        stage="training",
                        stage_display="训练中",
                        status="running",
                        detail="Job 1 holds GPU",
                        overall_pct=42.0,
                        worker_busy=True,
                        force_drive_sync=True,
                    )

                    # Submit Job 2 (GPU job) while Job 1 holds GPU lock.
                    sub2 = json.loads(server.api_submit_job("reexam_only", "wolf_b", "{}"))
                    jid2 = sub2["job_id"]
                    time.sleep(0.15)
                    p2_waiting = json.loads(server.api_poll_job(jid2))
                    self.assertEqual(p2_waiting["status"], "queued")

                    # Cancel Job 2 immediately while Job 1 STILL holds GUARD.lock!
                    t0 = time.monotonic()
                    c2 = json.loads(server.api_cancel_job(jid2))
                    elapsed_ms = (time.monotonic() - t0) * 1000.0
                    self.assertEqual(c2["status"], "cancelled")
                    self.assertTrue(c2["cancel_confirmed"])
                    self.assertEqual(c2["cancel_phase"], "queued_revoked")
                    self.assertLess(elapsed_ms, 500.0)

                    # Global progress MUST still belong to Job 1!
                    global_work = json.loads(
                        (work / "runtime" / "current_task_progress.json").read_text(encoding="utf-8")
                    )
                    global_drive = json.loads(
                        (drive / "runtime" / "current_task_progress.json").read_text(encoding="utf-8")
                    )
                    self.assertEqual(global_work["job_id"], "mjob_holder_1")
                    self.assertEqual(global_work["status"], "running")
                    self.assertEqual(global_drive["job_id"], "mjob_holder_1")
                    self.assertEqual(global_drive["status"], "running")
                finally:
                    server.GUARD.busy = False
                    server.GUARD.lock.release()

    # ------------------------------------------------------------------
    # P0 #9: Legacy Worker WITH /get_progress (no strict_scope_intersection) AND without /get_progress
    # ------------------------------------------------------------------
    def test_p0_09_legacy_worker_with_and_without_get_progress_enforces_scope_and_stage(self):
        client = object.__new__(self.client_mod.MonsterClient)
        client.base_url = "https://legacy.example"
        client.username = "monster"
        client.token = "tok"
        client._last_heartbeat = {"worker_boot_id": "boot_leg", "worker_capabilities": {}}
        client._missing_endpoints_by_boot = {}
        client._capabilities = {}

        # Case 1: Old Worker HAS /get_progress but lacks strict_scope_intersection -> returns A/J for Other/J!
        def fake_predict_old_endpoint(*args, api_name=""):
            if api_name == "/get_progress":
                return json.dumps(
                    {
                        "monster_id": "A",
                        "job_id": "J",
                        "job_type": "train_monster_probe",
                        "stage": "stage3_dinov2_done",
                        "status": "completed",
                        "overall_pct": 100.0,
                        "review_status": "approved",
                        "worker_capabilities": {},
                    }
                )
            if api_name == "/poll_job":
                return json.dumps(
                    {
                        "job_id": "J",
                        "job_type": "train_monster_probe",
                        "monster_id": "A",
                        "status": "running",
                        "stage": "training",
                        "overall_pct": 80.0,
                    }
                )
            raise RuntimeError(f"unexpected {api_name}")

        client._client = types.SimpleNamespace(predict=fake_predict_old_endpoint)

        mismatch = client.get_progress("Other", job_id="J")
        self.assertEqual(mismatch["status"], "scope_mismatch")
        self.assertEqual(mismatch["state_classification"], "scope_mismatch")
        self.assertEqual(mismatch["monster_id"], "Other")

        # Matching scope on old Worker: stage3_dinov2_done + review_status="approved" MUST be corrected!
        fixed = client.get_progress("A", job_id="J")
        self.assertEqual(fixed["status"], "running")
        self.assertNotEqual(fixed["review_status"], "approved")
        self.assertTrue(fixed["legacy_source"])
        self.assertTrue(fixed["warnings"])

        # Case 2: Old Worker WITHOUT /get_progress -> Drive fallback resolves referenced job for monster-only query.
        with tempfile.TemporaryDirectory() as tmp:
            drive = Path(tmp) / "drive"
            m_prog = drive / "monsters" / "wolf_01" / "task_progress.json"
            j_file = drive / "runtime" / "jobs" / "mjob_leg.json"
            m_prog.parent.mkdir(parents=True, exist_ok=True)
            j_file.parent.mkdir(parents=True, exist_ok=True)
            m_prog.write_text(
                json.dumps(
                    {
                        "monster_id": "wolf_01",
                        "job_id": "mjob_leg",
                        "stage": "exam_inference",
                        "status": "running",
                        "updated_unix": 100.0,
                    }
                ),
                encoding="utf-8",
            )
            j_file.write_text(
                json.dumps(
                    {
                        "job_id": "mjob_leg",
                        "job_type": "train_monster_probe",
                        "monster_id": "wolf_01",
                        "status": "completed",
                        "stage": "awaiting_exam_review",
                        "overall_pct": 100.0,
                        "updated_unix": 120.0,
                    }
                ),
                encoding="utf-8",
            )

            def fake_predict_no_endpoint(*args, api_name=""):
                if api_name == "/get_progress":
                    raise ValueError("Cannot find a function with api_name: /get_progress")
                if api_name == "/heartbeat":
                    return json.dumps({"status": "READY", "worker_boot_id": "boot_leg", "worker_capabilities": {}})
                raise RuntimeError(api_name)

            client._client = types.SimpleNamespace(predict=fake_predict_no_endpoint)
            with patch.dict(
                os.environ, {"MONSTER_DRIVE_ROOT": str(drive), "MONSTER_WORK_ROOT": str(Path(tmp) / "work")}
            ):
                fb = client.get_progress("wolf_01", drive_root=drive, work_root=Path(tmp) / "work")
            self.assertEqual(fb["status"], "completed")
            self.assertEqual(fb["job_id"], "mjob_leg")
            self.assertEqual(fb["review_status"], "pending")

    # ------------------------------------------------------------------
    # P0 #10: Cross-job seq isolation & global query authoritative job reconciliation
    # ------------------------------------------------------------------
    def test_p0_10_cross_job_seq_isolation_and_global_query_authoritative_job_reconcile(self):
        server = self._fresh_server("p0_10")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            drive = root / "drive"
            work = root / "work"
            (work / "runtime").mkdir(parents=True, exist_ok=True)
            (drive / "runtime" / "jobs").mkdir(parents=True, exist_ok=True)

            # Old cancelled job A/J1 has high seq=11 @t=10; new running job B/J2 has NO seq @t=20!
            (work / "runtime" / "current_task_progress.json").write_text(
                json.dumps(
                    {
                        "monster_id": "A",
                        "job_id": "J1",
                        "seq": 11,
                        "status": "cancelled",
                        "stage": "training",
                        "updated_unix": 10.0,
                        "worker_boot_id": server.WORKER_BOOT_ID,
                    }
                ),
                encoding="utf-8",
            )
            (drive / "runtime" / "current_task_progress.json").write_text(
                json.dumps(
                    {
                        "monster_id": "B",
                        "job_id": "J2",
                        "status": "running",
                        "stage": "exam_inference",
                        "updated_unix": 20.0,
                        "worker_boot_id": server.WORKER_BOOT_ID,
                    }
                ),
                encoding="utf-8",
            )
            # Authoritative job record for J2 is ALREADY completed!
            (drive / "runtime" / "jobs" / "J2.json").write_text(
                json.dumps(
                    {
                        "job_id": "J2",
                        "job_type": "reexam_only",
                        "monster_id": "B",
                        "attempt": 1,
                        "seq": 4,
                        "status": "completed",
                        "stage": "awaiting_reexam_review",
                        "overall_pct": 100.0,
                        "worker_boot_id": server.WORKER_BOOT_ID,
                        "created_at": "2026-12-31T00:00:00+08:00",
                        "updated_unix": 25.0,
                    }
                ),
                encoding="utf-8",
            )

            with (
                patch.object(server, "DRIVE_ROOT", drive),
                patch.object(server, "WORK_ROOT", work),
                patch.dict(os.environ, {"MONSTER_DRIVE_ROOT": str(drive), "MONSTER_WORK_ROOT": str(work)}),
            ):
                s_snap = server._read_best_progress_snapshot("", "")
                n_snap = self.runtime.get_progress_data()

            for snap in (s_snap, n_snap):
                self.assertEqual(snap["monster_id"], "B")
                self.assertEqual(snap["job_id"], "J2")
                self.assertEqual(snap["status"], "completed")
                self.assertEqual(snap["review_status"], "pending")

    # ------------------------------------------------------------------
    # P0 #11: Structurally corrupt valid JSON never crashes startup; valid mirror wins
    # ------------------------------------------------------------------
    def test_p0_11_corrupt_schema_json_never_crashes_startup_and_uses_valid_mirror(self):
        server = self._fresh_server("p0_11")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            drive = root / "drive"
            work = root / "work"
            (work / "runtime" / "jobs").mkdir(parents=True, exist_ok=True)
            (drive / "runtime" / "jobs").mkdir(parents=True, exist_ok=True)

            # 1. Valid JSON missing job_type
            (work / "runtime" / "jobs" / "mjob_missing_type.json").write_text(
                json.dumps({"job_id": "mjob_missing_type", "status": "running", "monster_id": "w1"}),
                encoding="utf-8",
            )
            # 2. Valid JSON with invalid seq="bad"
            (work / "runtime" / "jobs" / "mjob_bad_seq.json").write_text(
                json.dumps(
                    {
                        "job_id": "mjob_bad_seq",
                        "job_type": "reexam_only",
                        "status": "running",
                        "seq": "bad",
                        "monster_id": "w1",
                    }
                ),
                encoding="utf-8",
            )
            # 3. Same ID: local corrupt (seq="bad"), Drive valid completed mirror!
            (work / "runtime" / "jobs" / "mjob_mirror.json").write_text(
                json.dumps(
                    {
                        "job_id": "mjob_mirror",
                        "job_type": "reexam_only",
                        "status": "running",
                        "seq": "bad",
                        "monster_id": "w1",
                    }
                ),
                encoding="utf-8",
            )
            (drive / "runtime" / "jobs" / "mjob_mirror.json").write_text(
                json.dumps(
                    {
                        "job_id": "mjob_mirror",
                        "job_type": "reexam_only",
                        "status": "completed",
                        "seq": 5,
                        "attempt": 1,
                        "monster_id": "w1",
                        "worker_boot_id": "boot_old",
                        "created_at": "2026-12-31T00:00:00+08:00",
                        "updated_unix": 123.0,
                    }
                ),
                encoding="utf-8",
            )

            with patch.object(server, "DRIVE_ROOT", drive), patch.object(server, "WORK_ROOT", work):
                res = server.reconcile_persisted_state_on_startup()
                self.assertIn("mjob_mirror", res["preserved_terminal_jobs"])
                self.assertIn("mjob_bad_seq", res["corrupt_jobs"])
                self.assertIn("mjob_missing_type", res["corrupt_jobs"])
                polled = json.loads(server.api_poll_job("mjob_mirror"))
                self.assertEqual(polled["status"], "completed")
                self.assertEqual(polled["seq"], 5)

    # ------------------------------------------------------------------
    # P1 #1: Delayed cancelling progress write NEVER overwrites terminal Drive global & monster files
    # ------------------------------------------------------------------
    def test_p1_01_late_cancelling_never_overwrites_terminal_drive_global_and_monster_progress(self):
        server = self._fresh_server("p1_01")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            drive = root / "drive"
            work = root / "work"
            with patch.object(server, "DRIVE_ROOT", drive), patch.object(server, "WORK_ROOT", work):
                server.write_task_progress(
                    monster_id="wolf_01",
                    job_id="mjob_p1_01",
                    job_type="reexam_only",
                    stage="reexam_inference",
                    stage_display="复考推理",
                    status="cancelled",
                    detail="已确认取消",
                    overall_pct=50.0,
                    cancel_requested=True,
                    cancel_confirmed=True,
                    seq=4,
                    force_drive_sync=True,
                )
                # Delayed lower-seq cancelling arrives AFTER terminal cancelled!
                res = server.write_task_progress(
                    monster_id="wolf_01",
                    job_id="mjob_p1_01",
                    job_type="reexam_only",
                    stage="reexam_inference",
                    stage_display="取消中",
                    status="cancelling",
                    detail="迟到的取消中",
                    overall_pct=50.0,
                    cancel_requested=True,
                    cancel_confirmed=False,
                    seq=3,
                    force_drive_sync=True,
                )
                self.assertEqual(res["_write_meta"]["drive_skipped_stale"], 2)
                for p in (
                    work / "runtime" / "current_task_progress.json",
                    drive / "runtime" / "current_task_progress.json",
                    work / "work" / "wolf_01" / "task_progress.json",
                    drive / "monsters" / "wolf_01" / "task_progress.json",
                ):
                    data = json.loads(p.read_text(encoding="utf-8"))
                    self.assertEqual(data["status"], "cancelled")
                    self.assertEqual(data["seq"], 4)

    # ------------------------------------------------------------------
    # P1 #2: Slow Drive idempotency disk scan does NOT hold ASYNC_JOB_LOCK or delay cancel signal
    # ------------------------------------------------------------------
    def test_p1_02_concurrent_slow_idempotency_disk_scan_never_blocks_cancel_signal(self):
        server = self._fresh_server("p1_02")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            drive = root / "drive"
            work = root / "work"
            scan_started = threading.Event()

            orig_scan = server._scan_disk_for_idempotency

            def slow_scan(*args, **kwargs):
                scan_started.set()
                time.sleep(0.4)
                return orig_scan(*args, **kwargs)

            with (
                patch.object(server, "DRIVE_ROOT", drive),
                patch.object(server, "WORK_ROOT", work),
                patch.object(server, "_scan_disk_for_idempotency", side_effect=slow_scan),
            ):
                sig_t: dict[str, float] = {}
                server.ASYNC_JOBS["mjob_running_now"] = {
                    "job_id": "mjob_running_now",
                    "job_type": "train_monster_probe",
                    "monster_id": "wolf_01",
                    "attempt": 1,
                    "seq": 2,
                    "status": "running",
                    "stage": "training",
                    "worker_boot_id": server.WORKER_BOOT_ID,
                    "created_at": "2026-12-31T00:00:00+08:00",
                    "updated_unix": time.time(),
                }
                server.ASYNC_CANCEL_CTXS["mjob_running_now"] = types.SimpleNamespace(
                    request_cancel=lambda reason="": sig_t.__setitem__("t", time.monotonic())
                )

                sub_result: dict[str, str] = {}

                def _do_sub():
                    sub_result["raw"] = server.api_submit_job(
                        "noop", "wolf_02", json.dumps({"idempotency_key": "slow_idem_key"})
                    )

                t_sub = threading.Thread(target=_do_sub, daemon=True)
                t_sub.start()
                self.assertTrue(scan_started.wait(timeout=2.0))

                t_req = time.monotonic()
                c_resp = json.loads(server.api_cancel_job("mjob_running_now"))
                sig_ms = (sig_t["t"] - t_req) * 1000.0
                self.assertEqual(c_resp["status"], "cancelling")
                self.assertLess(sig_ms, 100.0, f"Cancel signal blocked by idempotency scan: {sig_ms:.1f}ms")
                t_sub.join(timeout=3.0)
                sub_jid = json.loads(sub_result["raw"])["job_id"]
                deadline = time.time() + 3.0
                while time.time() < deadline:
                    if json.loads(server.api_poll_job(sub_jid))["status"] == "completed":
                        break
                    time.sleep(0.02)
                self.assertTrue(server._flush_ordered_writer(timeout=3.0))

    # ------------------------------------------------------------------
    # P1 #3: Worker periodic Drive training publisher + non-blocking single-flight telemetry sampler
    # ------------------------------------------------------------------
    def test_p1_03_worker_periodic_training_publisher_and_nonblocking_telemetry_sampler(self):
        server = self._fresh_server("p1_03")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            drive = root / "drive"
            work = root / "work"
            m_drive = drive / "monsters" / "wolf_tr"
            m_work = work / "work" / "wolf_tr"
            m_drive.mkdir(parents=True, exist_ok=True)
            m_work.mkdir(parents=True, exist_ok=True)
            (m_drive / "rigged_pruned.blend").write_bytes(b"blend")
            (m_drive / "studio_rig_meta.json").write_text(json.dumps({"bones": {"ROOT": {}}}), encoding="utf-8")

            observed_drive_epochs: list[int] = []
            orig_write = server.atomic_write_json

            def capture_drive_writes(target, data):
                if target == (m_drive / "task_progress.json") and data.get("stage") == "training":
                    if data.get("epoch"):
                        observed_drive_epochs.append(int(data["epoch"]))
                    # Trainer/publisher must NEVER mark training job completed before exam!
                    self.assertEqual(data["status"], "running")
                return orig_write(target, data)

            def fake_train_subproc(cmd, *, cancel_ctx=None, env=None, cwd=None):
                mode = cmd[cmd.index("--mode") + 1]
                if mode == "train":
                    pf = Path(cmd[cmd.index("--progress_file") + 1])
                    ckpt = Path(cmd[cmd.index("--ckpt_path") + 1])
                    for ep in (1, 2, 3):
                        pf.write_text(
                            json.dumps(
                                {
                                    "monster_id": "wolf_tr",
                                    "job_id": env["MONSTER_ACTIVE_JOB_ID"],
                                    "stage": "training",
                                    "epoch": ep,
                                    "epochs": 3,
                                    "overall_pct": round(ep / 3 * 100.0, 1),
                                    "stage_completed": ep == 3,
                                    "train_loss": 0.5 / ep,
                                }
                            ),
                            encoding="utf-8",
                        )
                        time.sleep(0.14)
                    ckpt.write_bytes(b"ckpt")
                    ckpt.with_suffix(".training.json").write_text(
                        json.dumps({"training_config": {"epochs": 3}, "best_validation_loss": 0.1}),
                        encoding="utf-8",
                    )
                elif mode == "render_exam":
                    out_dir = Path(cmd[cmd.index("--out_dir") + 1])
                    out_dir.mkdir(parents=True, exist_ok=True)
                    (out_dir / "exam_gt.json").write_text("{}", encoding="utf-8")
                elif mode == "exam":
                    out_json = Path(cmd[cmd.index("--out_json") + 1])
                    out_json.write_text(json.dumps({"exam_passed": True}), encoding="utf-8")

            with (
                patch.object(server, "DRIVE_ROOT", drive),
                patch.object(server, "WORK_ROOT", work),
                patch.object(server, "dataset_cache_matches", return_value=True),
                patch.object(server, "atomic_write_json", side_effect=capture_drive_writes),
                patch.object(server, "_run_managed_subprocess", side_effect=fake_train_subproc),
                patch.dict(os.environ, {"MONSTER_TRAIN_PUBLISH_INTERVAL_SEC": "0.06"}),
            ):
                rep = json.loads(server.api_train_monster_probe("wolf_tr", epochs=3))
                self.assertTrue(rep["exam_passed"])
                self.assertGreaterEqual(len(observed_drive_epochs), 2)

        # Non-blocking single-flight GPU telemetry sampler: 1.5s slow nvidia-smi does NOT block callers or duplicate probes!
        probe_calls = {"n": 0}
        probe_started = threading.Event()
        probe_gate = threading.Event()

        def slow_nvidia(*args, **kwargs):
            probe_calls["n"] += 1
            probe_started.set()
            probe_gate.wait(timeout=1.5)
            return "FakeGPU, 55, 1024, 16384\n"

        sampler = self.tp.GpuTelemetrySampler(min_interval_sec=0.01, stale_threshold_sec=10.0)
        try:
            with patch.object(subprocess, "check_output", side_effect=slow_nvidia):
                first_snap = sampler.snapshot(allow_subprocess=True)
                self.assertTrue(probe_started.wait(timeout=1.0), "Background probe should start asynchronously")
                t0 = time.monotonic()
                snaps = [first_snap, *[sampler.snapshot(allow_subprocess=True) for _ in range(5)]]
                elapsed_ms = (time.monotonic() - t0) * 1000.0
                self.assertLess(elapsed_ms, 150.0, f"Telemetry sampler blocked caller: {elapsed_ms:.1f}ms")
                self.assertEqual(probe_calls["n"], 1, "Single-flight sampler must NOT spawn duplicate probes!")
                self.assertTrue(all(s["telemetry_status"] in ("unknown", "cached") for s in snaps))
                probe_gate.set()
                deadline = time.time() + 2.0
                fresh = {}
                while time.time() < deadline:
                    fresh = sampler.snapshot(allow_subprocess=True)
                    if fresh.get("name") == "FakeGPU":
                        break
                    time.sleep(0.02)
                self.assertEqual(fresh.get("name"), "FakeGPU")
                self.assertEqual(fresh.get("telemetry_status"), "ok")
        finally:
            probe_gate.set()

    # ------------------------------------------------------------------
    # P1 #4: Invalid MONSTER_PYTHON doctor bootstrap, sys.path priority, & torch required for solve
    # ------------------------------------------------------------------
    def test_p1_04_invalid_monster_python_doctor_bootstrap_sys_path_and_torch_required(self):
        env_bad = os.environ.copy()
        env_bad["MONSTER_PYTHON"] = "/missing/review-python-does-not-exist"
        env_bad.pop("MONSTER_PYTHON_BOOTSTRAPPED", None)

        res_mjs = subprocess.run(
            ["node", str(PACKAGE_ROOT / "scripts" / "run-python.mjs"), "--doctor"],
            cwd=str(REPO_ROOT),
            env=env_bad,
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertTrue(res_mjs.stdout.strip(), f"run-python.mjs --doctor produced empty stdout: {res_mjs.stderr}")
        doc_mjs = json.loads(res_mjs.stdout)
        self.assertEqual(doc_mjs["python"]["source"], "explicit_env_invalid")
        self.assertFalse(doc_mjs["python"]["valid"])
        self.assertIn("torch", doc_mjs["vnext_solver_deps"]["required"])
        solve_entries = [v for k, v in doc_mjs["commands"].items() if "solve" in k]
        self.assertTrue(solve_entries and all("torch" in e["required_modules"] for e in solve_entries))

        res_sop = subprocess.run(
            [
                "node",
                str(PACKAGE_ROOT / "scripts" / "run-python.mjs"),
                str(PACKAGE_ROOT / "skills" / "monster-workflow" / "scripts" / "monster_sop.py"),
                "doctor",
            ],
            cwd=str(REPO_ROOT),
            env=env_bad,
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertTrue(res_sop.stdout.strip(), f"monster_sop.py doctor produced empty stdout: {res_sop.stderr}")
        doc_sop = json.loads(res_sop.stdout)
        self.assertEqual(doc_sop["python"]["source"], "explicit_env_invalid")
        self.assertFalse(doc_sop["python"]["valid"])

        # sys.path priority: explicit MONSTER_PACKAGE_ROOT venv MUST land ahead of registered runtime venv!
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            py_ver = f"python{sys.version_info.major}.{sys.version_info.minor}"
            explicit_pkg = root / "explicit_pkg"
            explicit_sp = explicit_pkg / ".venv" / "lib" / py_ver / "site-packages"
            reg_sp = root / "registered_venv" / ".venv" / "lib" / py_ver / "site-packages"
            explicit_sp.mkdir(parents=True, exist_ok=True)
            reg_sp.mkdir(parents=True, exist_ok=True)
            fake_sys_path = [str(root / "stdlib")]
            with (
                patch.object(sys, "path", fake_sys_path),
                patch.object(
                    self.env_mod,
                    "resolve_venv_site_packages",
                    return_value=[explicit_sp, reg_sp],
                ),
            ):
                self.env_mod.ensure_resolved_site_packages(env={"MONSTER_PACKAGE_ROOT": str(explicit_pkg)})
                self.assertEqual(fake_sys_path[0], str(explicit_sp))
                self.assertIn(str(reg_sp), fake_sys_path)
                self.assertLess(fake_sys_path.index(str(explicit_sp)), fake_sys_path.index(str(reg_sp)))

    # ------------------------------------------------------------------
    # P1 #5: Reexam staged frame verification & atomic Drive publish protect previous verified bundle
    # ------------------------------------------------------------------
    def test_p1_05_reexam_frame_staging_and_atomic_publish_protect_previous_bundle(self):
        pr = _load_module("r1_pipeline_runner_p1_05", "worker/pipeline_runner.py")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            drive = root / "drive"
            work = root / "work"
            m_drive = drive / "monsters" / "wolf_atomic"
            m_work = work / "work" / "wolf_atomic"
            m_drive.mkdir(parents=True, exist_ok=True)
            (m_drive / "rigged_pruned.blend").write_bytes(b"blend_v1")
            (m_drive / "studio_rig_meta.json").write_text(json.dumps({"bones": {"ROOT": {}}}), encoding="utf-8")
            (m_drive / "dinov2_head.pt").write_bytes(b"ckpt_v1")

            def attempt1_cmd(cmd):
                mode = cmd[cmd.index("--mode") + 1]
                if mode == "render_exam":
                    out_dir = Path(cmd[cmd.index("--out_dir") + 1])
                    frames_dir = out_dir / "exam_frames"
                    frames_dir.mkdir(parents=True, exist_ok=True)
                    (frames_dir / "exam_0000.jpg").write_bytes(b"PNG_GOOD_V1")
                    (out_dir / "exam_gt.json").write_text(
                        json.dumps({"frames": [{"frame": 0, "image": "exam_0000.jpg", "bones": {}}]}),
                        encoding="utf-8",
                    )
                elif mode == "exam":
                    out_json = Path(cmd[cmd.index("--out_json") + 1])
                    ex_dir = Path(cmd[cmd.index("--exam_dir") + 1])
                    out_json.write_text(json.dumps({"exam_passed": True, "tag": "v1_good"}), encoding="utf-8")
                    (ex_dir / "exam_pred_traj.json").write_text(json.dumps({"frames": [1]}), encoding="utf-8")
                elif mode == "bake_ik":
                    Path(cmd[cmd.index("--out_glb") + 1]).write_bytes(b"GLB_V1_GOOD")
                elif mode == "verify_exam_glb":
                    Path(cmd[cmd.index("--out_report") + 1]).write_text(
                        json.dumps(
                            {
                                "glb_roundtrip_verified": True,
                                "exam_passed": True,
                                "baked_glb": "stage4_reexam_fixed.glb",
                                "tag": "v1_good",
                            }
                        ),
                        encoding="utf-8",
                    )

            with patch.object(pr, "DRIVE_ROOT", drive), patch.object(pr, "WORK_ROOT", work):
                rep1 = pr.reexam_existing_monster("wolf_atomic", rerender_exam=True, run_cmd_fn=attempt1_cmd)
                self.assertTrue(rep1["verification_complete"])
                self.assertEqual((m_drive / "stage4_reexam_fixed.glb").read_bytes(), b"GLB_V1_GOOD")
                self.assertEqual(
                    (m_work / "studio_exam" / "exam_frames" / "exam_0000.jpg").read_bytes(), b"PNG_GOOD_V1"
                )

                # Attempt 2: render_exam crashes mid-render -> previous verified frames & exam_gt.json MUST stay intact!
                def interrupted_render(cmd):
                    mode = cmd[cmd.index("--mode") + 1]
                    if mode == "render_exam":
                        out_dir = Path(cmd[cmd.index("--out_dir") + 1])
                        frames_dir = out_dir / "exam_frames"
                        frames_dir.mkdir(parents=True, exist_ok=True)
                        (frames_dir / "exam_0000.jpg").write_bytes(b"PARTIAL_CORRUPT")
                        raise RuntimeError("GPU OOM mid-render")

                with self.assertRaises(RuntimeError):
                    pr.reexam_existing_monster("wolf_atomic", rerender_exam=True, run_cmd_fn=interrupted_render)
                self.assertEqual(
                    (m_work / "studio_exam" / "exam_frames" / "exam_0000.jpg").read_bytes(), b"PNG_GOOD_V1"
                )

                # Attempt 3: bake_ik produces new GLB, but verify_exam_glb produces invalid empty report ->
                # Drive fixed entry points MUST keep V1's consistent verified bundle!
                def failed_verify_cmd(cmd):
                    mode = cmd[cmd.index("--mode") + 1]
                    if mode == "exam":
                        out_json = Path(cmd[cmd.index("--out_json") + 1])
                        ex_dir = Path(cmd[cmd.index("--exam_dir") + 1])
                        out_json.write_text(json.dumps({"exam_passed": True, "tag": "v3_bad"}), encoding="utf-8")
                        (ex_dir / "exam_pred_traj.json").write_text(
                            json.dumps({"frames": [1, 2], "nonce": time.time_ns()}), encoding="utf-8"
                        )
                    elif mode == "bake_ik":
                        Path(cmd[cmd.index("--out_glb") + 1]).write_bytes(b"GLB_V3_UNVERIFIED")
                    elif mode == "verify_exam_glb":
                        Path(cmd[cmd.index("--out_report") + 1]).write_text("{}", encoding="utf-8")

                rep3 = pr.reexam_existing_monster("wolf_atomic", rerender_exam=False, run_cmd_fn=failed_verify_cmd)
                self.assertFalse(rep3["verification_complete"])
                self.assertFalse(rep3["published_to_drive"])
                self.assertEqual((m_drive / "stage4_reexam_fixed.glb").read_bytes(), b"GLB_V1_GOOD")
                self.assertEqual(
                    json.loads((m_drive / "exam_report.json").read_text(encoding="utf-8"))["tag"], "v1_good"
                )
                self.assertTrue(Path(rep3["attempt_manifest_path"]).is_file())

    # ------------------------------------------------------------------
    # Observations #1 & #2: Strict external verifier + runtime.md alignment
    # ------------------------------------------------------------------
    def test_obs_01_02_strict_external_verifier_and_runtime_doc_alignment(self):
        # Obs #1a: interpret_external_verifier_result rejects {"verified_terminated": False}
        self.assertFalse(self.tp.interpret_external_verifier_result({"verified_terminated": False}))
        self.assertFalse(
            self.tp.interpret_external_verifier_result({"verified_terminated": True, "termination_state": "unverified"})
        )
        self.assertTrue(self.tp.interpret_external_verifier_result(True))
        self.assertTrue(
            self.tp.interpret_external_verifier_result({"verified_terminated": True, "termination_state": "verified"})
        )

        server = self._fresh_server("obs_01")
        with tempfile.TemporaryDirectory() as tmp:
            drive = Path(tmp) / "drive"
            work = Path(tmp) / "work"
            with patch.object(server, "DRIVE_ROOT", drive), patch.object(server, "WORK_ROOT", work):
                rep = server.GUARD.request_safe_shutdown(
                    reason="obs1_check",
                    external_unassign_fn=lambda: None,
                    external_verifier_fn=lambda: {"verified_terminated": False},
                )
            self.assertFalse(rep["verified_terminated"])
            self.assertEqual(rep["termination_state"], "unverified")

            # Obs #1b: sop_colab_guard MUST NOT mark RELEASED when external_verifier returns {"verified_terminated": False}!
            ws = Path(tmp) / "ws"
            proj = Path(tmp) / "proj"
            (proj / "var" / "monster").mkdir(parents=True, exist_ok=True)
            reg_f = drive / "runtime" / "endpoint_registry.json"
            reg_f.parent.mkdir(parents=True, exist_ok=True)
            reg_f.write_text(
                json.dumps({"worker_boot_id": "b1", "url": "https://x.example", "token": "t"}), encoding="utf-8"
            )
            m_drive = drive / "monsters" / "wolf_01"
            m_drive.mkdir(parents=True, exist_ok=True)
            (m_drive / "candidates_contact_sheet.jpg").write_bytes(b"jpg")
            (m_drive / "studio_rig_meta.json").write_text("{}", encoding="utf-8")

            class FakeClient:
                @classmethod
                def from_registry(cls, *args, **kwargs):
                    return cls()

                def heartbeat(self):
                    return {"status": "READY", "active_job_count": 0, "queued_job_count": 0, "worker_boot_id": "b1"}

                def shutdown(self, *args, **kwargs):
                    return {"allowed": True, "termination_state": "terminating", "verified_terminated": False}

            with (
                patch.dict(os.environ, {"MONSTER_WORKSPACE_ROOT": str(ws)}),
                patch.object(self.client_mod, "MonsterClient", FakeClient),
                patch("monster_client.MonsterClient", FakeClient),
            ):
                decision = self.guard_mod.execute_safe_shutdown(
                    monster_id="wolf_01",
                    reason="after_stage1_rig",
                    project_root=proj,
                    drive_root=drive,
                    registry_path=reg_f,
                    external_verifier=lambda: {"verified_terminated": False},
                    dry_run=False,
                )
            self.assertFalse(decision["verified_terminated"])
            self.assertNotEqual(decision["termination_state"], "verified")
            self.assertTrue(decision["lease_retained"])

        # Obs #2: runtime.md aligned with read-only doctor & explicit --prepare-client-env
        rt_doc = (PACKAGE_ROOT / "skills" / "monster-workflow" / "references" / "runtime.md").read_text(
            encoding="utf-8"
        )
        self.assertNotIn("首次调用自动准备", rt_doc)
        self.assertIn("--prepare-client-env", rt_doc)


if __name__ == "__main__":
    unittest.main()
