#!/usr/bin/env python3
"""Round 3 convergence regression tests for all 4 remaining findings from Codex Round 3 review.

Covers:
  1. P0 #3: Expired foreign boot lease startup takeover in real order
     (`reconcile_persisted_state_on_startup` -> `register_boot_lease`) +
     fenced old boot MUST NOT execute `api_shutdown` / `unassign` or overwrite new owner's registry.
  2. P0 #5: Full end-to-end SOP safe shutdown chain
     (`execute_safe_shutdown` -> `MonsterClient.shutdown` -> `server.api_shutdown`)
     accepting prefixed `sop_safe_shutdown:<gate>:<monster_id>` for BOTH valid gates
     (`stage1_candidates_fetched`, `final_batch_approved`), plus production `stage_state.json`
     (`sop_ledger`) + current-batch full action set & per-action Drive archive enforcement.
  3. P0 #7: ComfyUI POST-received-not-yet-enqueued window MUST NOT false-confirm cancel
     on transiently empty `/queue`, then detects `client_id` upon enqueue on subsequent `poll`,
     sends `/interrupt`, and transitions cleanly to `cancelled/True` only after queue clears.
  4. P1 #5: Legacy Drive upgrade without `latest_verified_reexam.json` pointer encountering
     single EIO on the 2nd (GLB) or 3rd (roundtrip) fixed file rolls back ALL 3 fixed files
     to v1 (0 mixed files) and returns mutually consistent v2 attempt paths in `artifacts.*.path`.
"""

from __future__ import annotations

import hashlib
import http.server
import importlib.util
import json
import sys
import tempfile
import threading
import time
import types
import unittest
from pathlib import Path
from unittest.mock import patch

PACKAGE_ROOT = Path(__file__).resolve().parents[1]
WORKER_DIR = PACKAGE_ROOT / "worker"
INTEGRATION_DIR = PACKAGE_ROOT / "integration"
SCRIPTS_DIR = PACKAGE_ROOT / "skills" / "monster-workflow" / "scripts"
for _p in (str(WORKER_DIR), str(INTEGRATION_DIR), str(SCRIPTS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import monster_client as mc  # noqa: E402
import pipeline_runner as pr  # noqa: E402
import sop_colab_guard  # noqa: E402
import sop_gate  # noqa: E402


def _load_fresh_server(tag: str):
    spec = importlib.util.spec_from_file_location(
        f"colab_g4_worker_server_r3_{tag}_{time.time_ns()}",
        WORKER_DIR / "colab_g4_worker_server.py",
    )
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _make_fake_colab_runtime(unassign_calls: list[dict], done_ev: threading.Event | None = None):
    google_mod = types.ModuleType("google")
    colab_mod = types.ModuleType("google.colab")
    runtime_mod = types.ModuleType("google.colab.runtime")

    def _unassign():
        unassign_calls.append({"ts": time.time()})
        if done_ev is not None:
            done_ev.set()

    runtime_mod.unassign = _unassign  # type: ignore[attr-defined]
    colab_mod.runtime = runtime_mod  # type: ignore[attr-defined]
    google_mod.colab = colab_mod  # type: ignore[attr-defined]
    return {
        "google": google_mod,
        "google.colab": colab_mod,
        "google.colab.runtime": runtime_mod,
    }


class TestRound3ReviewRegressions(unittest.TestCase):
    # ------------------------------------------------------------------
    # 1. P0 #3: Expired lease startup takeover + fenced shutdown guard
    # ------------------------------------------------------------------
    def test_r3_01_expired_lease_startup_takeover_and_fenced_shutdown_rejected(self):
        srv_new = _load_fresh_server("r3_01_new")
        srv_old = _load_fresh_server("r3_01_old")
        srv_old.WORKER_BOOT_ID = "boot_old_expired"
        srv_new.WORKER_BOOT_ID = "boot_new_takeover"

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            drive = root / "drive"
            work_new = root / "work_new"
            work_old = root / "work_old"
            reg_p = drive / "runtime" / "endpoint_registry.json"
            reg_p.parent.mkdir(parents=True, exist_ok=True)
            (drive / "runtime" / "jobs").mkdir(parents=True, exist_ok=True)

            now = time.time()
            # Pre-seed an EXPIRED ONLINE registry from dead old boot (heartbeat 3600s ago)
            reg_p.write_text(
                json.dumps(
                    {
                        "worker_boot_id": "boot_old_expired",
                        "status": "ONLINE",
                        "url": "https://old.gradio.live",
                        "started_at": now - 7200,
                        "last_heartbeat_unix": now - 3600,
                        "lease_expires_unix": now - 1800,
                    }
                ),
                encoding="utf-8",
            )
            # Pre-seed one old completed job and one old running job on Drive
            done_job = {
                "job_id": "job_done_old",
                "job_type": "noop",
                "monster_id": "wolf",
                "attempt": 1,
                "seq": 10,
                "status": "completed",
                "worker_boot_id": "boot_old_expired",
                "result": {"ok": True, "artifact": "preserved"},
                "updated_unix": now - 3700,
            }
            run_job = {
                "job_id": "job_run_old",
                "job_type": "train_monster_probe",
                "monster_id": "wolf",
                "attempt": 1,
                "seq": 5,
                "status": "running",
                "worker_boot_id": "boot_old_expired",
                "updated_unix": now - 3650,
            }
            (drive / "runtime" / "jobs" / "job_done_old.json").write_text(json.dumps(done_job), encoding="utf-8")
            (drive / "runtime" / "jobs" / "job_run_old.json").write_text(json.dumps(run_job), encoding="utf-8")

            # Part A: Real startup order: reconcile_persisted_state_on_startup -> register_boot_lease
            with patch.object(srv_new, "DRIVE_ROOT", drive), patch.object(srv_new, "WORK_ROOT", work_new):
                rec_rep = srv_new.reconcile_persisted_state_on_startup()
                self.assertTrue(rec_rep["exclusive_boot"], rec_rep)
                self.assertTrue(srv_new.GUARD.exclusive_boot)
                self.assertTrue(srv_new.GUARD.accepting_jobs)
                self.assertIn("job_done_old", rec_rep["preserved_terminal_jobs"])
                self.assertIn("job_run_old", rec_rep["interrupted_jobs"])

                # register_boot_lease MUST succeed cleanly right after reconcile!
                reg_out = srv_new.register_boot_lease(
                    {"url": "https://new.gradio.live", "token": "tok_new"},
                    start_renewer=False,
                )
                self.assertEqual(reg_out["worker_boot_id"], "boot_new_takeover")
                self.assertEqual(reg_out["status"], "ONLINE")

                # Verify Drive job files: completed preserved, running marked failed/interrupted
                done_after = json.loads((drive / "runtime" / "jobs" / "job_done_old.json").read_text(encoding="utf-8"))
                run_after = json.loads((drive / "runtime" / "jobs" / "job_run_old.json").read_text(encoding="utf-8"))
                self.assertEqual(done_after["status"], "completed")
                self.assertEqual(done_after["result"], {"ok": True, "artifact": "preserved"})
                self.assertEqual(run_after["status"], "failed")
                self.assertTrue(run_after["interrupted"])

                # Verify new instance can admit a new job normally
                sub = json.loads(srv_new.api_submit_job("noop", "wolf", "{}"))
                self.assertEqual(sub.get("job_type"), "noop")
                self.assertNotEqual(sub.get("status"), "rejected")
                # Wait briefly for noop async thread to settle
                for _ in range(40):
                    pol = json.loads(srv_new.api_poll_job(sub["job_id"]))
                    if pol.get("status") == "completed":
                        break
                    time.sleep(0.05)
                self.assertEqual(pol.get("status"), "completed")

            # Part B: Fenced old boot receives api_shutdown -> MUST reject, 0 unassign, new owner registry untouched!
            unassign_calls: list[dict] = []
            fake_mods = _make_fake_colab_runtime(unassign_calls)
            with (
                patch.object(srv_old, "DRIVE_ROOT", drive),
                patch.object(srv_old, "WORK_ROOT", work_old),
                patch.dict(sys.modules, fake_mods),
                patch.object(srv_old.time, "sleep", lambda _s: None),
            ):
                # Subcase B1: old boot has not noticed takeover yet (exclusive_boot still True in memory)
                srv_old.GUARD.exclusive_boot = True
                srv_old.GUARD.accepting_jobs = True
                req_payload = json.dumps(
                    {
                        "reason": "sop_safe_shutdown:stage1_candidates_fetched:wolf",
                        "expected_boot_id": "boot_old_expired",
                        "stage_gate_verified": True,
                        "archive_verified": True,
                    }
                )
                shut_rep = json.loads(srv_old.api_shutdown(req_payload))
                self.assertFalse(shut_rep["allowed"], shut_rep)
                self.assertEqual(shut_rep["termination_state"], "fenced_non_exclusive")
                self.assertFalse(srv_old.GUARD.exclusive_boot)
                self.assertFalse(srv_old.GUARD.accepting_jobs)
                self.assertEqual(len(unassign_calls), 0)

                # Subcase B2: even direct request_safe_shutdown with force=True on fenced boot MUST be rejected!
                forced_rep = srv_old.GUARD.request_safe_shutdown(
                    reason="forced_old_boot",
                    force=True,
                    external_unassign_fn=lambda: unassign_calls.append({"forced": True}),
                )
                self.assertFalse(forced_rep["allowed"])
                self.assertEqual(forced_rep["termination_state"], "fenced_non_exclusive")
                self.assertEqual(len(unassign_calls), 0)

                # New owner's endpoint_registry.json MUST remain ONLINE and completely intact!
                reg_now = json.loads(reg_p.read_text(encoding="utf-8"))
                self.assertEqual(reg_now["worker_boot_id"], "boot_new_takeover")
                self.assertEqual(reg_now["status"], "ONLINE")
                self.assertEqual(reg_now["url"], "https://new.gradio.live")

    # ------------------------------------------------------------------
    # 2. P0 #5: End-to-end SOP shutdown chain + stage_state.json full batch check
    # ------------------------------------------------------------------
    def test_r3_02_sop_end_to_end_shutdown_chain_and_stage_state_full_batch_check(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            proj = root / "project"
            drive = root / "drive"
            work = root / "work"
            (drive / "monsters" / "wolf").mkdir(parents=True, exist_ok=True)
            (proj / "var" / "monster").mkdir(parents=True, exist_ok=True)

            # Part A: Real chain execute_safe_shutdown -> MonsterClient.shutdown -> server.api_shutdown
            for gate_name in ("stage1_candidates_fetched", "final_batch_approved"):
                srv = _load_fresh_server(f"r3_02_{gate_name}")
                srv.WORKER_BOOT_ID = f"boot_{gate_name}"
                unassign_calls: list[dict] = []
                unassign_ev = threading.Event()
                fake_mods = _make_fake_colab_runtime(unassign_calls, done_ev=unassign_ev)
                wire_reasons_seen: list[str] = []

                class _DirectServerBridge:
                    def predict(self, *args, api_name=""):
                        if api_name == "/heartbeat":
                            return srv.api_heartbeat()
                        if api_name == "/shutdown":
                            wire_reasons_seen.append(str(args[0]))
                            return srv.api_shutdown(args[0])
                        raise AssertionError(f"Unexpected api_name: {api_name}")

                # Prepare gate evidence for each valid SOP release point
                if gate_name == "stage1_candidates_fetched":
                    cand_dir = (
                        sop_colab_guard.resolve_scratch_dirs(proj, "wolf", create=True)["work_dir"] / "candidates"
                    )
                    cand_dir.mkdir(parents=True, exist_ok=True)
                    for idx in range(1, 5):
                        (cand_dir / f"candidate_{idx}.glb").write_bytes(b"glTF" + bytes([idx]) * 16)
                else:
                    # Production save_ledger writes into stage_state.json["sop_ledger"]!
                    ledger = sop_gate.load_ledger("wolf", project_root=proj, drive_root=drive)
                    for gname in ("G1", "G2", "G3"):
                        ledger["gates"][gname]["status"] = "approved"
                        ledger["gates"][gname]["user_decision"] = "approved"
                    ledger["gates"]["G1"]["bone_naming_validation"] = {"valid": True}
                    ledger["gates"]["final_batch"]["status"] = "approved"
                    ledger["gates"]["final_batch"]["user_decision"] = "approved"
                    ledger["gates"]["final_batch"]["clips"] = {
                        "idle": {"decision": "approved"},
                        "walk": {"decision": "approved"},
                    }
                    sop_gate.save_ledger(ledger, project_root=proj, drive_root=drive)

                client = mc.MonsterClient.__new__(mc.MonsterClient)
                client.url = "https://mock.gradio.live"
                client.username = "monster"
                client.token = "tok"
                client.output_dir = root / "dl"
                client._client = _DirectServerBridge()
                client._last_heartbeat = {}
                client._missing_endpoints_by_boot = {}

                with (
                    patch.object(srv, "DRIVE_ROOT", drive),
                    patch.object(srv, "WORK_ROOT", work),
                    patch.object(sop_colab_guard, "REPO_ROOT", proj),
                    patch.object(sop_colab_guard, "_detect_other_local_monster_processes", return_value=[]),
                    patch.object(mc, "REPO_ROOT", proj),
                    patch.object(mc.MonsterClient, "from_registry", return_value=client),
                    patch.dict(sys.modules, fake_mods),
                    patch.object(srv.time, "sleep", lambda _s: None),
                ):
                    reg_p = drive / "runtime" / "endpoint_registry.json"
                    srv.register_boot_lease({"url": "https://mock.gradio.live", "token": "tok"}, start_renewer=False)
                    res = sop_colab_guard.execute_safe_shutdown(
                        "wolf",
                        gate_name,
                        session_id="sess_wolf",
                        project_root=proj,
                        drive_root=drive,
                        registry_path=reg_p,
                        dry_run=False,
                    )
                    self.assertTrue(res["allowed"], f"{gate_name} unexpectedly blocked: {res}")
                    self.assertTrue(res["executed"], res)
                    self.assertTrue(res["shutdown_response"]["allowed"], res["shutdown_response"])
                    self.assertEqual(len(wire_reasons_seen), 1)
                    self.assertIn(f"sop_safe_shutdown:{gate_name}:wolf", wire_reasons_seen[0])
                    self.assertTrue(unassign_ev.wait(timeout=2.0), f"{gate_name} did not invoke runtime.unassign")
                    self.assertEqual(len(unassign_calls), 1)

            # Invalid prefixed reason and null/null direct payload MUST still be rejected with 0 unassign!
            (drive / "runtime" / "endpoint_registry.json").unlink(missing_ok=True)
            srv_inv = _load_fresh_server("r3_02_invalid")
            unassign_inv: list[dict] = []
            with (
                patch.object(srv_inv, "DRIVE_ROOT", drive),
                patch.object(srv_inv, "WORK_ROOT", work),
                patch.dict(sys.modules, _make_fake_colab_runtime(unassign_inv)),
                patch.object(srv_inv.time, "sleep", lambda _s: None),
            ):
                srv_inv.register_boot_lease({"url": "https://mock.gradio.live", "token": "tok"}, start_renewer=False)
                bad_pref = json.loads(
                    srv_inv.api_shutdown(
                        json.dumps(
                            {
                                "reason": "sop_safe_shutdown:bogus_gate:wolf",
                                "stage_gate_verified": True,
                                "archive_verified": True,
                            }
                        )
                    )
                )
                self.assertFalse(bad_pref["allowed"])
                bad_null = json.loads(
                    srv_inv.api_shutdown(
                        json.dumps(
                            {
                                "reason": "local_scheduler_explicit_shutdown",
                                "stage_gate_verified": None,
                                "archive_verified": None,
                            }
                        )
                    )
                )
                self.assertFalse(bad_null["allowed"])
                self.assertEqual(len(unassign_inv), 0)

            # Part B: Production stage_state.json + current-batch full action set & per-action Drive archive check
            m_drive = drive / "monsters" / "bear"
            (m_drive / "animations").mkdir(parents=True, exist_ok=True)
            # Case B1: stage_state.json approves ONLY `idle`, request `walk:loop` -> 0 unassign!
            ledger_bear = sop_gate.load_ledger("bear", project_root=proj, drive_root=drive)
            ledger_bear["gates"]["final_batch"]["status"] = "approved"
            ledger_bear["gates"]["final_batch"]["user_decision"] = "approved"
            ledger_bear["gates"]["final_batch"]["clips"] = {"idle": {"decision": "approved"}}
            sop_gate.save_ledger(ledger_bear, project_root=proj, drive_root=drive)
            self.assertTrue((m_drive / "stage_state.json").is_file())
            self.assertFalse((m_drive / "audit_ledger.json").exists())

            (drive / "runtime" / "endpoint_registry.json").unlink(missing_ok=True)
            srv_b = _load_fresh_server("r3_02_batch")
            unassign_b: list[dict] = []
            unassign_b_ev = threading.Event()
            with (
                patch.object(srv_b, "DRIVE_ROOT", drive),
                patch.object(srv_b, "WORK_ROOT", work),
                patch.dict(sys.modules, _make_fake_colab_runtime(unassign_b, done_ev=unassign_b_ev)),
                patch.object(srv_b.time, "sleep", lambda _s: None),
            ):
                srv_b.register_boot_lease({"url": "https://mock.gradio.live", "token": "tok"}, start_renewer=False)

                def _fake_runner_walk_only(cmd, *, cancel_ctx=None, env=None, cwd=None):
                    (m_drive / "animations" / "walk_animated.glb").write_bytes(b"glTF_walk_data")

                with patch.object(srv_b, "_run_managed_subprocess", side_effect=_fake_runner_walk_only):
                    # B1: Only `idle` approved in stage_state.json, requesting `walk:loop` -> RETAINED (0 unassign)
                    srv_b.api_generate_actions_batch(
                        "bear", "walk:loop", bake_glb_on_cloud=True, auto_shutdown_after=True
                    )
                    self.assertFalse(srv_b.GUARD.last_shutdown_report["allowed"])
                    self.assertEqual(len(unassign_b), 0)

                    # B2: Approve BOTH `idle` and `walk` in stage_state.json, request `idle:loop walk:loop`,
                    #     but runner ONLY produced `walk_animated.glb` (missing `idle_animated.glb`) -> RETAINED (0 unassign)!
                    ledger_bear["gates"]["final_batch"]["clips"] = {
                        "idle": {"decision": "approved"},
                        "walk": {"decision": "approved"},
                    }
                    sop_gate.save_ledger(ledger_bear, project_root=proj, drive_root=drive)
                    srv_b.api_generate_actions_batch(
                        "bear", "idle:loop walk:loop", bake_glb_on_cloud=True, auto_shutdown_after=True
                    )
                    self.assertFalse(srv_b.GUARD.last_shutdown_report["allowed"])
                    self.assertEqual(len(unassign_b), 0)

                # B3: Runner produces BOTH `idle_animated.glb` & `walk_animated.glb` on Drive while stage_state.json
                #     approves BOTH -> ALLOWED (1 unassign)!
                def _fake_runner_both(cmd, *, cancel_ctx=None, env=None, cwd=None):
                    (m_drive / "animations" / "idle_animated.glb").write_bytes(b"glTF_idle_data")
                    (m_drive / "animations" / "walk_animated.glb").write_bytes(b"glTF_walk_data")

                with patch.object(srv_b, "_run_managed_subprocess", side_effect=_fake_runner_both):
                    srv_b.api_generate_actions_batch(
                        "bear", "idle:loop walk:loop", bake_glb_on_cloud=True, auto_shutdown_after=True
                    )
                    self.assertTrue(srv_b.GUARD.last_shutdown_report["allowed"], srv_b.GUARD.last_shutdown_report)
                    self.assertTrue(unassign_b_ev.wait(timeout=2.0))
                    self.assertEqual(len(unassign_b), 1)

    # ------------------------------------------------------------------
    # 3. P0 #7: ComfyUI POST received but not yet enqueued -> NEVER false-confirm cancel
    # ------------------------------------------------------------------
    def test_r3_03_comfyui_post_received_before_enqueue_never_false_confirms_then_interrupts_on_poll(self):
        srv = _load_fresh_server("r3_03_comfy")
        post_body_read = threading.Event()
        allow_enqueue = threading.Event()
        allow_stop = threading.Event()
        allow_post_resp = threading.Event()
        comfy_state: dict = {
            "running": [],
            "interrupt_calls": [],
        }

        class _DelayedEnqueueComfyHandler(http.server.BaseHTTPRequestHandler):
            def log_message(self, format, *args):
                return

            def do_GET(self):
                if self.path == "/queue":
                    body = json.dumps(
                        {
                            "queue_running": [
                                [0, item["pid"], {}, {"client_id": item["cid"]}, []]
                                for item in list(comfy_state["running"])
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
                    cid = req_obj.get("client_id")
                    # Signal POST received BEFORE inserting into /queue!
                    post_body_read.set()
                    allow_enqueue.wait(timeout=10.0)
                    comfy_state["running"].append({"pid": "pid_delayed_enqueue_1", "cid": cid})
                    allow_post_resp.wait(timeout=10.0)
                    try:
                        self.send_response(200)
                        self.send_header("Content-Type", "application/json")
                        self.end_headers()
                        self.wfile.write(json.dumps({"prompt_id": "pid_delayed_enqueue_1"}).encode("utf-8"))
                    except BrokenPipeError:
                        pass
                elif self.path == "/interrupt":
                    comfy_state["interrupt_calls"].append(json.loads(raw.decode("utf-8") or "{}"))
                    if allow_stop.is_set():
                        comfy_state["running"].clear()
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.end_headers()
                    self.wfile.write(b"{}")
                else:
                    self.send_response(404)
                    self.end_headers()

        httpd = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _DelayedEnqueueComfyHandler)
        comfy_url = f"http://127.0.0.1:{httpd.server_port}"
        threading.Thread(target=httpd.serve_forever, daemon=True).start()
        try:
            with tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                drive = root / "drive"
                work = root / "work"
                idle_png = root / "idle_split.png"
                idle_png.write_bytes(b"\x89PNG\r\n\x1a\nFAKEPNG")
                comfy_dir = root / "fake_comfy"
                (comfy_dir / "input").mkdir(parents=True, exist_ok=True)
                child_code = (
                    "import json, os, sys, types, urllib.request\n"
                    "from pathlib import Path\n"
                    f"sys.path.insert(0, {str(WORKER_DIR)!r})\n"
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

                with (
                    patch.object(srv, "DRIVE_ROOT", drive),
                    patch.object(srv, "WORK_ROOT", work),
                    patch.object(srv, "COMFY_URL", comfy_url),
                ):
                    orig_run_sub = srv._run_managed_subprocess

                    def _redirect_child(cmd, *, cancel_ctx=None, env=None, cwd=None):
                        return orig_run_sub([sys.executable, "-c", child_code], cancel_ctx=cancel_ctx, env=env, cwd=cwd)

                    with patch.object(srv, "_run_managed_subprocess", side_effect=_redirect_child):
                        sub = json.loads(
                            srv.api_submit_job(
                                "generate_actions_batch",
                                "wolf",
                                json.dumps({"actions_csv": "walk:loop", "bake_glb_on_cloud": True}),
                            )
                        )
                        jid = sub["job_id"]
                        self.assertTrue(post_body_read.wait(timeout=8.0), "ComfyUI /prompt did not receive POST")
                        # Confirm /queue is STILL empty when cancel arrives!
                        self.assertEqual(comfy_state["running"], [])

                        # Step 1: Cancel while ComfyUI holds POST before enqueue -> MUST stay cancelling / unverified!
                        srv.api_cancel_job(jid)
                        deadline = time.time() + 8.0
                        while time.time() < deadline:
                            with srv.ASYNC_JOB_LOCK:
                                in_ctxs = jid in srv.ASYNC_CANCEL_CTXS
                            if not in_ctxs:
                                break
                            time.sleep(0.05)
                        self.assertFalse(in_ctxs, "Async worker did not unwind after cancel")

                        pol1 = json.loads(srv.api_poll_job(jid))
                        self.assertEqual(pol1["status"], "cancelling", pol1)
                        self.assertFalse(pol1["cancel_confirmed"], pol1)
                        self.assertEqual(pol1["cancel_ack"], "cancel_unverified_external_service", pol1)

                        # Step 2: Release enqueue (item now enters queue_running with client_id), keep allow_stop unset
                        allow_enqueue.set()
                        wait_q = time.time() + 5.0
                        while time.time() < wait_q and not comfy_state["running"]:
                            time.sleep(0.02)
                        self.assertEqual(len(comfy_state["running"]), 1)

                        pol2 = json.loads(srv.api_poll_job(jid))
                        # Worker MUST detect client_id, send /interrupt, and stay cancelling until queue clears!
                        self.assertGreaterEqual(len(comfy_state["interrupt_calls"]), 1)
                        self.assertEqual(pol2["status"], "cancelling", pol2)
                        self.assertFalse(pol2["cancel_confirmed"], pol2)

                        # Step 3: Allow server to stop on /interrupt -> next poll confirms cancelled/True!
                        allow_stop.set()
                        pol3 = json.loads(srv.api_poll_job(jid))
                        self.assertEqual(pol3["status"], "cancelled", pol3)
                        self.assertTrue(pol3["cancel_confirmed"], pol3)
                        self.assertEqual(pol3["cancel_ack"], "cancelled_confirmed", pol3)
                        self.assertEqual(comfy_state["running"], [])
        finally:
            allow_enqueue.set()
            allow_stop.set()
            allow_post_resp.set()
            httpd.shutdown()
            httpd.server_close()

    # ------------------------------------------------------------------
    # 4. P1 #5: Legacy Drive upgrade (no pointer) EIO on 2nd & 3rd file
    # ------------------------------------------------------------------
    def test_r3_04_legacy_no_pointer_upgrade_eio_on_second_and_third_file_rolls_back_all_fixed_and_returns_consistent_paths(
        self,
    ):
        v1_report = json.dumps({"version": "v1", "exam_passed": True}).encode("utf-8")
        v1_glb = b"glTF_V1_LEGACY_BINARY_CONTENT"
        v1_rt = json.dumps({"version": "v1", "glb_roundtrip_verified": True, "exam_passed": True}).encode("utf-8")

        for fail_target_name in ("stage4_reexam_fixed.glb", "exam_glb_roundtrip_report.json"):
            with self.subTest(fail_target_name=fail_target_name):
                with tempfile.TemporaryDirectory() as tmp:
                    root = Path(tmp)
                    drive = root / "drive"
                    work = root / "work"
                    m_drive = drive / "monsters" / "wolf"
                    m_drive.mkdir(parents=True, exist_ok=True)
                    (m_drive / "rigged_pruned.blend").write_bytes(b"BLENDER_RIG_V1")
                    (m_drive / "studio_rig_meta.json").write_text(
                        json.dumps({"bone_names": ["root", "spine"]}), encoding="utf-8"
                    )
                    (m_drive / "dinov2_head.pt").write_bytes(b"CKPT_V1")

                    # Pre-populate ONLY legacy v1 fixed files — NO latest_verified_reexam.json!
                    fixed_rep_p = m_drive / "exam_report.json"
                    fixed_glb_p = m_drive / "stage4_reexam_fixed.glb"
                    fixed_rt_p = m_drive / "exam_glb_roundtrip_report.json"
                    fixed_rep_p.write_bytes(v1_report)
                    fixed_glb_p.write_bytes(v1_glb)
                    fixed_rt_p.write_bytes(v1_rt)
                    pointer_p = m_drive / "latest_verified_reexam.json"
                    self.assertFalse(pointer_p.exists())

                    def _fake_run(cmd):
                        cmd_list = [str(c) for c in cmd]
                        mode = cmd_list[cmd_list.index("--mode") + 1]
                        if mode == "render_exam":
                            out_dir = Path(cmd_list[cmd_list.index("--out_dir") + 1])
                            ef_dir = out_dir / "exam_frames"
                            ef_dir.mkdir(parents=True, exist_ok=True)
                            (ef_dir / "exam_0000.jpg").write_bytes(b"JPEG_FRAME_0")
                            (out_dir / "exam_gt.json").write_text(
                                json.dumps({"frames": [{"image": "exam_0000.jpg", "frame": 0}]}), encoding="utf-8"
                            )
                        elif mode == "exam":
                            ex_dir = Path(cmd_list[cmd_list.index("--exam_dir") + 1])
                            rep_out = Path(cmd_list[cmd_list.index("--out_json") + 1])
                            rep_out.parent.mkdir(parents=True, exist_ok=True)
                            rep_out.write_text(
                                json.dumps({"version": "v2", "exam_passed": True, "mpjre_deg": 1.2}),
                                encoding="utf-8",
                            )
                            (ex_dir / "exam_pred_traj.json").write_text(
                                json.dumps({"version": "v2", "frames": [0]}), encoding="utf-8"
                            )
                        elif mode == "bake_ik":
                            glb_out = Path(cmd_list[cmd_list.index("--out_glb") + 1])
                            glb_out.parent.mkdir(parents=True, exist_ok=True)
                            glb_out.write_bytes(b"glTF_V2_NEW_ATTEMPT_BINARY")
                        elif mode == "verify_exam_glb":
                            rt_out = Path(cmd_list[cmd_list.index("--out_report") + 1])
                            rt_out.parent.mkdir(parents=True, exist_ok=True)
                            rt_out.write_text(
                                json.dumps(
                                    {
                                        "version": "v2",
                                        "glb_roundtrip_verified": True,
                                        "exam_passed": True,
                                        "baked_glb": "stage4_reexam_fixed.glb",
                                    }
                                ),
                                encoding="utf-8",
                            )

                    orig_atomic_copy = pr._atomic_copy_file
                    eio_injected = {"fired": False}

                    def _flaky_copy(src: Path, dst: Path) -> None:
                        # Inject single EIO ONLY when replacing the target legacy fixed file in monster_drive root!
                        if (
                            not eio_injected["fired"]
                            and Path(dst).parent == m_drive
                            and Path(dst).name == fail_target_name
                        ):
                            eio_injected["fired"] = True
                            raise OSError(f"simulated_drive_eio_on_{fail_target_name}")
                        orig_atomic_copy(src, dst)

                    with (
                        patch.object(pr, "DRIVE_ROOT", drive),
                        patch.object(pr, "WORK_ROOT", work),
                        patch.object(pr, "resolve_bpy_python", return_value=sys.executable),
                        patch.object(pr, "_atomic_copy_file", side_effect=_flaky_copy),
                    ):
                        rep = pr.reexam_existing_monster("wolf", rerender_exam=True, run_cmd_fn=_fake_run)

                    self.assertTrue(eio_injected["fired"])
                    self.assertFalse(rep["published_to_drive"], rep)
                    self.assertIn(f"simulated_drive_eio_on_{fail_target_name}", str(rep.get("publish_error")))
                    self.assertFalse(pointer_p.exists(), "Pointer must NOT be written when compat mirror failed")

                    # ALL 3 legacy fixed files on Drive MUST be 100% restored to v1 (ZERO v2/v1 mixing!)
                    self.assertEqual(fixed_rep_p.read_bytes(), v1_report)
                    self.assertEqual(fixed_glb_p.read_bytes(), v1_glb)
                    self.assertEqual(fixed_rt_p.read_bytes(), v1_rt)

                    # Returned artifacts.*.path MUST all point consistently to the verified v2 attempt dir!
                    drive_att_dir = Path(rep["drive_attempt_dir"])
                    for key in ("exam_report", "reexam_glb", "roundtrip_report"):
                        item = rep["artifacts"][key]
                        p = Path(item["path"])
                        self.assertEqual(p.parent, drive_att_dir, f"{key} path leaked fixed file: {p}")
                        self.assertTrue(p.is_file(), f"{key} path missing: {p}")
                        self.assertEqual(_sha256_bytes(p.read_bytes()), item["sha256"])
                        if key in ("exam_report", "roundtrip_report"):
                            self.assertEqual(json.loads(p.read_text(encoding="utf-8"))["version"], "v2")
                        else:
                            self.assertEqual(p.read_bytes(), b"glTF_V2_NEW_ATTEMPT_BINARY")


if __name__ == "__main__":
    unittest.main()
