"""Comprehensive P0/P1 regression suite covering Q2, Q3, Q4, Q5, Q6, Q10, and D1."""

from __future__ import annotations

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

ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = ROOT.parents[1]


def _load_module(name: str, rel_path: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / rel_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


class P0P1MonsterHardeningTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        for rel in ("worker", "integration", "scripts", "skills/monster-workflow/scripts"):
            p = str(ROOT / rel)
            if p not in sys.path:
                sys.path.insert(0, p)
        cls.tp = _load_module("hardening_task_progress", "worker/task_progress.py")
        cls.runtime = _load_module("hardening_colab_runtime", "scripts/colab_runtime.py")
        cls.guard = _load_module("hardening_sop_colab_guard", "skills/monster-workflow/scripts/sop_colab_guard.py")
        cls.client_mod = _load_module("hardening_monster_client", "integration/monster_client.py")
        cls.pipeline = _load_module("hardening_pipeline_runner", "worker/pipeline_runner.py")
        cls.env_mod = _load_module("hardening_monster_env", "scripts/monster_env.py")
        cls.sop_mod = _load_module("hardening_monster_sop", "skills/monster-workflow/scripts/monster_sop.py")

    def _fresh_server(self, tag: str):
        return _load_module(f"hardening_server_{tag}_{time.time_ns()}", "worker/colab_g4_worker_server.py")

    # ------------------------------------------------------------------
    # Q2: Dual-copy reconcile, exclusivity guard, durability visibility
    # ------------------------------------------------------------------
    def test_q2_non_exclusive_boot_enters_readonly_and_preserves_old_active_job(self):
        server = self._fresh_server("q2_readonly")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            drive = root / "drive"
            work = root / "work"
            # Another live Worker boot is still registered ONLINE recently.
            reg_p = drive / "runtime" / "endpoint_registry.json"
            reg_p.parent.mkdir(parents=True, exist_ok=True)
            reg_p.write_text(
                json.dumps({"status": "ONLINE", "worker_boot_id": "boot_other_live", "started_at": time.time()}),
                encoding="utf-8",
            )
            active_job = {
                "schema_version": 2,
                "job_id": "mjob_live_other",
                "job_type": "train_monster_probe",
                "monster_id": "wolf_01",
                "attempt": 1,
                "seq": 3,
                "status": "running",
                "stage": "training",
                "worker_boot_id": "boot_other_live",
                "created_at": "2026-12-31T00:00:00+08:00",
                "updated_unix": time.time(),
            }
            for p in (
                work / "runtime" / "jobs" / "mjob_live_other.json",
                drive / "runtime" / "jobs" / "mjob_live_other.json",
            ):
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_text(json.dumps(active_job), encoding="utf-8")

            with patch.object(server, "DRIVE_ROOT", drive), patch.object(server, "WORK_ROOT", work):
                summary = server.reconcile_persisted_state_on_startup()
                self.assertTrue(summary["read_only"])
                self.assertFalse(summary["exclusive_boot"])
                self.assertEqual(summary["interrupted_jobs"], [])
                self.assertIn("mjob_live_other", summary["unreconciled_active_jobs"])
                self.assertTrue(len(summary["warnings"]) > 0)
                # Job on disk was NOT overwritten to failed/interrupted!
                self.assertEqual(
                    json.loads((drive / "runtime" / "jobs" / "mjob_live_other.json").read_text(encoding="utf-8"))[
                        "status"
                    ],
                    "running",
                )

    def test_q2_runtime_terminal_persist_failure_retains_result_and_idempotency_with_warning(self):
        server = self._fresh_server("q2_term_fail")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            drive = root / "drive"
            work = root / "work"
            fail_writes = {"enabled": False}
            real_write = server.atomic_write_json

            def flaky_write(path, data):
                if fail_writes["enabled"]:
                    return False
                return real_write(path, data)

            started = threading.Event()
            release = threading.Event()

            def controlled_reexam(*args, **kwargs):
                started.set()
                release.wait(timeout=2.0)
                return json.dumps({"exam_passed": True, "verification_complete": True, "execution_status": "completed"})

            with (
                patch.object(server, "DRIVE_ROOT", drive),
                patch.object(server, "WORK_ROOT", work),
                patch.object(server, "atomic_write_json", side_effect=flaky_write),
                patch.object(server, "_run_reexam_only", side_effect=controlled_reexam),
            ):
                sub = json.loads(
                    server.api_submit_job("reexam_only", "wolf_01", json.dumps({"idempotency_key": "idem_keep_res"}))
                )
                jid = sub["job_id"]
                self.assertTrue(started.wait(timeout=2.0))
                # Inject double write failure right before completion!
                fail_writes["enabled"] = True
                release.set()

                deadline = time.time() + 3.0
                final = {}
                while time.time() < deadline:
                    final = json.loads(server.api_poll_job(jid))
                    if final.get("status") == "completed":
                        break
                    time.sleep(0.02)
                self.assertEqual(final["status"], "completed")
                self.assertIsNotNone(final["result"])
                self.assertEqual(final["idempotency_key"], "idem_keep_res")
                self.assertEqual(final["persistence"]["durability"], "failed")
                self.assertTrue(any("终态持久化" in w for w in (final.get("warnings") or [])))

                # Idempotency still returns the in-memory completed job without re-running!
                dup = json.loads(
                    server.api_submit_job("reexam_only", "wolf_01", json.dumps({"idempotency_key": "idem_keep_res"}))
                )
                self.assertEqual(dup["job_id"], jid)
                self.assertTrue(dup.get("deduplicated"))

    # ------------------------------------------------------------------
    # Q3: Verified shutdown guard — 0 false RELEASED across all failure modes
    # ------------------------------------------------------------------
    def test_q3_zero_false_released_across_timeout_multilease_queued_unverified_and_dryrun(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            proj = root / "proj"
            drive = root / "drive"
            cand_dir = proj / "scratch" / "work" / "A" / "candidates"
            cand_dir.mkdir(parents=True, exist_ok=True)
            for idx in range(4):
                (cand_dir / f"candidate_{idx}.glb").write_bytes(b"glb")

            with (
                patch.object(self.guard, "REPO_ROOT", root / "repo"),
                patch.dict(os.environ, {"MONSTER_SKIP_PS_SCAN": "1"}),
            ):
                # 1. dry-run MUST be strictly read-only (does NOT write ledger!)
                ledger_before = self.guard.load_ledger("A", project_root=proj, drive_root=drive)
                self.assertNotIn("colab_instance_state", ledger_before)
                dry = self.guard.execute_safe_shutdown(
                    "A",
                    "stage1_candidates_fetched",
                    session_id="sess_A",
                    project_root=proj,
                    drive_root=drive,
                    dry_run=True,
                )
                self.assertTrue(dry["allowed"])
                self.assertFalse(dry["executed"])
                self.assertEqual(dry["termination_state"], "dry_run")
                ledger_after_dry = self.guard.load_ledger("A", project_root=proj, drive_root=drive)
                self.assertNotIn("colab_instance_state", ledger_after_dry)

                # 2. Multi-lease blocks shutdown
                self.guard.acquire_session_lease("A", session_id="sess_A", drive_root=drive, workspace_dir=proj)
                self.guard.acquire_session_lease("B", session_id="sess_B", drive_root=drive, workspace_dir=proj)
                fake_ok_client = types.SimpleNamespace(
                    heartbeat=lambda: {
                        "status": "READY",
                        "active_job_count": 0,
                        "queued_job_count": 0,
                        "worker_boot_id": "boot_1",
                    },
                    shutdown=lambda **kw: {
                        "allowed": True,
                        "status": "TERMINATING",
                        "termination_state": "terminating",
                        "verified_terminated": False,
                    },
                )
                fake_mod = types.SimpleNamespace(
                    MonsterClient=types.SimpleNamespace(from_registry=lambda *a, **kw: fake_ok_client),
                    discover_registry_path=lambda *a, **kw: root / "missing_reg.json",
                )
                with patch.dict(sys.modules, {"monster_client": fake_mod}):
                    res_multi = self.guard.execute_safe_shutdown(
                        "A", "stage1_candidates_fetched", session_id="sess_A", project_root=proj, drive_root=drive
                    )
                    self.assertFalse(res_multi["allowed"])
                    self.assertFalse(res_multi["executed"])
                    self.assertFalse(res_multi["verified_terminated"])
                    self.assertNotEqual(
                        self.guard.load_ledger("A", project_root=proj, drive_root=drive)["colab_instance_state"][
                            "status"
                        ],
                        "RELEASED",
                    )

                self.guard.release_session_lease("sess_B", drive_root=drive)

                # 3. Queued job on worker blocks shutdown
                fake_queued_client = types.SimpleNamespace(
                    heartbeat=lambda: {
                        "status": "READY",
                        "active_job_count": 1,
                        "queued_job_count": 1,
                        "worker_boot_id": "boot_1",
                    },
                    shutdown=lambda **kw: {"allowed": True, "status": "TERMINATING"},
                )
                fake_mod_q = types.SimpleNamespace(
                    MonsterClient=types.SimpleNamespace(from_registry=lambda *a, **kw: fake_queued_client),
                    discover_registry_path=lambda *a, **kw: root / "missing_reg.json",
                )
                with patch.dict(sys.modules, {"monster_client": fake_mod_q}):
                    res_q = self.guard.execute_safe_shutdown(
                        "A", "stage1_candidates_fetched", session_id="sess_A", project_root=proj, drive_root=drive
                    )
                    self.assertFalse(res_q["allowed"])
                    self.assertFalse(res_q["executed"])

                # 4. Shutdown RPC disconnects/times out -> MUST retain lease and NOT mark RELEASED
                def failing_shutdown(**kw):
                    raise TimeoutError("connection dropped during shutdown")

                fake_drop_client = types.SimpleNamespace(
                    heartbeat=lambda: {
                        "status": "READY",
                        "active_job_count": 0,
                        "queued_job_count": 0,
                        "worker_boot_id": "boot_1",
                    },
                    shutdown=failing_shutdown,
                )
                fake_mod_drop = types.SimpleNamespace(
                    MonsterClient=types.SimpleNamespace(from_registry=lambda *a, **kw: fake_drop_client),
                    discover_registry_path=lambda *a, **kw: root / "missing_reg.json",
                )
                with patch.dict(sys.modules, {"monster_client": fake_mod_drop}):
                    res_drop = self.guard.execute_safe_shutdown(
                        "A", "stage1_candidates_fetched", session_id="sess_A", project_root=proj, drive_root=drive
                    )
                    self.assertFalse(res_drop["executed"])
                    self.assertEqual(res_drop["termination_state"], "unverified")
                    self.assertFalse(res_drop["verified_terminated"])
                    self.assertIn("sess_A", self.guard.load_active_sessions(drive, prune_expired=False))
                    self.assertNotEqual(
                        self.guard.load_ledger("A", project_root=proj, drive_root=drive)["colab_instance_state"][
                            "status"
                        ],
                        "RELEASED",
                    )

                # 5. Server returns TERMINATING without external verifier -> TERMINATING_UNVERIFIED (NOT RELEASED!)
                with patch.dict(sys.modules, {"monster_client": fake_mod}):
                    res_unver = self.guard.execute_safe_shutdown(
                        "A", "stage1_candidates_fetched", session_id="sess_A", project_root=proj, drive_root=drive
                    )
                    self.assertTrue(res_unver["executed"])
                    self.assertFalse(res_unver["verified_terminated"])
                    self.assertIn(res_unver["termination_state"], ("terminating", "unverified"))
                    self.assertTrue(res_unver["lease_retained"])
                    self.assertEqual(
                        self.guard.load_ledger("A", project_root=proj, drive_root=drive)["colab_instance_state"][
                            "status"
                        ],
                        "TERMINATING_UNVERIFIED",
                    )

                    # 6. ONLY with external verifier confirming termination does it record RELEASED & drop lease!
                    res_ver = self.guard.execute_safe_shutdown(
                        "A",
                        "stage1_candidates_fetched",
                        session_id="sess_A",
                        project_root=proj,
                        drive_root=drive,
                        external_verifier=lambda resp: {"verified_terminated": True},
                    )
                    self.assertTrue(res_ver["executed"])
                    self.assertTrue(res_ver["verified_terminated"])
                    self.assertEqual(res_ver["termination_state"], "verified")
                    self.assertFalse(res_ver["lease_retained"])
                    self.assertNotIn("sess_A", self.guard.load_active_sessions(drive, prune_expired=False))
                    self.assertEqual(
                        self.guard.load_ledger("A", project_root=proj, drive_root=drive)["colab_instance_state"][
                            "status"
                        ],
                        "RELEASED",
                    )

    def test_q3_server_atomic_shutdown_rejects_queued_jobs_and_stops_accepting_on_shutdown(self):
        server = self._fresh_server("q3_srv")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            drive = root / "drive"
            work = root / "work"
            with patch.object(server, "DRIVE_ROOT", drive), patch.object(server, "WORK_ROOT", work):
                # Plant a queued job -> server shutdown must refuse and keep accepting jobs!
                server.ASYNC_JOBS["mjob_q1"] = {
                    "job_id": "mjob_q1",
                    "job_type": "noop",
                    "monster_id": "A",
                    "status": "queued",
                    "created_at": "2026-12-31T00:00:00+08:00",
                }
                rejected = json.loads(server.api_shutdown("test_reject_queued"))
                self.assertFalse(rejected["allowed"])
                self.assertEqual(rejected["status"], "RETAINED")
                self.assertTrue(server.GUARD.accepting_jobs)

                # Clear queued job, shutdown with failing external unassign -> unverified & stops accepting jobs
                server.ASYNC_JOBS.clear()
                unver = server.GUARD.request_safe_shutdown(
                    reason="test_unassign_fail",
                    external_unassign_fn=lambda: (_ for _ in ()).throw(RuntimeError("colab api error")),
                )
                self.assertTrue(unver["allowed"])
                self.assertEqual(unver["termination_state"], "unverified")
                self.assertFalse(unver["verified_terminated"])
                self.assertFalse(server.GUARD.accepting_jobs)

                # New submissions after shutdown begins are atomically rejected!
                sub_rej = json.loads(server.api_submit_job("noop", "A", "{}"))
                self.assertEqual(sub_rej["error"], "worker_shutting_down")
                self.assertEqual(sub_rej["status"], "rejected")

    # ------------------------------------------------------------------
    # Q4: Cancel signal latency p95 < 100ms under 3s Drive stall + sync cancel + commit point
    # ------------------------------------------------------------------
    def test_q4_cancel_signal_p95_under_100ms_during_3s_drive_stall_and_no_late_overwrite(self):
        server = self._fresh_server("q4_stall")
        with tempfile.TemporaryDirectory() as tmp, tempfile.TemporaryDirectory() as sentinel_tmp:
            root = Path(tmp)
            drive = root / "drive"
            work = root / "work"
            sentinel_root = Path(sentinel_tmp)
            sentinel_drive = sentinel_root / "drive"
            sentinel_work = sentinel_root / "work"
            sentinel_drive.mkdir(parents=True, exist_ok=True)
            sentinel_work.mkdir(parents=True, exist_ok=True)

            real_write = server.atomic_write_json
            stall_gate = threading.Event()

            def slow_drive_write(target, data):
                if str(drive) in str(target):
                    # Simulate a 3s Drive stall (interrupted cleanly on test teardown via stall_gate).
                    stall_gate.wait(timeout=3.0)
                return real_write(target, data)

            latencies_ms: list[float] = []
            with patch.object(server, "DRIVE_ROOT", sentinel_drive), patch.object(server, "WORK_ROOT", sentinel_work):
                with (
                    patch.object(server, "DRIVE_ROOT", drive),
                    patch.object(server, "WORK_ROOT", work),
                    patch.object(server, "atomic_write_json", side_effect=slow_drive_write),
                ):
                    try:
                        for i in range(10):
                            jid = f"mjob_lat_{i}"
                            sig_time: dict[str, float] = {}
                            server.ASYNC_JOBS[jid] = {
                                "job_id": jid,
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
                            server.ASYNC_CANCEL_CTXS[jid] = types.SimpleNamespace(
                                request_cancel=lambda reason="", holder=sig_time: holder.__setitem__(
                                    "t", time.monotonic()
                                )
                            )
                            t_req = time.monotonic()
                            resp = json.loads(server.api_cancel_job(jid))
                            self.assertEqual(resp["status"], "cancelling")
                            self.assertEqual(resp["cancel_phase"], "signal_sent")
                            self.assertIn("t", sig_time)
                            latencies_ms.append((sig_time["t"] - t_req) * 1000.0)

                        # Also verify a running job WITHOUT cancel context reports honestly (NOT falsely cancelled).
                        server.ASYNC_JOBS["mjob_noctx"] = {
                            "job_id": "mjob_noctx",
                            "job_type": "reexam_only",
                            "monster_id": "wolf_01",
                            "attempt": 1,
                            "seq": 2,
                            "status": "running",
                            "stage": "reexam_inference",
                            "worker_boot_id": server.WORKER_BOOT_ID,
                            "created_at": "2026-12-31T00:00:00+08:00",
                            "updated_unix": time.time(),
                        }
                        noctx_resp = json.loads(server.api_cancel_job("mjob_noctx"))
                        self.assertFalse(noctx_resp.get("cancellable", True))
                        self.assertEqual(noctx_resp["cancel_ack"], "not_cancellable_no_context")
                        self.assertEqual(noctx_resp["status"], "running")

                        # Verify late cancelling write with lower seq NEVER overwrites completed record.
                        completed_rec = {
                            "job_id": "mjob_order",
                            "job_type": "reexam_only",
                            "monster_id": "wolf_01",
                            "attempt": 1,
                            "seq": 5,
                            "status": "completed",
                            "stage": "awaiting_reexam_review",
                            "worker_boot_id": server.WORKER_BOOT_ID,
                            "created_at": "2026-12-31T00:00:00+08:00",
                            "updated_unix": time.time(),
                        }
                        stall_gate.set()
                        server._persist_job_record(completed_rec)
                        stale_cancelling = {**completed_rec, "seq": 4, "status": "cancelling"}
                        res_stale = server._persist_job_record(stale_cancelling)
                        self.assertTrue(res_stale["skipped_stale"])
                        on_disk = json.loads(
                            (work / "runtime" / "jobs" / "mjob_order.json").read_text(encoding="utf-8")
                        )
                        self.assertEqual(on_disk["status"], "completed")
                    finally:
                        stall_gate.set()
                        flushed = server._flush_ordered_writer(timeout=5.0)
                        self.assertTrue(flushed)

                # Q4 P0 #12: Sentinel root MUST remain 100% untouched before and after async ordered writes.
                self.assertEqual(list(sentinel_drive.rglob("*")), [])
                self.assertEqual(list(sentinel_work.rglob("*")), [])

            latencies_ms.sort()
            p95_ms = latencies_ms[int(0.95 * (len(latencies_ms) - 1))]
            self.assertLess(
                p95_ms, 100.0, f"Expected cancel signal p95 < 100ms under 3s Drive stall, got {p95_ms:.2f}ms"
            )

    def test_q4_commit_point_exit_zero_before_late_cancel_succeeds(self):
        server = self._fresh_server("q4_commit")
        ctx = server.JobCancelContext("mjob_commit_race")

        # Subprocess exits cleanly with rc=0 immediately; inject cancel AFTER exit_mono before reader finishes.
        orig_join = threading.Thread.join

        def cancel_during_reader_join(thread_self, timeout=None):
            orig_join(thread_self, timeout=timeout)
            ctx.request_cancel("late cancel after process exit 0")

        with patch.object(threading.Thread, "join", cancel_during_reader_join):
            res = server._run_managed_subprocess([sys.executable, "-c", "pass"], cancel_ctx=ctx)
            self.assertEqual(res.returncode, 0)

    # ------------------------------------------------------------------
    # Q5: Worker / Notebook / CLI 100% consistency on out-of-order, cross-char, legacy
    # ------------------------------------------------------------------
    def test_q5_worker_notebook_cli_100pct_consistent_across_matrix(self):
        server = self._fresh_server("q5_matrix")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            drive = root / "drive"
            work = root / "work"
            now = time.time()

            # Out-of-order & cross-character fixtures
            j_a = {
                "schema_version": 2,
                "job_id": "mjob_a",
                "job_type": "train_monster_probe",
                "monster_id": "alpha",
                "attempt": 1,
                "seq": 2,
                "status": "running",
                "stage": "training",
                "worker_boot_id": server.WORKER_BOOT_ID,
                "created_at": "2026-12-31T00:00:00+08:00",
                "updated_unix": now - 5.0,
            }
            for p in (work / "runtime" / "jobs" / "mjob_a.json", drive / "runtime" / "jobs" / "mjob_a.json"):
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_text(json.dumps(j_a), encoding="utf-8")

            # Trainer stage done written to Drive/WORK must NOT flip job_status to completed!
            tr_a = work / "work" / "alpha" / "training_progress.json"
            tr_a.parent.mkdir(parents=True, exist_ok=True)
            tr_a.write_text(
                json.dumps(
                    {
                        "schema_version": 2,
                        "monster_id": "alpha",
                        "job_id": "mjob_a",
                        "stage": "stage3_dinov2_done",
                        "status": "stage_completed",
                        "training_completed": True,
                        "stage_pct": 100.0,
                        "overall_pct": 100.0,
                        "updated_unix": now,
                    }
                ),
                encoding="utf-8",
            )

            # Completed exam job for beta: review_status MUST be pending (never approved!)
            j_b = {
                "schema_version": 2,
                "job_id": "mjob_b",
                "job_type": "reexam_only",
                "monster_id": "beta",
                "attempt": 1,
                "seq": 4,
                "status": "completed",
                "stage": "awaiting_reexam_review",
                "overall_pct": 100.0,
                "worker_boot_id": server.WORKER_BOOT_ID,
                "created_at": "2026-12-31T00:00:00+08:00",
                "updated_unix": now,
            }
            for p in (work / "runtime" / "jobs" / "mjob_b.json", drive / "runtime" / "jobs" / "mjob_b.json"):
                p.write_text(json.dumps(j_b), encoding="utf-8")

            # Legacy CLI fallback transport (missing /get_progress)
            class LegacyTransport:
                def __init__(self, url, **kw):
                    pass

                def predict(self, *args, api_name):
                    if api_name == "/heartbeat":
                        return json.dumps(
                            {
                                "protocol_version": 1,
                                "status": "READY",
                                "worker_boot_id": server.WORKER_BOOT_ID,
                                "orientation_contract": self.client_mod.PROTOCOL["orientation_contract"],
                            }
                        )
                    raise ValueError("Cannot find a function with `api_name`: /get_progress.")

                client_mod = self.client_mod

            cli = self.client_mod.MonsterClient(
                {"url": "https://legacy.gradio.live", "username": "monster", "token": "tok"},
                root / "dl",
                client_factory=LegacyTransport,
                file_handler=lambda f: f,
            )

            queries = [
                ("alpha", "mjob_a", "running", "pending"),
                ("beta", "mjob_a", "scope_mismatch", "not_required"),
                (None, "mjob_a", "running", "pending"),
                ("beta", "mjob_b", "completed", "pending"),
                ("gamma_unseen", None, "idle", "not_required"),
            ]
            with (
                patch.object(server, "DRIVE_ROOT", drive),
                patch.object(server, "WORK_ROOT", work),
                patch.dict(os.environ, {"MONSTER_DRIVE_ROOT": str(drive), "MONSTER_WORK_ROOT": str(work)}),
            ):
                for q_mid, q_jid, exp_status, exp_review in queries:
                    s_res = server._read_best_progress_snapshot(q_mid or "", q_jid or "")
                    n_res = self.runtime.get_progress_data(monster_id=q_mid, job_id=q_jid)
                    c_res = cli.get_progress(q_mid, job_id=q_jid, drive_root=drive, work_root=work)
                    for label, view in (("worker", s_res), ("notebook", n_res), ("cli", c_res)):
                        self.assertEqual(view["status"], exp_status, f"{label} mismatch on {(q_mid, q_jid)}: {view}")
                        self.assertEqual(view["job_status"], exp_status)
                        self.assertEqual(view["review_status"], exp_review)
                    # Identity & terminal status 100% consistent across all 3 endpoints!
                    self.assertEqual(s_res["monster_id"], n_res["monster_id"])
                    self.assertEqual(s_res["monster_id"], c_res["monster_id"])
                    self.assertEqual(s_res["status"], n_res["status"])
                    self.assertEqual(s_res["status"], c_res["status"])

    # ------------------------------------------------------------------
    # Q6: Re-exam attempt manifest, fingerprinting, tiered reuse & 0 false verified
    # ------------------------------------------------------------------
    def test_q6_reexam_manifest_detects_missing_traj_stale_report_skeleton_change_and_reuses_compatible(self):
        server = self._fresh_server("q6_reexam")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            drive = root / "drive"
            work = root / "work"
            m_drive = drive / "monsters" / "wolf_q6"
            m_work = work / "work" / "wolf_q6"
            m_drive.mkdir(parents=True, exist_ok=True)
            m_work.mkdir(parents=True, exist_ok=True)
            (m_drive / "rigged_pruned.blend").write_bytes(b"blend_v1")
            (m_drive / "studio_rig_meta.json").write_text(json.dumps({"bones": {"ROOT": {}}}), encoding="utf-8")
            (m_drive / "joint_limits.json").write_text(json.dumps({"version": 1}), encoding="utf-8")
            (m_drive / "dinov2_head.pt").write_bytes(b"ckpt_v1")

            modes_run: list[str] = []

            def full_subproc(cmd, *, cancel_ctx=None, env=None, cwd=None):
                mode = cmd[cmd.index("--mode") + 1]
                modes_run.append(mode)
                if mode == "render_exam":
                    out_dir = Path(cmd[cmd.index("--out_dir") + 1])
                    frames_dir = out_dir / "exam_frames"
                    frames_dir.mkdir(parents=True, exist_ok=True)
                    (frames_dir / "exam_0000.jpg").write_bytes(b"JPG_FRAME_0")
                    (out_dir / "exam_gt.json").write_text(
                        json.dumps({"frames": [{"frame": 0, "image": "exam_0000.jpg", "bones": {}}], "rig": "v1"}),
                        encoding="utf-8",
                    )
                elif mode == "exam":
                    out_json = Path(cmd[cmd.index("--out_json") + 1])
                    exam_dir_arg = Path(cmd[cmd.index("--exam_dir") + 1])
                    out_json.parent.mkdir(parents=True, exist_ok=True)
                    out_json.write_text(json.dumps({"exam_passed": True, "mpjre_deg": 1.8}), encoding="utf-8")
                    (exam_dir_arg / "exam_pred_traj.json").write_text(
                        json.dumps({"frames": [1], "attempt_nonce": time.time_ns()}), encoding="utf-8"
                    )
                elif mode == "bake_ik":
                    out_glb = Path(cmd[cmd.index("--out_glb") + 1])
                    out_glb.parent.mkdir(parents=True, exist_ok=True)
                    out_glb.write_bytes(b"glb_attempt")
                elif mode == "verify_exam_glb":
                    out_rep = Path(cmd[cmd.index("--out_report") + 1])
                    out_rep.parent.mkdir(parents=True, exist_ok=True)
                    out_rep.write_text(
                        json.dumps(
                            {
                                "glb_roundtrip_verified": True,
                                "exam_passed": True,
                                "baked_glb": "stage4_reexam_fixed.glb",
                                "max_err_deg": 0.4,
                            }
                        ),
                        encoding="utf-8",
                    )
                return None

            with (
                patch.object(server, "DRIVE_ROOT", drive),
                patch.object(server, "WORK_ROOT", work),
                patch.object(server, "_run_managed_subprocess", side_effect=full_subproc),
                patch.dict(os.environ, {"MONSTER_DRIVE_ROOT": str(drive), "MONSTER_WORK_ROOT": str(work)}),
            ):
                # Attempt 1: full re-exam creates exam_input_manifest + attempt_manifest
                rep1 = json.loads(server.api_reexam_only("wolf_q6", rerender_exam=True))
                self.assertTrue(rep1["verification_complete"])
                self.assertEqual(rep1["execution_status"], "completed")
                self.assertTrue(rep1["quality_gate_passed"])
                self.assertEqual(rep1["review_status"], "pending")
                self.assertEqual(rep1["user_decision"], "pending")
                self.assertTrue(Path(rep1["attempt_manifest_path"]).is_file())
                self.assertEqual(modes_run, ["render_exam", "exam", "bake_ik", "verify_exam_glb"])

                # Attempt 2: ONLY solver changes -> compatible exam frames REUSED (0 render_exam, 0 retrain, 0 synth!),
                # outputs land in a NEW attempt directory!
                modes_run.clear()
                with patch.dict(os.environ, {"MONSTER_SOLVER_FINGERPRINT_SALT": "solver_v2"}):
                    rep2 = json.loads(server.api_reexam_only("wolf_q6", rerender_exam=False))
                self.assertTrue(rep2["reused_exam_frames"])
                self.assertTrue(rep2["verification_complete"])
                self.assertNotEqual(rep2["attempt_id"], rep1["attempt_id"])
                self.assertNotEqual(rep2["attempt_dir"], rep1["attempt_dir"])
                self.assertNotIn("render_exam", modes_run)
                self.assertEqual(modes_run, ["exam", "bake_ik", "verify_exam_glb"])

                # Attempt 3: Skeleton replaced -> exam_input_manifest mismatch forces re-render!
                modes_run.clear()
                (m_drive / "rigged_pruned.blend").write_bytes(b"blend_v2_replaced_skeleton")
                rep3 = json.loads(server.api_reexam_only("wolf_q6", rerender_exam=False))
                self.assertFalse(rep3["reused_exam_frames"])
                self.assertIn("render_exam", modes_run)

                # Attempt 4: Deleted trajectory + stale leftover roundtrip report -> MUST NOT report verified complete!
                def no_traj_subproc(cmd, *, cancel_ctx=None, env=None, cwd=None):
                    mode = cmd[cmd.index("--mode") + 1]
                    if mode == "exam":
                        out_json = Path(cmd[cmd.index("--out_json") + 1])
                        exam_dir_arg = Path(cmd[cmd.index("--exam_dir") + 1])
                        out_json.write_text(json.dumps({"exam_passed": True}), encoding="utf-8")
                        # Delete trajectory so bake/verify cannot run; old roundtrip report still sits in m_drive!
                        for traj in (
                            exam_dir_arg / "exam_pred_traj.json",
                            m_work / "studio_exam" / "exam_pred_traj.json",
                        ):
                            if traj.exists():
                                traj.unlink()
                    return None

                with patch.object(server, "_run_managed_subprocess", side_effect=no_traj_subproc):
                    rep4 = json.loads(server.api_reexam_only("wolf_q6", rerender_exam=False))
                self.assertFalse(rep4["verification_complete"])
                self.assertEqual(rep4["execution_status"], "partial")
                self.assertFalse(rep4["quality_gate_passed"])
                self.assertEqual(rep4["review_status"], "pending")
                self.assertIn("exam_pred_traj", rep4["missing_or_unverified"])
                self.assertIn("roundtrip_report", rep4["missing_or_unverified"])
                # Worker progress MUST reflect failed/incomplete rather than verified completion!
                prog4 = self.runtime.get_progress_data(monster_id="wolf_q6")
                self.assertEqual(prog4["status"], "failed")
                self.assertEqual(prog4["failure_code"], "reexam_verification_incomplete")

    # ------------------------------------------------------------------
    # Q10: Path deduplication (7->6), Drive throttling >=80%, single-instance stale telemetry
    # ------------------------------------------------------------------
    def test_q10_dedupe_throttled_drive_writes_and_single_instance_telemetry(self):
        # 1. Canonical path dedupe removes duplicate (7 -> 6 in legacy multi-target list)
        dino = _load_module("hardening_dino_q10", "worker/dinov2_pose_trainer.py")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            drive = root / "drive"
            work = root / "work"
            synth = work / "work" / "wolf" / "synth_3000"
            ckpt = drive / "monsters" / "wolf" / "dinov2_head.pt"
            prog_file = work / "work" / "wolf" / "training_progress.json"
            with patch.dict(os.environ, {"MONSTER_DRIVE_ROOT": str(drive), "MONSTER_WORK_ROOT": str(work)}):
                legacy_deduped = dino._build_trainer_progress_targets(
                    str(prog_file), str(ckpt), str(synth), include_drive_or_global=True
                )
                self.assertEqual(len(legacy_deduped), 6)
                local_only = dino._build_trainer_progress_targets(
                    str(prog_file), str(ckpt), str(synth), include_drive_or_global=False
                )
                self.assertEqual(len(local_only), 1)
                self.assertEqual(local_only[0].resolve(), prog_file.resolve())

            # 2. Drive progress throttling reduces routine unchanged writes by >= 80% while preserving stage/terminal immediately
            server = self._fresh_server("q10_throttle")
            drive_writes = {"n": 0}
            local_writes = {"n": 0}
            real_write = server.atomic_write_json

            def count_write(target, data):
                if str(drive) in str(target):
                    drive_writes["n"] += 1
                else:
                    local_writes["n"] += 1
                return real_write(target, data)

            with (
                patch.object(server, "DRIVE_ROOT", drive),
                patch.object(server, "WORK_ROOT", work),
                patch.object(server, "atomic_write_json", side_effect=count_write),
                patch.dict(os.environ, {"MONSTER_DRIVE_PROGRESS_THROTTLE_SEC": "3.0"}),
            ):
                server._reset_progress_throttle_cache()
                # 20 unchanged/rapid running updates within same stage -> only the 1st hits Drive (95% reduction >= 80%!)
                for step in range(20):
                    server.write_task_progress(
                        monster_id="wolf",
                        job_id="mjob_th",
                        job_type="train_monster_probe",
                        stage="training",
                        status="running",
                        detail="training...",
                        overall_pct=10.0,
                    )
                # 1st call writes 2 Drive targets (global + per-monster); next 19 calls write 0 Drive targets!
                self.assertEqual(drive_writes["n"], 2)
                self.assertEqual(local_writes["n"], 40)

                # Stage transition flushes immediately!
                server.write_task_progress(
                    monster_id="wolf",
                    job_id="mjob_th",
                    job_type="train_monster_probe",
                    stage="exam_rendering",
                    status="running",
                    detail="exam...",
                    overall_pct=20.0,
                )
                self.assertEqual(drive_writes["n"], 4)

                # Terminal state flushes immediately!
                server.write_task_progress(
                    monster_id="wolf",
                    job_id="mjob_th",
                    job_type="train_monster_probe",
                    stage="awaiting_exam_review",
                    status="completed",
                    detail="done",
                    overall_pct=100.0,
                )
                self.assertEqual(drive_writes["n"], 6)
                saved_term = json.loads(
                    (drive / "monsters" / "wolf" / "task_progress.json").read_text(encoding="utf-8")
                )
                self.assertEqual(saved_term["status"], "completed")

        # 3. Single-instance timestamped GPU sampler caches & marks expired samples unknown
        sampler = self.tp.GpuTelemetrySampler(min_interval_sec=2.0, stale_threshold_sec=10.0)
        sampler.seed(
            {
                "gpu": "L4",
                "name": "L4",
                "vram_used_mib": 1000.0,
                "vram_total_mib": 24000.0,
                "gpu_util_pct": 50.0,
                "display": "L4",
            },
            sampled_unix=1000.0,
        )
        fresh = sampler.snapshot(allow_subprocess=False, now_unix=1001.0)
        self.assertFalse(fresh["stale"])
        self.assertEqual(fresh["gpu"], "L4")
        expired = sampler.snapshot(allow_subprocess=False, now_unix=1025.0)
        self.assertTrue(expired["stale"])
        self.assertEqual(expired["telemetry_status"], "unknown")
        self.assertEqual(expired["gpu"], "unknown")

    # ------------------------------------------------------------------
    # D1: Unified resolver, no personal path fallback, read-only doctor, root SKILL.md vNext
    # ------------------------------------------------------------------
    def test_d1_unified_resolver_no_personal_fallback_readonly_doctor_and_skill_routing(self):
        run_py_src = (ROOT / "scripts" / "run-python.mjs").read_text(encoding="utf-8")
        self.assertNotIn("/Users/bugyaluwang/", run_py_src)
        self.assertNotIn("正在自动准备 packages/monster/.venv", run_py_src)

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            pkg = root / "pkg_monster"
            pkg.mkdir()
            (pkg / "package.json").write_text(json.dumps({"name": "@open-game-studio/monster"}), encoding="utf-8")

            reg = root / "registered_runtime"
            reg.mkdir()
            (reg / "package.json").write_text(json.dumps({"name": "@open-game-studio/monster"}), encoding="utf-8")
            rel_py = ".venv/Scripts/python.exe" if os.name == "nt" else ".venv/bin/python"
            reg_py = reg / rel_py
            reg_py.parent.mkdir(parents=True, exist_ok=True)
            reg_py.write_text("#!/bin/sh\n", encoding="utf-8")
            reg_py.chmod(0o755)

            # 1. Verified registered runtime picked when current package has no .venv
            env_reg = {"MONSTER_REGISTERED_RUNTIME_ROOT": str(reg)}
            py_sel = self.env_mod.resolve_python_environment(package_root=pkg, env=env_reg, home=root)
            self.assertEqual(py_sel["source"], "registered_runtime_venv")
            self.assertEqual(Path(py_sel["executable"]).resolve(), reg_py.resolve())

            # Node run-python.mjs agrees 100%!
            js_probe = subprocess.check_output(
                [
                    "node",
                    "--input-type=module",
                    "-e",
                    (
                        f"import {{ resolvePythonSelection }} from {(ROOT / 'scripts/run-python.mjs').as_uri()!r}; "
                        f"console.log(JSON.stringify(resolvePythonSelection({json.dumps(env_reg)}, {str(pkg)!r})));"
                    ),
                ],
                text=True,
            )
            js_sel = json.loads(js_probe)
            self.assertEqual(js_sel["source"], py_sel["source"])
            self.assertEqual(Path(js_sel["executable"]).resolve(), Path(py_sel["executable"]).resolve())

            # 2. Current package .venv takes precedence over registered runtime
            pkg_py = pkg / rel_py
            pkg_py.parent.mkdir(parents=True, exist_ok=True)
            pkg_py.write_text("#!/bin/sh\n", encoding="utf-8")
            pkg_py.chmod(0o755)
            py_sel2 = self.env_mod.resolve_python_environment(package_root=pkg, env=env_reg, home=root)
            self.assertEqual(py_sel2["source"], "package_venv")
            self.assertEqual(Path(py_sel2["executable"]).resolve(), pkg_py.resolve())

            # 3. Explicit MONSTER_PYTHON wins over everything
            env_exp = {**env_reg, "MONSTER_PYTHON": sys.executable}
            py_sel3 = self.env_mod.resolve_python_environment(package_root=pkg, env=env_exp, home=root)
            self.assertEqual(py_sel3["source"], "explicit_env")

            # 4. Read-only doctor creates ZERO venvs and runs ZERO pip installs!
            empty_pkg = root / "empty_pkg"
            empty_pkg.mkdir()
            (empty_pkg / "package.json").write_text(json.dumps({"name": "@open-game-studio/monster"}), encoding="utf-8")
            doc = self.env_mod.run_doctor(package_root=empty_pkg, env={"MONSTER_PYTHON": sys.executable}, home=root)
            self.assertTrue(doc["read_only"])
            self.assertEqual(doc["default_route"], "local_vnext")
            self.assertFalse(doc["side_effects"]["venv_created"])
            self.assertFalse(doc["side_effects"]["pip_installed"])
            self.assertFalse((empty_pkg / ".venv").exists())
            self.assertIn("cpu_deps", doc)
            self.assertIn("blender", doc)
            self.assertIn("cloud_client_deps", doc)

        # 5. Root SKILL.md routes default Monster tasks to local zero-training vNext
        root_skill = (REPO_ROOT / "skills" / "game-studio" / "SKILL.md").read_text(encoding="utf-8")
        self.assertIn("Monster vNext", root_skill)
        self.assertIn("local zero-training", root_skill)
        self.assertIn("references/legacy-v3-colab.md", root_skill)

    def test_q3_cli_direct_shutdown_blocks_when_worker_busy_or_other_lease(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            drive = root / "drive"
            (drive / "runtime").mkdir(parents=True, exist_ok=True)

            class BusyTransport:
                def __init__(self, url, **kw):
                    self.calls = []

                def predict(self, *args, api_name):
                    self.calls.append((api_name, args))
                    if api_name == "/heartbeat":
                        return json.dumps(
                            {
                                "protocol_version": 1,
                                "status": "BUSY",
                                "current_job": "Stage3_Train:wolf",
                                "active_job_count": 1,
                                "queued_job_count": 0,
                                "worker_boot_id": "boot_busy",
                                "orientation_contract": self.client_mod.PROTOCOL["orientation_contract"],
                            }
                        )
                    return json.dumps({"status": "TERMINATING"})

                client_mod = self.client_mod

            cli = self.client_mod.MonsterClient(
                {"url": "https://busy.gradio.live", "username": "monster", "token": "tok"},
                root / "dl",
                client_factory=BusyTransport,
                file_handler=lambda f: f,
            )
            res = cli.shutdown(drive_root=drive)
            self.assertFalse(res["allowed"])
            self.assertFalse(res["executed"])
            self.assertFalse(res["verified_terminated"])
            self.assertEqual(res["termination_state"], "retained")
            # /shutdown RPC was NEVER even called!
            self.assertFalse(any(ep == "/shutdown" for ep, _ in cli._client.calls))

    def test_q4_sync_reexam_wired_to_cancel_context(self):
        server = self._fresh_server("q4_sync_reexam")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            drive = root / "drive"
            work = root / "work"
            m_drive = drive / "monsters" / "wolf_sync"
            m_drive.mkdir(parents=True, exist_ok=True)
            (m_drive / "rigged_pruned.blend").write_bytes(b"blend")
            (m_drive / "studio_rig_meta.json").write_text("{}", encoding="utf-8")
            (m_drive / "dinov2_head.pt").write_bytes(b"ckpt")

            entered = threading.Event()
            seen_ctx: dict[str, object] = {}

            def blocking_subproc(cmd, *, cancel_ctx=None, env=None, cwd=None):
                seen_ctx["ctx"] = cancel_ctx
                entered.set()
                deadline = time.time() + 3.0
                while time.time() < deadline:
                    if cancel_ctx is not None:
                        cancel_ctx.check_cancelled()
                    time.sleep(0.02)
                return None

            err_holder: list[BaseException] = []

            def run_sync():
                try:
                    server.api_reexam_only("wolf_sync", rerender_exam=True)
                except BaseException as exc:
                    err_holder.append(exc)

            with (
                patch.object(server, "DRIVE_ROOT", drive),
                patch.object(server, "WORK_ROOT", work),
                patch.object(server, "_run_managed_subprocess", side_effect=blocking_subproc),
            ):
                t = threading.Thread(target=run_sync)
                t.start()
                self.assertTrue(entered.wait(timeout=2.0))
                self.assertIsNotNone(seen_ctx.get("ctx"))
                sync_jid = seen_ctx["ctx"].job_id  # type: ignore[attr-defined]
                c_resp = json.loads(server.api_cancel_job(sync_jid))
                self.assertEqual(c_resp["status"], "cancelling")
                self.assertEqual(c_resp["cancel_phase"], "signal_sent")
                t.join(timeout=3.0)
                self.assertEqual(len(err_holder), 1)
                self.assertIsInstance(err_holder[0], server.JobCancelledError)
                polled = json.loads(server.api_poll_job(sync_jid))
                self.assertEqual(polled["status"], "cancelled")
                self.assertTrue(polled["cancel_confirmed"])
                server._flush_ordered_writer(timeout=2.0)


if __name__ == "__main__":
    unittest.main()
