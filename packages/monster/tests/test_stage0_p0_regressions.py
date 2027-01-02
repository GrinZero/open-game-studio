"""Stage 0 regression suite locking Appendix B (Q2/Q4/Q5) and Appendix C (Q3) failure modes."""

from __future__ import annotations

import importlib.util
import json
import os
import sys
import tempfile
import time
import types
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]


def _load_module(name: str, rel_path: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / rel_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


class Stage0AppendixBCRegressionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        for rel in ("worker", "integration", "skills/monster-workflow/scripts"):
            p = str(ROOT / rel)
            if p not in sys.path:
                sys.path.insert(0, p)
        cls.runtime = _load_module("stage0_colab_runtime", "scripts/colab_runtime.py")
        cls.guard = _load_module("stage0_sop_colab_guard", "skills/monster-workflow/scripts/sop_colab_guard.py")

    def _load_fresh_server(self, tag: str):
        return _load_module(f"stage0_server_{tag}_{time.time_ns()}", "worker/colab_g4_worker_server.py")

    def test_appendix_b1_startup_reconcile_preserves_drive_completed_over_local_running(self):
        """Appendix B / Q2: local WORK running@10 must NEVER overwrite Drive completed@20 on restart."""
        server = self._load_fresh_server("b1")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            drive = root / "drive"
            work = root / "work"
            base_job = {
                "schema_version": 2,
                "job_id": "J_b1",
                "job_type": "train_monster_probe",
                "monster_id": "A",
                "status": "running",
                "stage": "training",
                "worker_boot_id": "boot_old_A",
                "created_at": "2026-12-31T00:00:00+08:00",
                "updated_at": "2026-12-31 00:00:10",
                "updated_unix": 10.0,
                "idempotency_key": "k_b1",
                "interrupted": False,
            }
            local_job = work / "runtime" / "jobs" / "J_b1.json"
            drive_job = drive / "runtime" / "jobs" / "J_b1.json"
            local_job.parent.mkdir(parents=True, exist_ok=True)
            drive_job.parent.mkdir(parents=True, exist_ok=True)
            local_job.write_text(json.dumps(base_job), encoding="utf-8")
            drive_job.write_text(
                json.dumps({**base_job, "status": "completed", "stage": "awaiting_exam_review", "updated_unix": 20.0}),
                encoding="utf-8",
            )

            with patch.object(server, "DRIVE_ROOT", drive), patch.object(server, "WORK_ROOT", work):
                summary = server.reconcile_persisted_state_on_startup()
                self.assertNotIn("J_b1", summary["interrupted_jobs"])
                polled = json.loads(server.api_poll_job("J_b1"))
                self.assertEqual(polled["status"], "completed")
                self.assertFalse(polled["interrupted"])
                self.assertEqual(json.loads(drive_job.read_text(encoding="utf-8"))["status"], "completed")
                self.assertEqual(json.loads(local_job.read_text(encoding="utf-8"))["status"], "completed")

    def test_appendix_b2_scope_mismatch_never_silently_switches_monster(self):
        """Appendix B / Q5: passing monster_id='Other' with job_id belonging to 'A' must report scope_mismatch."""
        server = self._load_fresh_server("b2")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            drive = root / "drive"
            work = root / "work"
            rec = {
                "schema_version": 2,
                "job_id": "J_b2",
                "job_type": "train_monster_probe",
                "monster_id": "A",
                "status": "running",
                "stage": "training",
                "worker_boot_id": server.WORKER_BOOT_ID,
                "created_at": "2026-12-31T00:00:00+08:00",
                "updated_at": "2026-12-31 00:00:10",
                "updated_unix": time.time(),
            }
            for p in (work / "runtime" / "jobs" / "J_b2.json", drive / "runtime" / "jobs" / "J_b2.json"):
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_text(json.dumps(rec), encoding="utf-8")

            with (
                patch.object(server, "DRIVE_ROOT", drive),
                patch.object(server, "WORK_ROOT", work),
                patch.dict(os.environ, {"MONSTER_DRIVE_ROOT": str(drive), "MONSTER_WORK_ROOT": str(work)}),
            ):
                srv_snap = server._read_best_progress_snapshot("Other", "J_b2")
                nb_snap = self.runtime.get_progress_data(monster_id="Other", job_id="J_b2")
                for snap in (srv_snap, nb_snap):
                    self.assertEqual(snap["status"], "scope_mismatch")
                    self.assertEqual(snap["monster_id"], "Other")
                    self.assertEqual(snap.get("failure_code"), "scope_mismatch")
                    self.assertTrue(len(snap.get("warnings") or []) > 0)

    def test_appendix_b3_training_stage_done_never_marks_running_job_completed(self):
        """Appendix B / Q5: stage3_dinov2_done must NEVER make a still-running job report status=completed."""
        server = self._load_fresh_server("b3")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            drive = root / "drive"
            work = root / "work"
            now = time.time()
            rec = {
                "schema_version": 2,
                "job_id": "J_b3",
                "job_type": "train_monster_probe",
                "monster_id": "A",
                "status": "running",
                "stage": "training",
                "worker_boot_id": server.WORKER_BOOT_ID,
                "created_at": "2026-12-31T00:00:00+08:00",
                "updated_at": "2026-12-31 00:00:10",
                "updated_unix": now,
            }
            for p in (work / "runtime" / "jobs" / "J_b3.json", drive / "runtime" / "jobs" / "J_b3.json"):
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_text(json.dumps(rec), encoding="utf-8")

            # Simulate trainer writing stage3_dinov2_done / status=completed before exam starts.
            stale_tp = work / "work" / "A" / "task_progress.json"
            stale_tp.parent.mkdir(parents=True, exist_ok=True)
            stale_tp.write_text(
                json.dumps(
                    {
                        **rec,
                        "stage": "stage3_dinov2_done",
                        "status": "completed",
                        "overall_pct": 100.0,
                        "updated_unix": now + 10.0,
                    }
                ),
                encoding="utf-8",
            )

            with (
                patch.object(server, "DRIVE_ROOT", drive),
                patch.object(server, "WORK_ROOT", work),
                patch.dict(os.environ, {"MONSTER_DRIVE_ROOT": str(drive), "MONSTER_WORK_ROOT": str(work)}),
            ):
                srv_snap = server._read_best_progress_snapshot("A", "J_b3")
                nb_snap = self.runtime.get_progress_data(monster_id="A", job_id="J_b3")
                for snap in (srv_snap, nb_snap):
                    self.assertEqual(snap["status"], "running")
                    self.assertEqual(snap.get("job_status"), "running")
                    self.assertNotEqual(snap.get("review_status"), "approved")

    def test_appendix_b4_cancel_dispatches_signal_before_persistence_and_telemetry(self):
        """Appendix B / Q4: cancel_ctx.request_cancel MUST fire before Drive I/O or write_task_progress."""
        server = self._load_fresh_server("b4")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            drive = root / "drive"
            work = root / "work"
            events: list[str] = []
            rec = {
                "schema_version": 2,
                "job_id": "J_b4",
                "job_type": "train_monster_probe",
                "monster_id": "A",
                "status": "running",
                "stage": "training",
                "worker_boot_id": server.WORKER_BOOT_ID,
                "created_at": "2026-12-31T00:00:00+08:00",
                "updated_at": "2026-12-31 00:00:10",
                "updated_unix": time.time(),
            }
            server.ASYNC_JOBS["J_b4"] = dict(rec)
            server.ASYNC_CANCEL_CTXS["J_b4"] = types.SimpleNamespace(
                request_cancel=lambda reason="": events.append("signal")
            )

            real_atomic = server.atomic_write_json

            def traced_atomic(target, data):
                events.append(f"write:{Path(target).name}")
                return real_atomic(target, data)

            def traced_progress(**kw):
                events.append(f"progress:{kw.get('status')}")
                return {}

            with (
                patch.object(server, "DRIVE_ROOT", drive),
                patch.object(server, "WORK_ROOT", work),
                patch.object(server, "atomic_write_json", side_effect=traced_atomic),
                patch.object(server, "write_task_progress", side_effect=traced_progress),
            ):
                resp = json.loads(server.api_cancel_job("J_b4"))
                self.assertEqual(resp["status"], "cancelling")
                self.assertIn("signal", events)
                self.assertEqual(events[0], "signal", f"Expected signal first, got event order: {events}")

    def test_appendix_b5_persist_double_failure_is_visible_and_blocks_submit(self):
        """Appendix B / Q2: 4x atomic_write_json failures must NOT silently return None or start a job."""
        server = self._load_fresh_server("b5")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            drive = root / "drive"
            work = root / "work"
            rec = {
                "schema_version": 2,
                "job_id": "J_b5",
                "job_type": "noop",
                "monster_id": "A",
                "status": "queued",
                "stage": "queued",
                "worker_boot_id": server.WORKER_BOOT_ID,
                "created_at": "2026-12-31T00:00:00+08:00",
                "updated_at": "2026-12-31 00:00:10",
                "updated_unix": time.time(),
            }
            with (
                patch.object(server, "DRIVE_ROOT", drive),
                patch.object(server, "WORK_ROOT", work),
                patch.object(server, "atomic_write_json", return_value=False),
            ):
                res = server._persist_job_record(rec)
                self.assertIsInstance(res, dict)
                self.assertFalse(res["ok"])
                self.assertFalse(res["local_ok"])
                self.assertFalse(res["drive_ok"])
                self.assertEqual(res["durability"], "failed")

                sub = json.loads(server.api_submit_job("noop", "A", "{}"))
                self.assertEqual(sub.get("error"), "persistence_failed")
                self.assertEqual(sub.get("status"), "rejected")

    def test_appendix_c_offline_shutdown_never_releases_lease_or_marks_released(self):
        """Appendix C / Q3: connection failure (worker_status=None) must retain lease and NEVER record RELEASED."""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            proj = root / "proj"
            drive = root / "drive"
            cand_dir = proj / "scratch" / "work" / "A" / "candidates"
            cand_dir.mkdir(parents=True, exist_ok=True)
            for idx in range(4):
                (cand_dir / f"candidate_{idx}.glb").write_bytes(b"glb")

            def _offline(*args, **kwargs):
                raise RuntimeError("offline")

            fake_client_mod = types.SimpleNamespace(
                MonsterClient=types.SimpleNamespace(from_registry=_offline),
                discover_registry_path=_offline,
            )

            with (
                patch.object(self.guard, "REPO_ROOT", root / "repo"),
                patch.dict(os.environ, {"MONSTER_SKIP_PS_SCAN": "1"}),
                patch.dict(sys.modules, {"monster_client": fake_client_mod}),
            ):
                self.guard.acquire_session_lease("A", session_id="sess_A", drive_root=drive, workspace_dir=proj)
                res = self.guard.execute_safe_shutdown(
                    "A",
                    "stage1_candidates_fetched",
                    session_id="sess_A",
                    project_root=proj,
                    drive_root=drive,
                    dry_run=False,
                )
                self.assertFalse(res["executed"])
                self.assertFalse(res["allowed"])
                self.assertFalse(res["verified_terminated"])

                # Lease must still be retained!
                sessions = self.guard.load_active_sessions(drive)
                self.assertIn("sess_A", sessions)

                # Ledger must NOT falsely claim RELEASED!
                ledger = self.guard.load_ledger("A", project_root=proj, drive_root=drive)
                state = ledger.get("colab_instance_state") or {}
                self.assertNotEqual(state.get("status"), "RELEASED")


if __name__ == "__main__":
    unittest.main()
