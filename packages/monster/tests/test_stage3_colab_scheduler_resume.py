"""Stage 3 (A5 + A6) regression & quantitative acceptance tests for Colab scheduler, index, and read-only resume."""

from __future__ import annotations

import importlib.util
import io
import json
import sys
import tempfile
import threading
import time
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
WORKER_DIR = ROOT / "worker"
SCRIPTS_DIR = ROOT / "scripts"
INTEGRATION_DIR = ROOT / "integration"

for _d in (str(WORKER_DIR), str(SCRIPTS_DIR), str(INTEGRATION_DIR)):
    if _d not in sys.path:
        sys.path.insert(0, _d)


def _load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Unable to load {path}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def _fresh_server(tag: str):
    return _load_module(f"stage3_worker_{tag}_{time.time_ns()}", WORKER_DIR / "colab_g4_worker_server.py")


class Stage3A5SchedulerAndIndexTests(unittest.TestCase):
    def test_a5_01_20_concurrent_gpu_submits_concurrency_1_bounded_queue_and_instant_cancel(self):
        server = _fresh_server("a5_01")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            drive = root / "drive"
            work = root / "work"

            gate_first_started = threading.Event()
            gate_release_first = threading.Event()
            active_lock = threading.Lock()
            current_gpu = 0
            max_gpu_seen = 0
            ran_jobs: list[str] = []

            def fake_reexam(
                monster_id, rerender_exam=False, auto_shutdown_after=False, *, job_id=None, cancel_ctx=None
            ):
                nonlocal current_gpu, max_gpu_seen
                with active_lock:
                    current_gpu += 1
                    max_gpu_seen = max(max_gpu_seen, current_gpu)
                    ran_jobs.append(str(job_id))
                try:
                    server.write_task_progress(
                        monster_id=monster_id,
                        job_id=job_id,
                        job_type="reexam_only",
                        stage="reexam_inference",
                        stage_display="快速复考推理",
                        status="running",
                        detail=f"running {job_id}",
                        overall_pct=45.0,
                        worker_busy=True,
                        work_root=work,
                        drive_root=drive,
                    )
                    if len(ran_jobs) == 1:
                        gate_first_started.set()
                        while not gate_release_first.is_set():
                            if cancel_ctx is not None:
                                cancel_ctx.check_cancelled()
                            time.sleep(0.01)
                    else:
                        time.sleep(0.01)
                    return json.dumps(
                        {"verification_complete": True, "execution_status": "completed", "job_id": job_id}
                    )
                finally:
                    with active_lock:
                        current_gpu -= 1

            with (
                patch.object(server, "DRIVE_ROOT", drive),
                patch.object(server, "WORK_ROOT", work),
                patch.object(server, "MAX_JOB_QUEUE_SIZE", 8),
                patch.object(server, "_run_reexam_only", side_effect=fake_reexam),
            ):
                # 1. Start the first GPU job so the GPU execution slot is actively held.
                first_sub = json.loads(server.api_submit_job("reexam_only", "wolf_00", json.dumps({"idx": 0})))
                first_jid = first_sub["job_id"]
                self.assertTrue(gate_first_started.wait(timeout=3.0), "First GPU job must enter running state")

                # 2. Fire 20 concurrent GPU submission requests simultaneously!
                responses: list[dict] = [None] * 20  # type: ignore[list-item]
                barrier = threading.Barrier(20)

                def _submit_one(i: int):
                    barrier.wait(timeout=3.0)
                    raw = server.api_submit_job("reexam_only", f"wolf_{i + 1:02d}", json.dumps({"idx": i + 1}))
                    responses[i] = json.loads(raw)

                threads = [threading.Thread(target=_submit_one, args=(i,), daemon=True) for i in range(20)]
                for t in threads:
                    t.start()
                for t in threads:
                    t.join(timeout=5.0)

                admitted = [r for r in responses if r.get("status") == "queued"]
                rejected = [r for r in responses if r.get("status") == "rejected"]
                self.assertEqual(len(admitted), 8, f"Expected exact bounded queue capacity 8, got {len(admitted)}")
                self.assertEqual(len(rejected), 12, f"Expected 12 rejected requests, got {len(rejected)}")
                for rej in rejected:
                    self.assertEqual(rej.get("error"), "queue_full")
                    self.assertEqual(rej.get("http_status"), 429)
                    self.assertEqual(rej.get("max_queue_size"), 8)
                    self.assertIn("queue_state", rej)

                # Single GPU scheduler thread — NEVER 20 daemon threads!
                self.assertLessEqual(server.SCHEDULER.spawned_thread_count, 1)

                # Verify strictly 1 running GPU job while 8 wait in queued state with queue_position.
                hb = json.loads(server.api_heartbeat())
                self.assertEqual(hb["running_job_count"], 1)
                self.assertEqual(hb["queued_job_count"], 8)
                self.assertEqual(hb["active_job_count"], 9)
                self.assertEqual(hb["active_job"]["job_id"], first_jid)

                # Poll & get_progress do NOT block on GPU lock!
                t_poll0 = time.monotonic()
                polled_queued = json.loads(server.api_poll_job(admitted[3]["job_id"]))
                prog_live = json.loads(server.api_get_progress("wolf_00", first_jid))
                self.assertLess((time.monotonic() - t_poll0) * 1000.0, 200.0)
                self.assertEqual(polled_queued["status"], "queued")
                self.assertIsNotNone(polled_queued.get("queue_position"))
                self.assertEqual(prog_live["job_id"], first_jid)

                # Instant cancel of queued waiting item without waiting for GPU lock or clobbering running progress!
                cancel_target = admitted[2]["job_id"]
                t_can0 = time.monotonic()
                cancelled_resp = json.loads(server.api_cancel_job(cancel_target))
                can_ms = (time.monotonic() - t_can0) * 1000.0
                self.assertLess(can_ms, 200.0)
                self.assertEqual(cancelled_resp["status"], "cancelled")
                self.assertTrue(cancelled_resp["cancel_confirmed"])
                self.assertEqual(cancelled_resp["cancel_phase"], "queued_revoked")

                # Global current_task_progress.json STILL reflects the running first GPU job!
                global_prog = json.loads((work / "runtime" / "current_task_progress.json").read_text(encoding="utf-8"))
                self.assertEqual(global_prog["job_id"], first_jid)
                self.assertEqual(global_prog["status"], "running")

                # Release GPU slot and let all remaining 7 queued jobs drain serially.
                gate_release_first.set()
                expected_done = [first_jid] + [r["job_id"] for r in admitted if r["job_id"] != cancel_target]
                deadline = time.time() + 10.0
                while time.time() < deadline:
                    statuses = [json.loads(server.api_poll_job(jid))["status"] for jid in expected_done]
                    if all(st == "completed" for st in statuses):
                        break
                    time.sleep(0.02)

                for jid in expected_done:
                    self.assertEqual(json.loads(server.api_poll_job(jid))["status"], "completed")
                self.assertEqual(json.loads(server.api_poll_job(cancel_target))["status"], "cancelled")
                self.assertNotIn(cancel_target, ran_jobs)
                self.assertEqual(max_gpu_seen, 1, f"GPU concurrency exceeded 1: max_gpu_seen={max_gpu_seen}")

    def test_a5_02_sync_and_async_share_unified_bounded_queue_and_gpu_slot(self):
        server = _fresh_server("a5_02")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            drive = root / "drive"
            work = root / "work"
            async_started = threading.Event()
            async_release = threading.Event()

            def fake_reexam_async(
                monster_id, rerender_exam=False, auto_shutdown_after=False, *, job_id=None, cancel_ctx=None
            ):
                async_started.set()
                while not async_release.is_set():
                    time.sleep(0.01)
                return json.dumps({"verification_complete": True, "execution_status": "completed"})

            with (
                patch.object(server, "DRIVE_ROOT", drive),
                patch.object(server, "WORK_ROOT", work),
                patch.object(server, "MAX_JOB_QUEUE_SIZE", 2),
            ):
                # Hold GPU via async job #1 (using real _run_reexam_only patched only at pipeline_runner? simpler: hold GUARD.lock via async job #1).
                with patch.object(server, "_run_reexam_only", side_effect=fake_reexam_async):
                    sub1 = json.loads(server.api_submit_job("reexam_only", "wolf_a", "{}"))
                    self.assertTrue(async_started.wait(timeout=3.0))

                    # Fill 1 of 2 waiting slots with async job #2.
                    sub2 = json.loads(server.api_submit_job("reexam_only", "wolf_b", "{}"))
                    self.assertEqual(sub2["status"], "queued")

                    # Fill slot 2 of 2 with a SYNC job via _create_sync_job_record -> admitted & queued!
                    sync_jid = server._create_sync_job_record("reexam_only", "wolf_c")
                    self.assertEqual(json.loads(server.api_poll_job(sync_jid))["status"], "queued")

                    # Now waiting queue is 2/2 full -> another SYNC job MUST be rejected with queue_full!
                    with self.assertRaisesRegex(RuntimeError, "queue_full"):
                        server._create_sync_job_record("reexam_only", "wolf_overflow")

                    # Waiting sync thread is unblocked IMMEDIATELY when api_cancel_job revokes it!
                    sync_err: dict[str, BaseException] = {}
                    sync_wait_started = threading.Event()

                    def _wait_sync():
                        sync_wait_started.set()
                        try:
                            ctx = server.ASYNC_CANCEL_CTXS.get(sync_jid)
                            server.SCHEDULER.wait_for_sync_gpu_slot(sync_jid, cancel_ctx=ctx)
                        except BaseException as exc:  # noqa: BLE001
                            sync_err["exc"] = exc

                    t_sync = threading.Thread(target=_wait_sync, daemon=True)
                    t_sync.start()
                    self.assertTrue(sync_wait_started.wait(timeout=2.0))
                    time.sleep(0.03)

                    can = json.loads(server.api_cancel_job(sync_jid))
                    self.assertEqual(can["status"], "cancelled")
                    t_sync.join(timeout=2.0)
                    self.assertFalse(t_sync.is_alive())
                    self.assertIsInstance(sync_err.get("exc"), server.JobCancelledError)

                    # Release job #1 and drain job #2.
                    async_release.set()
                    deadline = time.time() + 5.0
                    while time.time() < deadline:
                        s1 = json.loads(server.api_poll_job(sub1["job_id"]))["status"]
                        s2 = json.loads(server.api_poll_job(sub2["job_id"]))["status"]
                        if s1 == "completed" and s2 == "completed":
                            break
                        time.sleep(0.02)
                    self.assertEqual(json.loads(server.api_poll_job(sub1["job_id"]))["status"], "completed")
                    self.assertEqual(json.loads(server.api_poll_job(sub2["job_id"]))["status"], "completed")

    def test_a5_03_10000_historical_jobs_no_dir_scan_incremental_index_compaction_and_poll_p95(self):
        server = _fresh_server("a5_03")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            drive = root / "drive"
            work = root / "work"
            (work / "runtime" / "jobs").mkdir(parents=True, exist_ok=True)
            (drive / "runtime" / "jobs").mkdir(parents=True, exist_ok=True)

            # Build a 10,000-historical-job index fixture where 1 active job is OLDER than 20 newer terminal jobs!
            now = time.time()
            jobs_map: dict[str, dict] = {}
            idem_map: dict[str, str] = {}
            for i in range(9980):
                jid = f"mjob_hist_{i:05d}"
                jobs_map[jid] = {
                    "job_id": jid,
                    "job_type": "noop",
                    "monster_id": f"m_{i % 50}",
                    "attempt": 1,
                    "seq": 3,
                    "status": "completed",
                    "stage": "noop",
                    "stage_display": "noop",
                    "overall_pct": 100.0,
                    "interrupted": False,
                    "cancel_requested": False,
                    "cancel_confirmed": False,
                    "idempotency_key": f"hist_k_{i}",
                    "worker_boot_id": server.WORKER_BOOT_ID,
                    "created_at": "2026-12-30T00:00:00+08:00",
                    "started_at": "2026-12-30T00:00:01+08:00",
                    "finished_at": "2026-12-30T00:00:02+08:00",
                    "updated_at": "2026-12-30 00:00:02",
                    "updated_unix": now - 10000.0 + i * 0.1,
                    "error": None,
                }
                idem_map[f"noop::m_{i % 50}::hist_k_{i}"] = jid

            # Active job at t = now - 500 (older than the 20 newest terminal jobs below!).
            old_active_jid = "mjob_active_buried"
            old_active_rec = {
                "job_id": old_active_jid,
                "job_type": "train_monster_probe",
                "monster_id": "boss_01",
                "attempt": 1,
                "seq": 2,
                "status": "running",
                "stage": "training",
                "stage_display": "训练 DINOv2 姿态头",
                "overall_pct": 33.0,
                "interrupted": False,
                "cancel_requested": False,
                "cancel_confirmed": False,
                "idempotency_key": "active_buried_k",
                "worker_boot_id": server.WORKER_BOOT_ID,
                "created_at": "2026-12-31T00:00:00+08:00",
                "started_at": "2026-12-31T00:00:01+08:00",
                "finished_at": None,
                "updated_at": "2026-12-31 00:00:10",
                "updated_unix": now - 500.0,
                "error": None,
            }
            jobs_map[old_active_jid] = dict(old_active_rec)
            idem_map["train_monster_probe::boss_01::active_buried_k"] = old_active_jid
            (work / "runtime" / "jobs" / f"{old_active_jid}.json").write_text(
                json.dumps(old_active_rec), encoding="utf-8"
            )
            (drive / "runtime" / "jobs" / f"{old_active_jid}.json").write_text(
                json.dumps(old_active_rec), encoding="utf-8"
            )

            # 20 terminal jobs NEWER than the active job (pushing active job well outside top-5!).
            for j in range(20):
                jid = f"mjob_recent_term_{j:02d}"
                jobs_map[jid] = {
                    "job_id": jid,
                    "job_type": "noop",
                    "monster_id": "boss_01",
                    "attempt": 1,
                    "seq": 3,
                    "status": "completed",
                    "stage": "noop",
                    "stage_display": "noop",
                    "overall_pct": 100.0,
                    "interrupted": False,
                    "cancel_requested": False,
                    "cancel_confirmed": False,
                    "idempotency_key": f"recent_k_{j}",
                    "worker_boot_id": server.WORKER_BOOT_ID,
                    "created_at": "2026-12-31T01:00:00+08:00",
                    "started_at": "2026-12-31T01:00:01+08:00",
                    "finished_at": "2026-12-31T01:00:02+08:00",
                    "updated_at": "2026-12-31 01:00:02",
                    "updated_unix": now - 20.0 + j,
                    "error": None,
                }
                idem_map[f"noop::boss_01::recent_k_{j}"] = jid

            self.assertEqual(len(jobs_map), 10001)
            base_idx = {
                "schema_version": 2,
                "jobs": jobs_map,
                "idempotency": idem_map,
                "active_job_ids": [old_active_jid],
                "updated_unix": now,
                "updated_at": "2026-12-31 01:00:30",
            }
            for idx_p in (work / "runtime" / "jobs_index.json", drive / "runtime" / "jobs_index.json"):
                idx_p.write_text(json.dumps(base_idx), encoding="utf-8")

            # Spy on Path.glob to guarantee ZERO historical directory scans during normal submit/poll/heartbeat!
            orig_glob = Path.glob
            jobs_dir_glob_calls = 0

            def spy_glob(self_path: Path, *args, **kwargs):
                nonlocal jobs_dir_glob_calls
                if self_path.name == "jobs":
                    jobs_dir_glob_calls += 1
                return orig_glob(self_path, *args, **kwargs)

            with (
                patch.object(server, "DRIVE_ROOT", drive),
                patch.object(server, "WORK_ROOT", work),
                patch.object(server, "INDEX_COMPACT_THRESHOLD", 6),
                patch.object(Path, "glob", spy_glob),
            ):
                # 1. Heartbeat MUST find old_active_jid even with 20 newer terminal jobs and 10,000 total records!
                hb = json.loads(server.api_heartbeat())
                self.assertEqual(hb["active_job_count"], 1)
                self.assertIsNotNone(hb["active_job"])
                self.assertEqual(hb["active_job"]["job_id"], old_active_jid)
                self.assertEqual(hb["active_jobs"][0]["job_id"], old_active_jid)

                # 2. Normal submit with new idempotency key: ZERO directory scans, incremental delta write (0 full index rewrites)!
                full_writes_before = server._INDEX_STORE.full_index_write_count
                sub = json.loads(
                    server.api_submit_job("noop", "boss_01", json.dumps({"idempotency_key": "brand_new_k1", "x": 1}))
                )
                new_jid = sub["job_id"]
                deadline = time.time() + 3.0
                while time.time() < deadline:
                    if json.loads(server.api_poll_job(new_jid))["status"] == "completed":
                        break
                    time.sleep(0.01)
                self.assertEqual(json.loads(server.api_poll_job(new_jid))["status"], "completed")
                self.assertEqual(jobs_dir_glob_calls, 0, "Normal submission MUST NOT scan historical jobs/ directory")
                self.assertEqual(
                    server._INDEX_STORE.full_index_write_count,
                    full_writes_before,
                    "Below compaction threshold, normal persistence must append JSONL delta without full index rewrite",
                )
                delta_file = work / "runtime" / "jobs_index.jsonl"
                self.assertTrue(delta_file.is_file() and delta_file.stat().st_size > 0)

                # 3. Measure 50 local poll_job calls -> p95 MUST be strictly < 100 ms!
                latencies_ms: list[float] = []
                for k in range(50):
                    t0 = time.perf_counter()
                    target = old_active_jid if k % 2 == 0 else new_jid
                    res = json.loads(server.api_poll_job(target))
                    latencies_ms.append((time.perf_counter() - t0) * 1000.0)
                    self.assertEqual(res["job_id"], target)
                latencies_ms.sort()
                p95_ms = latencies_ms[int(len(latencies_ms) * 0.95) - 1]
                self.assertLess(p95_ms, 100.0, f"Local poll p95={p95_ms:.2f}ms exceeded 100ms budget")
                self.assertEqual(jobs_dir_glob_calls, 0)

                # 4. Trigger threshold compaction (INDEX_COMPACT_THRESHOLD=6) via 2 more noop jobs (3 writes each).
                compactions_before = server._INDEX_STORE.compaction_count
                for idx_i in range(2):
                    s = json.loads(
                        server.api_submit_job("noop", "boss_01", json.dumps({"idempotency_key": f"compact_k_{idx_i}"}))
                    )
                    jid_c = s["job_id"]
                    dl = time.time() + 3.0
                    while time.time() < dl:
                        if json.loads(server.api_poll_job(jid_c))["status"] == "completed":
                            break
                        time.sleep(0.01)
                self.assertGreater(server._INDEX_STORE.compaction_count, compactions_before)
                compacted_idx = json.loads((work / "runtime" / "jobs_index.json").read_text(encoding="utf-8"))
                self.assertIn(new_jid, compacted_idx["jobs"])
                self.assertEqual(jobs_dir_glob_calls, 0)

    def test_a5_04_idempotency_fingerprint_dedupe_and_409_conflict_across_restart(self):
        server1 = _fresh_server("a5_04_b1")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            drive = root / "drive"
            work = root / "work"

            with patch.object(server1, "DRIVE_ROOT", drive), patch.object(server1, "WORK_ROOT", work):
                sub1 = json.loads(
                    server1.api_submit_job(
                        "noop",
                        "wolf_01",
                        json.dumps({"idempotency_key": "idem_fp_check", "epochs": 15, "seed": 42, "trace_id": "req-1"}),
                    )
                )
                jid1 = sub1["job_id"]
                self.assertTrue(str(sub1.get("input_fingerprint") or "").startswith("sha256:"))
                self.assertTrue(str(sub1.get("payload_digest") or "").startswith("sha256:"))
                self.assertEqual(sub1.get("protocol_version"), 1)
                self.assertEqual(sub1.get("task_version"), "monster-job-v2")

                deadline = time.time() + 3.0
                while time.time() < deadline:
                    if json.loads(server1.api_poll_job(jid1))["status"] == "completed":
                        break
                    time.sleep(0.01)

                # Semantically identical payload (different key order + different transient trace_id) -> deduplicated!
                sub_same = json.loads(
                    server1.api_submit_job(
                        "noop",
                        "wolf_01",
                        json.dumps({"seed": 42, "epochs": 15, "idempotency_key": "idem_fp_check", "trace_id": "req-2"}),
                    )
                )
                self.assertTrue(sub_same.get("deduplicated"))
                self.assertEqual(sub_same["job_id"], jid1)

                # Same composite key with DIFFERENT parameter -> 409 conflict, NEVER returns old result!
                sub_conflict = json.loads(
                    server1.api_submit_job(
                        "noop",
                        "wolf_01",
                        json.dumps({"idempotency_key": "idem_fp_check", "epochs": 30, "seed": 42}),
                    )
                )
                self.assertEqual(sub_conflict.get("http_status"), 409)
                self.assertEqual(sub_conflict.get("error"), "idempotency_conflict")
                self.assertEqual(sub_conflict.get("status"), "conflict")
                self.assertTrue(sub_conflict.get("conflict"))
                self.assertEqual(sub_conflict.get("existing_job_id"), jid1)
                self.assertNotEqual(
                    sub_conflict.get("existing_input_fingerprint"),
                    sub_conflict.get("requested_input_fingerprint"),
                )
                self.assertIsNone(sub_conflict.get("result"))

            # Verify 409 conflict guard survives Worker restart via persisted job record + rebuilt index!
            server2 = _fresh_server("a5_04_b2")
            with patch.object(server2, "DRIVE_ROOT", drive), patch.object(server2, "WORK_ROOT", work):
                server2.reconcile_persisted_state_on_startup()
                sub_conflict_after = json.loads(
                    server2.api_submit_job(
                        "noop",
                        "wolf_01",
                        json.dumps({"idempotency_key": "idem_fp_check", "epochs": 99, "seed": 42}),
                    )
                )
                self.assertEqual(sub_conflict_after.get("http_status"), 409)
                self.assertEqual(sub_conflict_after.get("error"), "idempotency_conflict")
                self.assertEqual(sub_conflict_after.get("existing_job_id"), jid1)

    def test_a5_05_protocol_compatibility_capabilities_and_notebook_queue_display(self):
        server = _fresh_server("a5_05")
        runtime = _load_module(f"stage3_runtime_{time.time_ns()}", SCRIPTS_DIR / "colab_runtime.py")
        protocol = json.loads((ROOT / "contracts" / "protocol.json").read_text(encoding="utf-8"))
        self.assertEqual(len(protocol["endpoints"]), 10)
        for cap_name in (
            "bounded_job_queue",
            "idempotency_fingerprint_check",
            "queue_position_reporting",
            "incremental_jobs_index",
            "active_jobs_index",
        ):
            self.assertIn(cap_name, protocol["optional_capabilities"])
            self.assertTrue(server.WORKER_CAPABILITIES.get(cap_name), f"Missing capability {cap_name}")
        self.assertEqual(server.WORKER_CAPABILITIES.get("gpu_concurrency_limit"), 1)

        html_out = runtime.render_progress_html(
            data={
                "monster_id": "wolf_01",
                "job_id": "mjob_q_demo",
                "job_type": "reexam_only",
                "stage": "queued",
                "stage_display": "已入队（等待执行）",
                "status": "queued",
                "queue_position": 3,
                "queue_depth": 5,
                "max_queue_size": 16,
                "overall_pct": 0.0,
                "detail": "waiting",
                "eta_str": "排队中",
                "gpu": {"display": "CPU 模式"},
                "updated_at": "2026-12-31 21:30:00",
                "updated_unix": time.time(),
            }
        )
        self.assertIn("排队位置", html_out)
        self.assertIn("第 3 位", html_out)


class Stage3A6ClientIntentAndReadOnlyResumeTests(unittest.TestCase):
    def setUp(self):
        self.client_mod = _load_module(f"stage3_client_{time.time_ns()}", INTEGRATION_DIR / "monster_client.py")

    def test_a6_01_response_lost_recovery_by_intent_and_idempotency_zero_resubmit_and_no_credentials(self):
        server = _fresh_server("a6_01")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            drive = root / "drive"
            work = root / "work"
            out_dir = root / "client_out"
            ledger_p = root / "state" / "job_intents.json"
            cap_p = root / "state" / "cap_cache.json"

            call_counts: dict[str, int] = {}
            drop_first_submit_response = {"drop": True}

            class ResponseLossTransport:
                def __init__(self, *args, **kwargs):
                    pass

                def predict(self, *args, api_name):
                    call_counts[api_name] = call_counts.get(api_name, 0) + 1
                    if api_name == "/heartbeat":
                        return server.api_heartbeat()
                    if api_name == "/submit_job":
                        # Server actually admits & runs the job, then network drops the response!
                        resp = server.api_submit_job(*args)
                        if drop_first_submit_response["drop"]:
                            drop_first_submit_response["drop"] = False
                            raise TimeoutError("simulated socket read timeout after server admitted job")
                        return resp
                    if api_name == "/poll_job":
                        return server.api_poll_job(*args)
                    if api_name == "/get_progress":
                        return server.api_get_progress(*args)
                    raise ValueError(f"unexpected endpoint {api_name}")

            secret_token = "SUPER_SECRET_TOKEN_XYZ_999"
            with patch.object(server, "DRIVE_ROOT", drive), patch.object(server, "WORK_ROOT", work):
                cli = self.client_mod.MonsterClient(
                    {"url": "https://worker.gradio.live", "username": "monster", "token": secret_token},
                    out_dir,
                    client_factory=ResponseLossTransport,
                    file_handler=lambda f: f,
                    intent_ledger_path=ledger_p,
                    capability_cache_path=cap_p,
                )

                # Submit with full DAG binding; network drops response after server receives it!
                with self.assertRaises(TimeoutError):
                    cli.submit_job(
                        "noop",
                        "wolf_01",
                        {"hello": "recover_me"},
                        idempotency_key="idem_lost_resp_01",
                        project_id="proj_alpha",
                        character_id="wolf_01",
                        run_id="run_001",
                        node_id="node_train",
                        attempt_id="att_1",
                    )

                # Verify pre-submit intent persisted with status=response_lost and ZERO credentials leaked!
                ledger_text = ledger_p.read_text(encoding="utf-8")
                self.assertNotIn(secret_token, ledger_text)
                self.assertNotIn("SUPER_SECRET", ledger_text)
                cap_text = cap_p.read_text(encoding="utf-8")
                self.assertNotIn(secret_token, cap_text)
                ledger_obj = json.loads(ledger_text)
                intent_rec = next(iter(ledger_obj["intents"].values()))
                self.assertEqual(intent_rec["status"], "response_lost")
                self.assertIsNone(intent_rec["job_id"])
                self.assertEqual(intent_rec["idempotency_key"], "idem_lost_resp_01")
                self.assertEqual(intent_rec["project_id"], "proj_alpha")
                self.assertTrue(str(intent_rec["input_fingerprint"]).startswith("sha256:"))

                # Wait briefly for worker noop job to finish on server side.
                time.sleep(0.1)

                # Single read-only resume_status call recovers the original job_id with ZERO auto resubmission!
                resumed = cli.resume_status(project_id="proj_alpha", sleep_fn=lambda _: None)
                self.assertTrue(resumed["read_only"])
                self.assertEqual(resumed["auto_resubmit_count"], 0)
                self.assertEqual(resumed["recovery_state"], "recovered_after_response_loss")
                self.assertTrue(resumed["recovered_via_idempotency"])
                self.assertFalse(resumed["mapping_drift"])
                self.assertIsNotNone(resumed["binding"]["job_id"])
                self.assertEqual(resumed["binding"]["project_id"], "proj_alpha")
                self.assertEqual(resumed["binding"]["character_id"], "wolf_01")
                self.assertEqual(resumed["binding"]["run_id"], "run_001")
                self.assertEqual(resumed["binding"]["node_id"], "node_train")
                self.assertEqual(resumed["binding"]["worker_boot_id"], server.WORKER_BOOT_ID)
                self.assertEqual(resumed["authoritative_job"]["status"], "completed")
                # CRITICAL RED LINE: /submit_job was NEVER called again!
                self.assertEqual(call_counts.get("/submit_job", 0), 1)

    def test_a6_02_boot_change_after_restart_detected_with_zero_resubmit(self):
        server1 = _fresh_server("a6_02_b1")
        server2 = _fresh_server("a6_02_b2")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            drive = root / "drive"
            work = root / "work"
            out_dir = root / "client_out"
            ledger_p = root / "state" / "job_intents.json"
            cap_p = root / "state" / "cap_cache.json"

            submit_calls = 0
            active_server = {"srv": server1}

            class RestartTransport:
                def __init__(self, *args, **kwargs):
                    pass

                def predict(self, *args, api_name):
                    nonlocal submit_calls
                    srv = active_server["srv"]
                    if api_name == "/heartbeat":
                        return srv.api_heartbeat()
                    if api_name == "/submit_job":
                        submit_calls += 1
                        return srv.api_submit_job(*args)
                    if api_name == "/poll_job":
                        return srv.api_poll_job(*args)
                    if api_name == "/get_progress":
                        return srv.api_get_progress(*args)
                    raise ValueError(api_name)

            with patch.object(server1, "DRIVE_ROOT", drive), patch.object(server1, "WORK_ROOT", work):
                cli1 = self.client_mod.MonsterClient(
                    {"url": "https://worker.gradio.live", "username": "monster", "token": "tok"},
                    out_dir,
                    client_factory=RestartTransport,
                    file_handler=lambda f: f,
                    intent_ledger_path=ledger_p,
                    capability_cache_path=cap_p,
                )
                # Persist a crashed running job on boot1 and bind an intent to it.
                crashed_jid = "mjob_boot1_crash"
                fp = self.client_mod._load_shared_task_progress().compute_job_fingerprint(
                    "train_monster_probe", "wolf_01", {"epochs": 15}
                )
                crashed_rec = {
                    "job_id": crashed_jid,
                    "job_type": "train_monster_probe",
                    "monster_id": "wolf_01",
                    "attempt": 1,
                    "seq": 2,
                    "status": "running",
                    "stage": "training",
                    "worker_boot_id": server1.WORKER_BOOT_ID,
                    "idempotency_key": "idem_boot_change",
                    **fp,
                    "created_at": "2026-12-31T00:00:00+08:00",
                    "updated_unix": time.time(),
                }
                server1._persist_job_record(crashed_rec)
                intent = cli1._intent_ledger.record_pre_submit(
                    job_type="train_monster_probe",
                    monster_id="wolf_01",
                    idempotency_key="idem_boot_change",
                    fingerprint=fp,
                    expected_boot_id=server1.WORKER_BOOT_ID,
                    registry_ref={"endpoint_host": "worker.gradio.live"},
                    project_id="proj_boot",
                )
                cli1._intent_ledger.record_submit_response(
                    intent["intent_id"],
                    {"job_id": crashed_jid, "status": "running", "worker_boot_id": server1.WORKER_BOOT_ID},
                    live_boot_id=server1.WORKER_BOOT_ID,
                )

            # Worker restarts as server2 (new boot_id) and reconciles crashed job to failed/interrupted.
            active_server["srv"] = server2
            with patch.object(server2, "DRIVE_ROOT", drive), patch.object(server2, "WORK_ROOT", work):
                server2.reconcile_persisted_state_on_startup()
                cli2 = self.client_mod.MonsterClient(
                    {"url": "https://worker.gradio.live", "username": "monster", "token": "tok"},
                    out_dir,
                    client_factory=RestartTransport,
                    file_handler=lambda f: f,
                    intent_ledger_path=ledger_p,
                    capability_cache_path=cap_p,
                )
                resumed = cli2.resume_status(project_id="proj_boot", sleep_fn=lambda _: None)
                self.assertTrue(resumed["read_only"])
                self.assertEqual(resumed["auto_resubmit_count"], 0)
                self.assertTrue(resumed["boot_mismatch"])
                self.assertEqual(resumed["expected_boot_id"], server1.WORKER_BOOT_ID)
                self.assertEqual(resumed["live_boot_id"], server2.WORKER_BOOT_ID)
                self.assertEqual(resumed["recovery_state"], "boot_changed_or_stale")
                self.assertEqual(resumed["authoritative_job"]["status"], "failed")
                self.assertTrue(resumed["authoritative_job"]["interrupted"])
                self.assertEqual(submit_calls, 0)

    def test_a6_03_mapping_drift_blocks_write_and_never_reruns(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            out_dir = root / "client_out"
            ledger_p = root / "state" / "job_intents.json"
            cap_p = root / "state" / "cap_cache.json"
            submit_calls = 0

            class DriftTransport:
                def __init__(self, *args, **kwargs):
                    pass

                def predict(self, *args, api_name):
                    nonlocal submit_calls
                    if api_name == "/heartbeat":
                        return json.dumps(
                            {
                                "protocol_version": 1,
                                "status": "READY",
                                "worker_boot_id": "boot_drift_1",
                                "worker_capabilities": {
                                    "persistent_jobs": True,
                                    "job_progress_query": True,
                                    "strict_scope_intersection": True,
                                    "readonly_job_query": True,
                                },
                            }
                        )
                    if api_name == "/poll_job":
                        # Remote job belongs to a DIFFERENT character & DIFFERENT input_fingerprint!
                        return json.dumps(
                            {
                                "job_id": "mjob_drift_99",
                                "job_type": "train_monster_probe",
                                "monster_id": "troll_other",
                                "status": "completed",
                                "stage": "awaiting_exam_review",
                                "input_fingerprint": "sha256:other_fingerprint_999",
                                "worker_boot_id": "boot_drift_1",
                            }
                        )
                    if api_name == "/submit_job":
                        submit_calls += 1
                    raise AssertionError(f"Unexpected endpoint {api_name}")

            cli = self.client_mod.MonsterClient(
                {"url": "https://worker.gradio.live", "username": "monster", "token": "tok"},
                out_dir,
                client_factory=DriftTransport,
                file_handler=lambda f: f,
                intent_ledger_path=ledger_p,
                capability_cache_path=cap_p,
            )
            fp = self.client_mod._load_shared_task_progress().compute_job_fingerprint(
                "train_monster_probe", "wolf_01", {"epochs": 15}
            )
            intent = cli._intent_ledger.record_pre_submit(
                job_type="train_monster_probe",
                monster_id="wolf_01",
                idempotency_key="idem_drift_1",
                fingerprint=fp,
                expected_boot_id="boot_drift_1",
                registry_ref={"endpoint_host": "worker.gradio.live"},
                project_id="proj_drift",
            )
            cli._intent_ledger.record_submit_response(
                intent["intent_id"],
                {"job_id": "mjob_drift_99", "status": "queued", "worker_boot_id": "boot_drift_1"},
                live_boot_id="boot_drift_1",
            )
            before_ledger = ledger_p.read_text(encoding="utf-8")

            resumed = cli.resume_status(project_id="proj_drift", sleep_fn=lambda _: None)
            self.assertTrue(resumed["read_only"])
            self.assertEqual(resumed["auto_resubmit_count"], 0)
            self.assertTrue(resumed["mapping_drift"])
            self.assertEqual(resumed["recovery_state"], "mapping_drift_blocked")
            self.assertTrue(any("intent_monster_drift" in d for d in resumed["drift_details"]))
            self.assertTrue(any("input_fingerprint_drift" in d for d in resumed["drift_details"]))
            self.assertEqual(submit_calls, 0)
            # Ledger MUST NOT be silently rebound/mutated on mapping drift!
            self.assertEqual(ledger_p.read_text(encoding="utf-8"), before_ledger)

    def test_a6_04_legacy_worker_boot_capability_cache_zero_trial_on_second_query(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            out_dir = root / "client_out"
            ledger_p = root / "state" / "job_intents.json"
            cap_p = root / "state" / "cap_cache.json"

            probe_counts = {"/get_progress": 0, "/poll_job": 0, "/heartbeat": 0}
            boot_state = {"boot_id": "boot_legacy_v1", "upgraded": False}

            class LegacyThenUpgradedTransport:
                def __init__(self, *args, **kwargs):
                    pass

                def predict(self, *args, api_name):
                    probe_counts[api_name] = probe_counts.get(api_name, 0) + 1
                    if api_name == "/heartbeat":
                        caps = (
                            {"job_progress_query": True, "persistent_jobs": True, "strict_scope_intersection": True}
                            if boot_state["upgraded"]
                            else {}
                        )
                        return json.dumps(
                            {
                                "protocol_version": 1,
                                "status": "READY",
                                "current_job": "IDLE",
                                "worker_boot_id": boot_state["boot_id"],
                                "worker_capabilities": caps,
                            }
                        )
                    if api_name == "/get_progress":
                        if not boot_state["upgraded"]:
                            raise ValueError("Cannot find a function with `api_name`: /get_progress.")
                        return json.dumps(
                            {
                                "monster_id": "wolf_01",
                                "job_id": "",
                                "status": "idle",
                                "stage": "idle",
                                "worker_boot_id": boot_state["boot_id"],
                            }
                        )
                    if api_name == "/poll_job":
                        if not boot_state["upgraded"]:
                            raise ValueError("Cannot find a function with `api_name`: /poll_job.")
                        return json.dumps({"error": "job_not_found"})
                    raise ValueError(api_name)

            # Query 1 on legacy boot_legacy_v1: probes /get_progress ONCE and caches missing endpoint by boot_id.
            cli1 = self.client_mod.MonsterClient(
                {"url": "https://legacy.gradio.live", "username": "monster", "token": "tok"},
                out_dir,
                client_factory=LegacyThenUpgradedTransport,
                file_handler=lambda f: f,
                intent_ledger_path=ledger_p,
                capability_cache_path=cap_p,
            )
            r1 = cli1.resume_status(monster_id_filter="wolf_01", sleep_fn=lambda _: None)
            self.assertEqual(probe_counts["/get_progress"], 1)
            self.assertTrue(r1["legacy_worker_degraded"])
            self.assertEqual(r1["auto_resubmit_count"], 0)

            # Query 2 with a BRAND-NEW MonsterClient instance on the SAME boot_legacy_v1 -> 0 trial-and-error calls!
            cli2 = self.client_mod.MonsterClient(
                {"url": "https://legacy.gradio.live", "username": "monster", "token": "tok"},
                out_dir,
                client_factory=LegacyThenUpgradedTransport,
                file_handler=lambda f: f,
                intent_ledger_path=ledger_p,
                capability_cache_path=cap_p,
            )
            r2 = cli2.resume_status(monster_id_filter="wolf_01", sleep_fn=lambda _: None)
            self.assertEqual(
                probe_counts["/get_progress"],
                1,
                "2nd query against same legacy boot MUST incur 0 trial-and-error /get_progress requests!",
            )
            self.assertTrue(r2["capability_cache_hit"])
            self.assertIn("/get_progress", r2["cached_missing_endpoints"])
            self.assertEqual(r2["auto_resubmit_count"], 0)

            # Query 3 after Worker upgrades & restarts with a NEW boot_id -> cache misses and uses /get_progress!
            boot_state["boot_id"] = "boot_upgraded_v2"
            boot_state["upgraded"] = True
            cli3 = self.client_mod.MonsterClient(
                {"url": "https://legacy.gradio.live", "username": "monster", "token": "tok"},
                out_dir,
                client_factory=LegacyThenUpgradedTransport,
                file_handler=lambda f: f,
                intent_ledger_path=ledger_p,
                capability_cache_path=cap_p,
            )
            r3 = cli3.resume_status(monster_id_filter="wolf_01", sleep_fn=lambda _: None)
            self.assertEqual(probe_counts["/get_progress"], 2)
            self.assertFalse(r3["legacy_worker_degraded"])
            self.assertEqual(r3["auto_resubmit_count"], 0)

    def test_a6_05_graded_backoff_and_offline_degraded_resume(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            drive = root / "drive"
            out_dir = root / "client_out"
            ledger_p = root / "state" / "job_intents.json"
            cap_p = root / "state" / "cap_cache.json"
            reg_p = root / "endpoint_registry.json"
            reg_p.write_text(
                json.dumps({"url": "https://offline.gradio.live", "username": "monster", "token": "tok"}),
                encoding="utf-8",
            )

            # Seed an intent + offline Drive job file.
            fp = self.client_mod._load_shared_task_progress().compute_job_fingerprint(
                "train_monster_probe", "wolf_off", {"epochs": 15}
            )
            ledger = self.client_mod._LocalIntentLedger(ledger_p)
            ledger.record_pre_submit(
                job_type="train_monster_probe",
                monster_id="wolf_off",
                idempotency_key="idem_offline_1",
                fingerprint=fp,
                expected_boot_id="boot_off_1",
                registry_ref={"endpoint_host": "offline.gradio.live"},
                project_id="proj_offline",
            )
            (drive / "runtime" / "jobs").mkdir(parents=True, exist_ok=True)
            (drive / "runtime" / "jobs" / "mjob_off_1.json").write_text(
                json.dumps(
                    {
                        "job_id": "mjob_off_1",
                        "job_type": "train_monster_probe",
                        "monster_id": "wolf_off",
                        "attempt": 1,
                        "seq": 4,
                        "status": "completed",
                        "stage": "awaiting_exam_review",
                        "review_status": "pending",
                        "idempotency_key": "idem_offline_1",
                        "worker_boot_id": "boot_off_1",
                        **fp,
                        "created_at": "2026-12-31T00:00:00+08:00",
                        "updated_unix": time.time(),
                    }
                ),
                encoding="utf-8",
            )
            (drive / "runtime" / "jobs_index.json").write_text(
                json.dumps(
                    {
                        "schema_version": 2,
                        "jobs": {},
                        "idempotency": {"train_monster_probe::wolf_off::idem_offline_1": "mjob_off_1"},
                        "updated_unix": time.time(),
                    }
                ),
                encoding="utf-8",
            )

            # Part A: Transient TimeoutError recovers on 3rd attempt with strictly graded backoff!
            flaky_attempts = {"n": 0}
            recorded_sleeps: list[float] = []

            class FlakyTransport:
                def __init__(self, *args, **kwargs):
                    flaky_attempts["n"] += 1
                    if flaky_attempts["n"] <= 2:
                        raise TimeoutError("transient connect timeout")

                def predict(self, *args, api_name):
                    if api_name == "/heartbeat":
                        return json.dumps(
                            {
                                "protocol_version": 1,
                                "status": "READY",
                                "worker_boot_id": "boot_off_1",
                                "worker_capabilities": {"persistent_jobs": True},
                            }
                        )
                    if api_name == "/poll_job":
                        return json.dumps({"error": "job_not_found"})
                    if api_name == "/get_progress":
                        return json.dumps({"monster_id": "wolf_off", "status": "idle", "stage": "idle"})
                    raise ValueError(api_name)

            rep_flaky = self.client_mod.MonsterClient.resume_from_registry(
                reg_p,
                out_dir,
                intent_ledger_path=ledger_p,
                capability_cache_path=cap_p,
                client_factory=FlakyTransport,
                file_handler=lambda f: f,
                project_id="proj_offline",
                drive_root=str(drive),
                max_retries=2,
                backoff_base=0.05,
                sleep_fn=recorded_sleeps.append,
            )
            self.assertEqual(recorded_sleeps, [0.05, 0.1])
            self.assertTrue(rep_flaky["worker_reachable"])
            self.assertEqual(rep_flaky["auto_resubmit_count"], 0)
            self.assertEqual(rep_flaky["binding"]["job_id"], "mjob_off_1")

            # Part B: Total unreachability degrades cleanly via CLI `resume` without crashing or resubmitting!
            def always_offline(*args, **kwargs):
                raise ConnectionError("network unreachable")

            buf = io.StringIO()
            with (
                patch.object(
                    self.client_mod, "_call_with_graded_backoff", side_effect=ConnectionError("network unreachable")
                ),
                redirect_stdout(buf),
            ):
                rc = self.client_mod.main(
                    [
                        "--registry",
                        str(reg_p),
                        "--output",
                        str(out_dir),
                        "--intent-ledger",
                        str(ledger_p),
                        "resume",
                        "--project-id",
                        "proj_offline",
                        "--drive-root",
                        str(drive),
                        "--max-retries",
                        "1",
                        "--backoff-base",
                        "0.01",
                    ]
                )
            self.assertEqual(rc, 0)
            cli_out = json.loads(buf.getvalue())
            self.assertTrue(cli_out["read_only"])
            self.assertEqual(cli_out["auto_resubmit_count"], 0)
            self.assertEqual(cli_out["recovery_state"], "worker_unreachable")
            self.assertEqual(cli_out["binding"]["job_id"], "mjob_off_1")
            self.assertEqual(cli_out["authoritative_job"]["status"], "completed")
            self.assertEqual(cli_out["review_status"], "pending")


class Stage3Round1ReviewRegressions(unittest.TestCase):
    """Automated regressions closing all 3 P0 + 7 P1 + 2 polish findings from Round 1 blind review."""

    def setUp(self):
        self.client_mod = _load_module(f"stage3_r1_client_{time.time_ns()}", INTEGRATION_DIR / "monster_client.py")
        self.tp = _load_module(f"stage3_r1_tp_{time.time_ns()}", WORKER_DIR / "task_progress.py")

    # ------------------------------------------------------------------
    # P0-1: Lost lease must fence queued async & real sync api_reexam_only across all 3 timings
    # ------------------------------------------------------------------
    def test_r1_p0_01_lease_loss_fences_queued_async_and_real_sync_reexam_across_all_3_timings(self):
        import types
        from http.server import BaseHTTPRequestHandler  # noqa: F401

        # Timing A: Lease lost while 1 async + 1 real sync api_reexam_only are queued behind running job #1
        server = _fresh_server("r1_p0_01_a")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            drive = root / "drive"
            work = root / "work"
            reg_p = drive / "runtime" / "endpoint_registry.json"
            reg_p.parent.mkdir(parents=True, exist_ok=True)
            reg_p.write_text(
                json.dumps(
                    {
                        "worker_boot_id": server.WORKER_BOOT_ID,
                        "status": "ONLINE",
                        "last_heartbeat_unix": time.time(),
                        "lease_expires_unix": time.time() + 300.0,
                    }
                ),
                encoding="utf-8",
            )
            first_entered = threading.Event()
            release_first = threading.Event()
            pipeline_calls: list[str] = []

            def fake_reexam_pipeline(monster_id, **kwargs):
                pipeline_calls.append(monster_id)
                if monster_id == "wolf_first":
                    first_entered.set()
                    release_first.wait(timeout=5.0)
                return {
                    "verification_complete": True,
                    "execution_status": "completed",
                    "exam_passed": True,
                }

            fake_pr = types.SimpleNamespace(
                DRIVE_ROOT=drive,
                WORK_ROOT=work,
                reexam_existing_monster=fake_reexam_pipeline,
            )
            with (
                patch.object(server, "DRIVE_ROOT", drive),
                patch.object(server, "WORK_ROOT", work),
                patch.object(server, "REGISTRY_PATH", reg_p),
                patch.dict(sys.modules, {"pipeline_runner": fake_pr}),
            ):
                sub1 = json.loads(server.api_submit_job("reexam_only", "wolf_first", "{}"))
                self.assertTrue(first_entered.wait(timeout=3.0))

                # Queue 1 async + 1 REAL sync api_reexam_only behind running job #1!
                sub_async = json.loads(server.api_submit_job("reexam_only", "wolf_queued_async", "{}"))
                self.assertEqual(sub_async["status"], "queued")

                sync_exc: dict[str, BaseException] = {}
                sync_started = threading.Event()

                def _run_real_sync():
                    sync_started.set()
                    try:
                        server.api_reexam_only("wolf_queued_sync", rerender_exam=False, auto_shutdown_after=False)
                    except BaseException as exc:  # noqa: BLE001
                        sync_exc["exc"] = exc

                t_sync = threading.Thread(target=_run_real_sync, daemon=True)
                t_sync.start()
                self.assertTrue(sync_started.wait(timeout=2.0))
                try:
                    # Wait until BOTH async & sync jobs have completed _admit_job_record (including _renew_boot_lease)
                    # and are actually sitting in the scheduler queue!
                    dl = time.time() + 3.0
                    while time.time() < dl:
                        if len(server.SCHEDULER.queue_state()["queued_gpu_job_ids"]) == 2:
                            break
                        time.sleep(0.01)
                    self.assertEqual(len(server.SCHEDULER.queue_state()["queued_gpu_job_ids"]), 2)

                    # Foreign unexpired boot takes over endpoint_registry.json!
                    reg_p.write_text(
                        json.dumps(
                            {
                                "worker_boot_id": "boot_foreign_winner",
                                "status": "ONLINE",
                                "last_heartbeat_unix": time.time(),
                                "lease_expires_unix": time.time() + 600.0,
                            }
                        ),
                        encoding="utf-8",
                    )
                    hb = json.loads(server.api_heartbeat())
                    self.assertFalse(hb["exclusive_boot"])
                    self.assertFalse(hb["accepting_jobs"])

                    # Snapshot Drive mtimes after takeover to prove 0 Drive writes for queued jobs!
                    drive_snapshot_before = {str(p): p.read_bytes() for p in drive.rglob("*") if p.is_file()}
                    release_first.set()
                    t_sync.join(timeout=3.0)
                    time.sleep(0.15)

                    self.assertEqual(
                        pipeline_calls, ["wolf_first"], f"Queued jobs ran after lease loss: {pipeline_calls}"
                    )
                    self.assertIsInstance(sync_exc.get("exc"), server.BootOwnershipLostError)
                    self.assertEqual(
                        json.loads(server.api_poll_job(sub_async["job_id"]))["failure_code"], "boot_ownership_lost"
                    )
                    # Zero new Drive files written for either queued job!
                    for p in drive.rglob("*"):
                        if p.is_file():
                            self.assertNotIn("wolf_queued_async", str(p))
                            self.assertNotIn("wolf_queued_sync", str(p))
                            if (
                                str(p) in drive_snapshot_before
                                and "wolf_first" not in str(p)
                                and sub1["job_id"] not in str(p)
                            ):
                                self.assertEqual(p.read_bytes(), drive_snapshot_before[str(p)])
                finally:
                    release_first.set()
                    t_sync.join(timeout=2.0)

        # Timing B & C: Lease lost while holding ticket waiting on GUARD.lock AND mid-start_persist (drive_fenced)
        server_bc = _fresh_server("r1_p0_01_bc")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            drive = root / "drive"
            work = root / "work"
            reg_p = drive / "runtime" / "endpoint_registry.json"
            reg_p.parent.mkdir(parents=True, exist_ok=True)
            reg_p.write_text(
                json.dumps(
                    {
                        "worker_boot_id": server_bc.WORKER_BOOT_ID,
                        "status": "ONLINE",
                        "last_heartbeat_unix": time.time(),
                        "lease_expires_unix": time.time() + 300.0,
                    }
                ),
                encoding="utf-8",
            )
            calls_bc: list[str] = []
            fake_pr_bc = types.SimpleNamespace(
                DRIVE_ROOT=drive,
                WORK_ROOT=work,
                reexam_existing_monster=lambda mid, **kw: calls_bc.append(mid) or {"verification_complete": True},
            )
            with (
                patch.object(server_bc, "DRIVE_ROOT", drive),
                patch.object(server_bc, "WORK_ROOT", work),
                patch.object(server_bc, "REGISTRY_PATH", reg_p),
                patch.dict(sys.modules, {"pipeline_runner": fake_pr_bc}),
            ):
                # Timing B: Hold GUARD.lock while async job gets dequeued & waits on GUARD.lock, then take over registry!
                with server_bc.GUARD.lock:
                    sub_b = json.loads(server_bc.api_submit_job("reexam_only", "wolf_timing_b", "{}"))
                    time.sleep(0.08)
                    reg_p.write_text(
                        json.dumps(
                            {
                                "worker_boot_id": "boot_takeover_b",
                                "status": "ONLINE",
                                "last_heartbeat_unix": time.time(),
                                "lease_expires_unix": time.time() + 600.0,
                            }
                        ),
                        encoding="utf-8",
                    )
                time.sleep(0.2)
                self.assertEqual(calls_bc, [])
                self.assertEqual(
                    json.loads(server_bc.api_poll_job(sub_b["job_id"]))["failure_code"], "boot_ownership_lost"
                )

        # Timing C: Ownership taken over DURING start_persist (drive_fenced=True) -> 0 pipeline calls!
        server_c = _fresh_server("r1_p0_01_c")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            drive = root / "drive"
            work = root / "work"
            reg_p = drive / "runtime" / "endpoint_registry.json"
            reg_p.parent.mkdir(parents=True, exist_ok=True)
            reg_p.write_text(
                json.dumps(
                    {
                        "worker_boot_id": server_c.WORKER_BOOT_ID,
                        "status": "ONLINE",
                        "last_heartbeat_unix": time.time(),
                        "lease_expires_unix": time.time() + 300.0,
                    }
                ),
                encoding="utf-8",
            )
            calls_c: list[str] = []
            fake_pr_c = types.SimpleNamespace(
                DRIVE_ROOT=drive,
                WORK_ROOT=work,
                reexam_existing_monster=lambda mid, **kw: calls_c.append(mid) or {"verification_complete": True},
            )
            orig_persist = server_c._persist_job_record

            def hijack_on_running(rec, *args, **kwargs):
                if rec.get("status") == "running":
                    reg_p.write_text(
                        json.dumps(
                            {
                                "worker_boot_id": "boot_takeover_c",
                                "status": "ONLINE",
                                "last_heartbeat_unix": time.time(),
                                "lease_expires_unix": time.time() + 600.0,
                            }
                        ),
                        encoding="utf-8",
                    )
                return orig_persist(rec, *args, **kwargs)

            with (
                patch.object(server_c, "DRIVE_ROOT", drive),
                patch.object(server_c, "WORK_ROOT", work),
                patch.object(server_c, "REGISTRY_PATH", reg_p),
                patch.object(server_c, "_persist_job_record", side_effect=hijack_on_running),
                patch.dict(sys.modules, {"pipeline_runner": fake_pr_c}),
            ):
                sub_c = json.loads(server_c.api_submit_job("reexam_only", "wolf_timing_c", "{}"))
                dl = time.time() + 3.0
                while time.time() < dl:
                    st = json.loads(server_c.api_poll_job(sub_c["job_id"]))
                    if st["status"] == "failed":
                        break
                    time.sleep(0.02)
                self.assertEqual(calls_c, [])
                self.assertEqual(
                    json.loads(server_c.api_poll_job(sub_c["job_id"]))["failure_code"], "boot_ownership_lost"
                )

    # ------------------------------------------------------------------
    # P0-2: ComfyUI still running holds GPU slot + A6 resume_status sends 0 /interrupt
    # ------------------------------------------------------------------
    def test_r1_p0_02_comfyui_running_holds_gpu_slot_and_readonly_resume_zero_interrupts(self):
        import types
        from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

        comfy_state = {"still_running": True, "interrupts": 0}

        class MockComfyHandler(BaseHTTPRequestHandler):
            def log_message(self, format, *args):
                pass

            def do_GET(self):
                if self.path == "/queue":
                    running = [[0, "pid_busy_1", {}, {"client_id": "cid_1"}]] if comfy_state["still_running"] else []
                    body = json.dumps({"queue_running": running, "queue_pending": []}).encode("utf-8")
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.end_headers()
                    self.wfile.write(body)
                else:
                    self.send_response(200)
                    self.end_headers()
                    self.wfile.write(b"{}")

            def do_POST(self):
                _ = self.rfile.read(int(self.headers.get("Content-Length") or 0))
                if self.path == "/interrupt":
                    comfy_state["interrupts"] += 1
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(b"{}")

        httpd = ThreadingHTTPServer(("127.0.0.1", 0), MockComfyHandler)
        comfy_url = f"http://127.0.0.1:{httpd.server_address[1]}"
        http_t = threading.Thread(target=httpd.serve_forever, daemon=True)
        http_t.start()

        server = _fresh_server("r1_p0_02")
        try:
            with tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                drive = root / "drive"
                work = root / "work"
                reexam_runs: list[str] = []
                anim_started = threading.Event()

                def fake_anim_runner(
                    monster_id,
                    actions_csv,
                    bake_glb_on_cloud=True,
                    auto_shutdown_after=False,
                    *,
                    job_id=None,
                    cancel_ctx=None,
                ):
                    # Register an active ComfyUI prompt for this job, then wait to be cancelled.
                    reg_p = server._comfy_prompt_registry_path(str(job_id), work_root=work)
                    reg_p.parent.mkdir(parents=True, exist_ok=True)
                    reg_p.write_text(
                        json.dumps(
                            {
                                "job_id": job_id,
                                "prompts": [
                                    {
                                        "prompt_id": "pid_busy_1",
                                        "client_id": "cid_1",
                                        "comfy_url": comfy_url,
                                        "status": "submitted",
                                    }
                                ],
                            }
                        ),
                        encoding="utf-8",
                    )
                    anim_started.set()
                    while True:
                        if cancel_ctx is not None:
                            cancel_ctx.check_cancelled()
                        time.sleep(0.01)

                fake_pr = types.SimpleNamespace(
                    DRIVE_ROOT=drive,
                    WORK_ROOT=work,
                    reexam_existing_monster=lambda mid, **kw: (
                        reexam_runs.append(mid)
                        or {
                            "verification_complete": True,
                            "execution_status": "completed",
                        }
                    ),
                )

                with (
                    patch.object(server, "DRIVE_ROOT", drive),
                    patch.object(server, "WORK_ROOT", work),
                    patch.object(server, "COMFY_URL", comfy_url),
                    patch.object(server, "_run_generate_actions_batch", side_effect=fake_anim_runner),
                    patch.dict(sys.modules, {"pipeline_runner": fake_pr}),
                ):
                    sub_anim = json.loads(
                        server.api_submit_job(
                            "generate_actions_batch", "wolf_anim", json.dumps({"actions_csv": "idle"})
                        )
                    )
                    self.assertTrue(anim_started.wait(timeout=3.0))

                    # Queue reexam_only AND a 3rd cancellable job behind it!
                    sub_reexam = json.loads(server.api_submit_job("reexam_only", "wolf_next", "{}"))
                    sub_cancel_q = json.loads(server.api_submit_job("reexam_only", "wolf_revoke", "{}"))
                    self.assertEqual(sub_reexam["status"], "queued")

                    # Cancel the running ComfyUI job -> ComfyUI keeps pid_busy_1 in /queue so job stays cancelling/unverified!
                    server.api_cancel_job(sub_anim["job_id"])
                    dl = time.time() + 3.0
                    while time.time() < dl:
                        with server.ASYNC_JOB_LOCK:
                            st_anim = dict(server.ASYNC_JOBS[sub_anim["job_id"]])
                        if st_anim.get("cancel_ack") == "cancel_unverified_external_service":
                            break
                        time.sleep(0.02)
                    self.assertEqual(st_anim["status"], "cancelling")
                    self.assertEqual(st_anim["cancel_ack"], "cancel_unverified_external_service")

                    # Wait briefly while ComfyUI is STILL running -> queued reexam_only MUST NOT enter pipeline!
                    time.sleep(0.25)
                    self.assertEqual(
                        reexam_runs, [], "Queued GPU job entered pipeline while ComfyUI prompt was still running!"
                    )

                    # Queued revocation MUST stay responsive while GPU slot is held!
                    rev = json.loads(server.api_cancel_job(sub_cancel_q["job_id"]))
                    self.assertEqual(rev["status"], "cancelled")

                    # Part B: A6 resume_status MUST be strictly read-only with 0 POST /interrupt to ComfyUI!
                    interrupts_before_resume = comfy_state["interrupts"]

                    class LiveServerTransport:
                        def __init__(self, *args, **kwargs):
                            pass

                        def predict(self, *args, api_name):
                            if api_name == "/heartbeat":
                                return server.api_heartbeat()
                            if api_name == "/poll_job":
                                return server.api_poll_job(*args)
                            if api_name == "/get_progress":
                                return server.api_get_progress(*args)
                            raise ValueError(api_name)

                    cli = self.client_mod.MonsterClient(
                        {"url": "https://worker.gradio.live", "username": "monster", "token": "tok"},
                        root / "client_out",
                        client_factory=LiveServerTransport,
                        file_handler=lambda f: f,
                    )
                    resumed = cli.resume_status(job_id=sub_anim["job_id"], sleep_fn=lambda _: None)
                    self.assertTrue(resumed["read_only"])
                    self.assertEqual(resumed["auto_resubmit_count"], 0)
                    self.assertEqual(resumed["authoritative_job"]["status"], "cancelling")
                    self.assertEqual(
                        comfy_state["interrupts"],
                        interrupts_before_resume,
                        "Read-only resume_status MUST NOT send POST /interrupt to ComfyUI!",
                    )

                    # Now ComfyUI prompt finishes/disappears -> passive verifier releases GPU hold -> reexam_only runs ONCE!
                    comfy_state["still_running"] = False
                    dl2 = time.time() + 5.0
                    while time.time() < dl2:
                        if json.loads(server.api_poll_job(sub_reexam["job_id"]))["status"] == "completed":
                            break
                        time.sleep(0.03)
                    self.assertEqual(reexam_runs, ["wolf_next"])
                    self.assertEqual(json.loads(server.api_poll_job(sub_anim["job_id"]))["status"], "cancelled")
        finally:
            httpd.shutdown()
            httpd.server_close()

    # ------------------------------------------------------------------
    # P0-3: Strict whitelist intent ledger leaks ZERO of 4 planted sentinels
    # ------------------------------------------------------------------
    def test_r1_p0_03_intent_ledger_whitelist_zero_plaintext_leak_for_4_sentinels(self):
        sentinels = (
            "SENTINEL_META_SECRET_111",
            "SENTINEL_REGISTRY_RAW_222",
            "SENTINEL_URL_CRED_333",
            "SENTINEL_EXC_AND_DETAIL_444",
        )
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            out_dir = root / "project_output"
            call_idx = {"n": 0}

            class LeakyErrorTransport:
                def __init__(self, *args, **kwargs):
                    pass

                def predict(self, *args, api_name):
                    if api_name == "/heartbeat":
                        return json.dumps(
                            {
                                "protocol_version": 1,
                                "status": "READY",
                                "worker_boot_id": "boot_sec_1",
                                "worker_capabilities": {"persistent_jobs": True, "idempotent_submit": True},
                            }
                        )
                    if api_name == "/submit_job":
                        call_idx["n"] += 1
                        if call_idx["n"] == 1:
                            raise TimeoutError(f"socket failed with {sentinels[3]} and https://u:{sentinels[2]}@host/x")
                        return json.dumps(
                            {
                                "error": "queue_full",
                                "http_status": 429,
                                "status": "rejected",
                                "detail": f"rejected because {sentinels[3]}",
                            }
                        )
                    raise ValueError(api_name)

            cli = self.client_mod.MonsterClient(
                {"url": "https://worker.gradio.live", "username": "monster", "token": sentinels[1]},
                out_dir,
                client_factory=LeakyErrorTransport,
                file_handler=lambda f: f,
            )

            # Submit #1: transport exception carrying sentinel[3] & sentinel[2], payload carrying sentinel[0] & sentinel[1]!
            with self.assertRaises(TimeoutError):
                cli.submit_job(
                    "train_monster_probe",
                    "wolf_sec",
                    {
                        "custom_meta_json": json.dumps({"note": sentinels[0], "reg": sentinels[1]}),
                        "endpoint_registry_blob": json.dumps(
                            {"token": sentinels[1], "url": f"https://u:{sentinels[2]}@h"}
                        ),
                    },
                    idempotency_key="idem_sec_1",
                )

            # Submit #2: remote rejection detail carrying sentinel[3]
            rej = cli.submit_job(
                "train_monster_probe",
                "wolf_sec",
                {"custom_meta_json": json.dumps({"secret": sentinels[0]})},
                idempotency_key="idem_sec_2",
            )
            self.assertEqual(rej["status"], "rejected")

            ledger_text = cli.intent_ledger_path.read_text(encoding="utf-8")
            cap_text = cli.capability_cache_path.read_text(encoding="utf-8")
            for s in sentinels:
                self.assertNotIn(s, ledger_text, f"Sentinel {s} leaked into job_intents.json!")
                self.assertNotIn(s, cap_text, f"Sentinel {s} leaked into worker_capability_cache.json!")

            ledger_obj = json.loads(ledger_text)
            for intent in ledger_obj["intents"].values():
                self.assertNotIn("normalized_params", intent)
                self.assertNotIn("submit_error", intent)
                self.assertIn(intent["submit_error_code"], self.client_mod.ALLOWED_SUBMIT_ERROR_CODES)

    # ------------------------------------------------------------------
    # P1-1: Pre-submit write failure blocks RPC (0 calls) + concurrent writes preserve both intents
    # ------------------------------------------------------------------
    def test_r1_p1_01_intent_write_failure_blocks_rpc_and_concurrent_writes_preserve_both(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            submit_calls = {"n": 0}

            class CountingTransport:
                def __init__(self, *args, **kwargs):
                    pass

                def predict(self, *args, api_name):
                    if api_name == "/heartbeat":
                        return json.dumps(
                            {
                                "protocol_version": 1,
                                "status": "READY",
                                "worker_boot_id": "boot_p1_1",
                                "worker_capabilities": {"persistent_jobs": True, "idempotent_submit": True},
                            }
                        )
                    if api_name == "/submit_job":
                        submit_calls["n"] += 1
                        return json.dumps({"job_id": f"mjob_c_{submit_calls['n']}", "status": "queued"})
                    raise ValueError(api_name)

            # Part A: Ledger parent is a regular file -> pre-submit fails BEFORE RPC (0 /submit_job calls!).
            blocker_file = root / "not_a_dir"
            blocker_file.write_text("file", encoding="utf-8")
            cli_bad = self.client_mod.MonsterClient(
                {"url": "https://worker.gradio.live", "username": "monster", "token": "tok"},
                root / "out_bad",
                client_factory=CountingTransport,
                file_handler=lambda f: f,
                intent_ledger_path=blocker_file / "job_intents.json",
                capability_cache_path=root / "cap_bad.json",
            )
            with self.assertRaises(RuntimeError):
                cli_bad.submit_job("noop", "wolf_fail", {"x": 1}, idempotency_key="idem_blocked")
            self.assertEqual(submit_calls["n"], 0, "Pre-submit ledger failure MUST block /submit_job RPC!")

            # Part B: Two clients concurrently submitting to the SAME ledger preserve BOTH intents!
            shared_ledger = root / "shared" / "job_intents.json"
            shared_cap = root / "shared" / "cap.json"
            cli1 = self.client_mod.MonsterClient(
                {"url": "https://worker.gradio.live", "username": "monster", "token": "tok"},
                root / "out1",
                client_factory=CountingTransport,
                file_handler=lambda f: f,
                intent_ledger_path=shared_ledger,
                capability_cache_path=shared_cap,
            )
            cli2 = self.client_mod.MonsterClient(
                {"url": "https://worker.gradio.live", "username": "monster", "token": "tok"},
                root / "out2",
                client_factory=CountingTransport,
                file_handler=lambda f: f,
                intent_ledger_path=shared_ledger,
                capability_cache_path=shared_cap,
            )
            b = threading.Barrier(2)
            out_res: list[dict] = [None, None]  # type: ignore[list-item]

            def _do(idx: int, c):
                b.wait(timeout=3.0)
                out_res[idx] = c.submit_job("noop", f"wolf_{idx}", {"k": idx}, idempotency_key=f"idem_con_{idx}")

            t1 = threading.Thread(target=_do, args=(0, cli1))
            t2 = threading.Thread(target=_do, args=(1, cli2))
            t1.start()
            t2.start()
            t1.join(timeout=5.0)
            t2.join(timeout=5.0)

            saved = json.loads(shared_ledger.read_text(encoding="utf-8"))
            self.assertEqual(len(saved["intents"]), 2, f"Concurrent ledger write lost an intent: {saved}")
            self.assertIn(out_res[0]["intent_id"], saved["intents"])
            self.assertIn(out_res[1]["intent_id"], saved["intents"])

            # Part C: Post-submit binding failure returns job_id + idempotency_key + warning (0 auto-resubmit).
            before_calls = submit_calls["n"]
            with patch.object(cli1._intent_ledger, "record_submit_response", side_effect=OSError("disk full")):
                res_post = cli1.submit_job("noop", "wolf_post_fail", {"k": 9}, idempotency_key="idem_post_fail")
            self.assertEqual(submit_calls["n"], before_calls + 1)
            self.assertTrue(res_post["job_id"].startswith("mjob_c_"))
            self.assertEqual(res_post["idempotency_key"], "idem_post_fail")
            self.assertTrue(res_post.get("intent_persist_warning"))
            self.assertTrue(any("严禁自动重提" in w for w in res_post.get("capability_warnings", [])))

    # ------------------------------------------------------------------
    # P1-2: Lossless >512-char fingerprint, defaults equivalence, and file content digest
    # ------------------------------------------------------------------
    def test_r1_p1_02_lossless_long_fingerprint_defaults_equivalence_and_file_content_digest(self):
        server = _fresh_server("r1_p1_02")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            drive = root / "drive"
            work = root / "work"
            blend_file = root / "rigged.blend"
            blend_file.write_bytes(b"BLEND_CONTENT_V1")

            prefix_550 = "A" * 550
            meta_x = json.dumps({"pad": prefix_550, "axis": "X"})
            meta_y = json.dumps({"pad": prefix_550, "axis": "Y"})

            with patch.object(server, "DRIVE_ROOT", drive), patch.object(server, "WORK_ROOT", work):
                # Hold GPU lock so we test pure admission/fingerprint semantics cleanly.
                with server.GUARD.lock:
                    # 1. Long >550-char custom_meta_json differing only in trailing axis X vs Y -> MUST return 409!
                    s1 = json.loads(
                        server.api_submit_job(
                            "train_monster_probe",
                            "wolf_fp",
                            json.dumps({"idempotency_key": "idem_long_meta", "custom_meta_json": meta_x}),
                        )
                    )
                    self.assertEqual(s1["status"], "queued")

                    # 2. Omitted defaults vs explicit execution defaults -> MUST deduplicate (NOT 409)!
                    s1_equiv = json.loads(
                        server.api_submit_job(
                            "train_monster_probe",
                            "wolf_fp",
                            json.dumps(
                                {
                                    "idempotency_key": "idem_long_meta",
                                    "custom_meta_json": meta_x,
                                    "num_samples": 5000,
                                    "epochs": 15,
                                    "auto_shutdown_after": False,
                                }
                            ),
                        )
                    )
                    self.assertTrue(s1_equiv.get("deduplicated"))
                    self.assertEqual(s1_equiv["job_id"], s1["job_id"])

                    # Trailing axis X -> Y past 512 chars -> MUST be 409 conflict!
                    s1_diff = json.loads(
                        server.api_submit_job(
                            "train_monster_probe",
                            "wolf_fp",
                            json.dumps({"idempotency_key": "idem_long_meta", "custom_meta_json": meta_y}),
                        )
                    )
                    self.assertEqual(s1_diff.get("http_status"), 409)
                    self.assertEqual(s1_diff.get("error"), "idempotency_conflict")

                    # 3. Same file path with modified content -> MUST be 409 conflict!
                    sf1 = json.loads(
                        server.api_submit_job(
                            "train_monster_probe",
                            "wolf_fp",
                            json.dumps({"idempotency_key": "idem_file_v", "custom_blend_file": str(blend_file)}),
                        )
                    )
                    self.assertEqual(sf1["status"], "queued")
                    blend_file.write_bytes(b"BLEND_CONTENT_V2_MODIFIED")
                    sf2 = json.loads(
                        server.api_submit_job(
                            "train_monster_probe",
                            "wolf_fp",
                            json.dumps({"idempotency_key": "idem_file_v", "custom_blend_file": str(blend_file)}),
                        )
                    )
                    self.assertEqual(sf2.get("http_status"), 409)
                    self.assertEqual(sf2.get("error"), "idempotency_conflict")

                    # Cancel queued jobs before releasing GUARD.lock so nothing executes.
                    server.api_cancel_job(s1["job_id"])
                    server.api_cancel_job(sf1["job_id"])

    # ------------------------------------------------------------------
    # P1-3: Double-write failure (serial & concurrent) leaves 0 ghost active records & 0 false dedup
    # ------------------------------------------------------------------
    def test_r1_p1_03_double_write_failure_serial_and_concurrent_leaves_zero_ghost_active_or_dedup(self):
        server = _fresh_server("r1_p1_03")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            drive = root / "drive"
            work = root / "work"
            entered_persist = threading.Event()
            release_persist = threading.Event()
            call_count = {"n": 0}

            def slow_failing_writer(path, data):
                call_count["n"] += 1
                if call_count["n"] == 1:
                    entered_persist.set()
                    release_persist.wait(timeout=3.0)
                return False

            with (
                patch.object(server, "DRIVE_ROOT", drive),
                patch.object(server, "WORK_ROOT", work),
                patch.object(server, "atomic_write_json", side_effect=slow_failing_writer),
            ):
                res1: dict = {}
                res2: dict = {}

                def _sub1():
                    res1["data"] = json.loads(
                        server.api_submit_job("noop", "wolf_dw", json.dumps({"idempotency_key": "idem_dw"}))
                    )

                def _sub2():
                    self.assertTrue(entered_persist.wait(timeout=2.0))
                    res2["data"] = json.loads(
                        server.api_submit_job("noop", "wolf_dw", json.dumps({"idempotency_key": "idem_dw"}))
                    )

                t1 = threading.Thread(target=_sub1, daemon=True)
                t2 = threading.Thread(target=_sub2, daemon=True)
                t1.start()
                t2.start()
                self.assertTrue(entered_persist.wait(timeout=2.0))
                time.sleep(0.05)
                release_persist.set()
                t1.join(timeout=3.0)
                t2.join(timeout=3.0)

                self.assertEqual(res1["data"].get("error"), "persistence_failed")
                self.assertEqual(res2["data"].get("error"), "persistence_failed")
                self.assertFalse(res2["data"].get("deduplicated", False))
                self.assertEqual(json.loads(server.api_poll_job(res1["data"]["job_id"])).get("error"), "job_not_found")
                hb = json.loads(server.api_heartbeat())
                self.assertEqual(hb["active_job_count"], 0)
                self.assertEqual(hb["queued_job_count"], 0)

    # ------------------------------------------------------------------
    # P1-4: Truncated JSONL/UTF-8 tail + cold-start EIO unverified gate + concurrent rebuild no lost terminal
    # ------------------------------------------------------------------
    def test_r1_p1_04_jsonl_truncated_tail_utf8_startup_eio_and_concurrent_rebuild_no_lost_terminal(self):
        # Part A: Binary line-by-line JSONL survives truncated JSON & split multi-byte UTF-8 tail!
        server = _fresh_server("r1_p1_04_a")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            drive = root / "drive"
            work = root / "work"
            (drive / "runtime" / "jobs").mkdir(parents=True, exist_ok=True)
            valid_job = {
                "job_id": "mjob_valid_early",
                "job_type": "noop",
                "monster_id": "wolf_j",
                "attempt": 1,
                "seq": 3,
                "status": "completed",
                "stage": "noop",
                "idempotency_key": "idem_early_ok",
                "worker_boot_id": server.WORKER_BOOT_ID,
                "created_at": "2026-12-31T00:00:00+08:00",
                "updated_unix": time.time(),
            }
            (drive / "runtime" / "jobs" / "mjob_valid_early.json").write_text(json.dumps(valid_job), encoding="utf-8")
            delta_p = drive / "runtime" / "jobs_index.jsonl"
            good_line = json.dumps(
                {
                    "op": "upsert",
                    "job_id": "mjob_valid_early",
                    "comp_key": "noop::wolf_j::idem_early_ok",
                    "summary": valid_job,
                    "ts": time.time(),
                }
            ).encode("utf-8")
            # Append truncated JSON + truncated UTF-8 multi-byte Chinese character (first 2 bytes of '中' = b'\xe4\xb8')!
            delta_p.write_bytes(good_line + b"\n" + b'{"op":"upsert","job_id":"half' + b"\n" + b'{"detail":"\xe4\xb8')

            with patch.object(server, "DRIVE_ROOT", drive), patch.object(server, "WORK_ROOT", work):
                # Worker index store reads earlier valid record cleanly!
                self.assertEqual(
                    server._INDEX_STORE.lookup_idempotency("noop::wolf_j::idem_early_ok"), "mjob_valid_early"
                )
                # CLI read-only lookup also recovers earlier valid record!
                rec_cli, _ = self.client_mod._read_disk_job_by_idempotency(
                    "noop", "wolf_j", "idem_early_ok", drive_root=drive
                )
                self.assertIsNotNone(rec_cli)
                self.assertEqual(rec_cli["job_id"], "mjob_valid_early")

        # Part B: Startup single-job EIO blocks duplicate submission while EIO persists & deduplicates once readable!
        server_eio = _fresh_server("r1_p1_04_b")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            drive = root / "drive"
            work = root / "work"
            (drive / "runtime" / "jobs").mkdir(parents=True, exist_ok=True)
            fp = self.tp.compute_job_fingerprint("noop", "wolf_eio", {"x": 1})
            orig_job = {
                "job_id": "mjob_drive_only_eio",
                "job_type": "noop",
                "monster_id": "wolf_eio",
                "attempt": 1,
                "seq": 3,
                "status": "completed",
                "stage": "noop",
                "idempotency_key": "idem_eio_dup",
                **fp,
                "worker_boot_id": "boot_old_eio",
                "created_at": "2026-12-31T00:00:00+08:00",
                "updated_unix": time.time(),
            }
            target_p = drive / "runtime" / "jobs" / "mjob_drive_only_eio.json"
            target_p.write_text(json.dumps(orig_job), encoding="utf-8")

            orig_read = server_eio.read_json_detailed
            eio_mode = {"fail_on_second": True, "hits": 0, "always_fail": False}

            def flaky_read(path):
                if Path(path) == target_p:
                    eio_mode["hits"] += 1
                    if eio_mode["always_fail"] or (eio_mode["fail_on_second"] and eio_mode["hits"] == 2):
                        return {"path": str(path), "state": "unreadable", "data": None, "error": "EIO"}
                return orig_read(path)

            with (
                patch.object(server_eio, "DRIVE_ROOT", drive),
                patch.object(server_eio, "WORK_ROOT", work),
                patch.object(server_eio, "read_json_detailed", side_effect=flaky_read),
            ):
                summary = server_eio.reconcile_persisted_state_on_startup()
                self.assertIn("mjob_drive_only_eio", summary["unverified_read_jobs"])
                self.assertIsNone(summary["index_rebuilt"])

                # While EIO persists, manual submit with same key MUST be rejected (NOT create duplicate paid job)!
                eio_mode["fail_on_second"] = False
                eio_mode["always_fail"] = True
                rej_eio = json.loads(
                    server_eio.api_submit_job(
                        "noop", "wolf_eio", json.dumps({"idempotency_key": "idem_eio_dup", "x": 1})
                    )
                )
                self.assertEqual(rej_eio.get("error"), "idempotency_index_unverified")

                # Once Drive becomes readable again, manual submit with same key rebuilds & deduplicates to original job!
                eio_mode["always_fail"] = False
                dup_ok = json.loads(
                    server_eio.api_submit_job(
                        "noop", "wolf_eio", json.dumps({"idempotency_key": "idem_eio_dup", "x": 1})
                    )
                )
                self.assertTrue(dup_ok.get("deduplicated"))
                self.assertEqual(dup_ok["job_id"], "mjob_drive_only_eio")

        # Part C: Concurrent rebuild_jobs_index() during running -> completed MUST NEVER regress completed back to running!
        server_rb = _fresh_server("r1_p1_04_c")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            drive = root / "drive"
            work = root / "work"
            with patch.object(server_rb, "DRIVE_ROOT", drive), patch.object(server_rb, "WORK_ROOT", work):
                # Persist Job 1 as running.
                j1 = {
                    "job_id": "mjob_rb_race",
                    "job_type": "noop",
                    "monster_id": "wolf_rb",
                    "attempt": 1,
                    "seq": 2,
                    "status": "running",
                    "stage": "noop",
                    "worker_boot_id": server_rb.WORKER_BOOT_ID,
                    "created_at": "2026-12-31T00:00:00+08:00",
                    "updated_unix": time.time(),
                }
                server_rb.ASYNC_JOBS["mjob_rb_race"] = dict(j1)
                server_rb._persist_job_record(j1)

                scan_done = threading.Event()
                allow_phase2 = threading.Event()
                orig_select = server_rb.select_authoritative_job_record

                def pause_after_scan(*args, **kwargs):
                    res = orig_select(*args, **kwargs)
                    scan_done.set()
                    allow_phase2.wait(timeout=3.0)
                    return res

                rb_out: dict = {}
                with patch.object(server_rb, "select_authoritative_job_record", side_effect=pause_after_scan):
                    t_rb = threading.Thread(
                        target=lambda: rb_out.__setitem__("res", server_rb.rebuild_jobs_index()), daemon=True
                    )
                    t_rb.start()
                    self.assertTrue(scan_done.wait(timeout=2.0))

                    # While rebuild is paused right after scanning j1=running, j1 completes!
                    j1_done = {
                        **j1,
                        "seq": 3,
                        "status": "completed",
                        "overall_pct": 100.0,
                        "updated_unix": time.time() + 1.0,
                    }
                    server_rb.ASYNC_JOBS["mjob_rb_race"] = dict(j1_done)
                    server_rb._persist_job_record(j1_done)
                    allow_phase2.set()
                    t_rb.join(timeout=3.0)

                final_idx = json.loads((work / "runtime" / "jobs_index.json").read_text(encoding="utf-8"))
                self.assertEqual(final_idx["jobs"]["mjob_rb_race"]["status"], "completed")
                self.assertNotIn("mjob_rb_race", final_idx.get("active_job_ids", []))

    # ------------------------------------------------------------------
    # P1-5: Lost response past 11+ newer jobs -> exact O(1) recovery; unmatched -> status unknown (never borrow other completed!)
    # ------------------------------------------------------------------
    def test_r1_p1_05_response_lost_past_11_newer_jobs_exact_recovery_and_unknown_never_borrows_other_completed(self):
        server = _fresh_server("r1_p1_05")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            drive = root / "drive"
            work = root / "work"
            drop_first = {"drop": True}
            hide_lookup_cap = {"hide": False}

            class ServerTransport:
                def __init__(self, *args, **kwargs):
                    pass

                def predict(self, *args, api_name):
                    if api_name == "/heartbeat":
                        hb = json.loads(server.api_heartbeat())
                        if hide_lookup_cap["hide"]:
                            hb["worker_capabilities"] = {
                                k: v
                                for k, v in (hb.get("worker_capabilities") or {}).items()
                                if k != "idempotency_readonly_lookup"
                            }
                        return json.dumps(hb)
                    if api_name == "/submit_job":
                        resp = server.api_submit_job(*args)
                        if drop_first["drop"]:
                            drop_first["drop"] = False
                            raise TimeoutError("lost response on job 0")
                        return resp
                    if api_name == "/poll_job":
                        return server.api_poll_job(*args)
                    if api_name == "/get_progress":
                        return server.api_get_progress(*args)
                    raise ValueError(api_name)

            with patch.object(server, "DRIVE_ROOT", drive), patch.object(server, "WORK_ROOT", work):
                cli = self.client_mod.MonsterClient(
                    {"url": "https://worker.gradio.live", "username": "monster", "token": "tok"},
                    root / "out_modern",
                    client_factory=ServerTransport,
                    file_handler=lambda f: f,
                )
                with self.assertRaises(TimeoutError):
                    cli.submit_job("noop", "wolf_11", {"n": 0}, idempotency_key="idem_original_0")

                # Wait for job 0 to finish, then submit & finish 11 MORE jobs for the same monster (pushing job 0 past recent 10!).
                time.sleep(0.08)
                other_jids: list[str] = []
                for k in range(1, 12):
                    sk = json.loads(
                        server.api_submit_job(
                            "noop", "wolf_11", json.dumps({"n": k, "idempotency_key": f"idem_other_{k}"})
                        )
                    )
                    other_jids.append(sk["job_id"])
                dl = time.time() + 5.0
                while time.time() < dl:
                    if all(json.loads(server.api_poll_job(j))["status"] == "completed" for j in other_jids):
                        break
                    time.sleep(0.02)

                intent_id = next(iter(json.loads(cli.intent_ledger_path.read_text(encoding="utf-8"))["intents"].keys()))

                # Part B FIRST (legacy Worker without idempotency_readonly_lookup & no Drive root):
                # Job 0 is outside recent 10 -> MUST report not_found_unconfirmed & job_status == "unknown" (NEVER "completed" from other11)!
                hide_lookup_cap["hide"] = True
                cli_old = self.client_mod.MonsterClient(
                    {"url": "https://worker.gradio.live", "username": "monster", "token": "tok"},
                    root / "out_old",
                    client_factory=ServerTransport,
                    file_handler=lambda f: f,
                    intent_ledger_path=cli.intent_ledger_path,
                )
                rep_unmatched = cli_old.resume_status(intent_id=intent_id, sleep_fn=lambda _: None)
                self.assertEqual(rep_unmatched["recovery_state"], "not_found_unconfirmed")
                self.assertIsNone(rep_unmatched["binding"]["job_id"])
                self.assertEqual(
                    rep_unmatched["job_status"],
                    "unknown",
                    "Unmatched intent MUST NOT borrow another job's completed status!",
                )
                self.assertIsNone(rep_unmatched["progress"])
                self.assertIsNotNone(rep_unmatched["worker_summary"])

                # Part A (modern Worker with idempotency_readonly_lookup): recovers exact Job 0 despite 11 newer jobs!
                hide_lookup_cap["hide"] = False
                rep_exact = cli.resume_status(intent_id=intent_id, sleep_fn=lambda _: None)
                self.assertEqual(rep_exact["recovery_state"], "recovered_after_response_loss")
                self.assertTrue(rep_exact["recovered_via_idempotency"])
                self.assertEqual(rep_exact["authoritative_job"]["idempotency_key"], "idem_original_0")
                self.assertNotIn(rep_exact["binding"]["job_id"], other_jids)
                self.assertEqual(rep_exact["auto_resubmit_count"], 0)

    # ------------------------------------------------------------------
    # P1-6: Online response-lost hijacking blocked + valid char_alias->wolf ok + offline drift detected
    # ------------------------------------------------------------------
    def test_r1_p1_06_mapping_drift_online_response_lost_namespace_alias_and_offline_drift(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            drive = root / "drive"
            ledger_p = root / "state" / "intents.json"
            cap_p = root / "state" / "caps.json"
            fp = self.tp.compute_job_fingerprint("noop", "wolf", {"k": 1})

            class HijackTransport:
                def __init__(self, *args, **kwargs):
                    pass

                def predict(self, *args, api_name):
                    if api_name == "/heartbeat":
                        return json.dumps(
                            {
                                "protocol_version": 1,
                                "status": "READY",
                                "worker_boot_id": "boot_p1_6",
                                "worker_capabilities": {"persistent_jobs": True, "readonly_job_query": True},
                            }
                        )
                    if api_name == "/poll_job":
                        raw_q = args[0]
                        jid = json.loads(raw_q)["job_id"] if str(raw_q).startswith("{") else str(raw_q)
                        if jid == "mjob_other_10":
                            return json.dumps(
                                {
                                    "job_id": "mjob_other_10",
                                    "job_type": "noop",
                                    "monster_id": "wolf",
                                    "status": "completed",
                                    "stage": "noop",
                                    "idempotency_key": "other10",
                                    **fp,
                                    "worker_boot_id": "boot_p1_6",
                                }
                            )
                        if jid == "mjob_alias_ok":
                            return json.dumps(
                                {
                                    "job_id": "mjob_alias_ok",
                                    "job_type": "noop",
                                    "monster_id": "wolf",
                                    "status": "completed",
                                    "stage": "noop",
                                    "idempotency_key": "idem_alias_ok",
                                    **fp,
                                    "worker_boot_id": "boot_p1_6",
                                }
                            )
                    if api_name == "/get_progress":
                        return json.dumps(
                            {"monster_id": "wolf", "job_id": args[1], "status": "completed", "stage": "noop"}
                        )
                    raise ValueError(api_name)

            cli = self.client_mod.MonsterClient(
                {"url": "https://worker.gradio.live", "username": "monster", "token": "tok"},
                root / "out",
                client_factory=HijackTransport,
                file_handler=lambda f: f,
                intent_ledger_path=ledger_p,
                capability_cache_path=cap_p,
            )

            # 1. Response-lost intent (original) paired with another job_id (other10) of same monster & params -> MUST block!
            lost_in = cli._intent_ledger.record_pre_submit(
                job_type="noop",
                monster_id="wolf",
                character_id="char_alias",
                idempotency_key="original",
                fingerprint=fp,
                expected_boot_id="boot_p1_6",
                registry_ref={"endpoint_host": "worker.gradio.live"},
                project_id="proj_6",
            )
            cli._intent_ledger.record_submit_error(lost_in["intent_id"], TimeoutError("lost"))
            before_text = ledger_p.read_text(encoding="utf-8")

            rep_hijack = cli.resume_status(
                intent_id=lost_in["intent_id"], job_id="mjob_other_10", sleep_fn=lambda _: None
            )
            self.assertTrue(rep_hijack["mapping_drift"])
            self.assertEqual(rep_hijack["recovery_state"], "mapping_drift_blocked")
            self.assertIsNone(rep_hijack["binding"]["job_id"])
            self.assertTrue(any("intent_idempotency_key_drift" in d for d in rep_hijack["drift_details"]))
            self.assertEqual(
                ledger_p.read_text(encoding="utf-8"), before_text, "Original intent MUST remain untouched!"
            )

            # 2. Legitimate workbench character_id="char_alias" mapped to Worker monster_id="wolf" -> NO false drift!
            ok_in = cli._intent_ledger.record_pre_submit(
                job_type="noop",
                monster_id="wolf",
                character_id="char_alias",
                idempotency_key="idem_alias_ok",
                fingerprint=fp,
                expected_boot_id="boot_p1_6",
                registry_ref={"endpoint_host": "worker.gradio.live"},
                project_id="proj_alias",
            )
            cli._intent_ledger.record_submit_response(
                ok_in["intent_id"],
                {"job_id": "mjob_alias_ok", "status": "completed", "worker_boot_id": "boot_p1_6"},
                live_boot_id="boot_p1_6",
            )
            rep_alias = cli.resume_status(character_id="char_alias", project_id="proj_alias", sleep_fn=lambda _: None)
            self.assertFalse(
                rep_alias["mapping_drift"],
                f"Valid char_alias->wolf falsely flagged drift: {rep_alias['drift_details']}",
            )
            self.assertEqual(rep_alias["recovery_state"], "tracked_terminal")

            # 3. Offline query with conflicting monster_id="other" against a "wolf" disk job -> MUST report mapping_drift=True!
            (drive / "runtime" / "jobs").mkdir(parents=True, exist_ok=True)
            (drive / "runtime" / "jobs" / "mjob_alias_ok.json").write_text(
                json.dumps(
                    {
                        "job_id": "mjob_alias_ok",
                        "job_type": "noop",
                        "monster_id": "wolf",
                        "attempt": 1,
                        "seq": 3,
                        "status": "completed",
                        "stage": "noop",
                        "idempotency_key": "idem_alias_ok",
                        **fp,
                        "worker_boot_id": "boot_p1_6",
                        "created_at": "2026-12-31T00:00:00+08:00",
                        "updated_unix": time.time(),
                    }
                ),
                encoding="utf-8",
            )

            class OfflineTransport:
                def __init__(self, *args, **kwargs):
                    raise ConnectionError("offline")

            reg_p = root / "reg.json"
            reg_p.write_text(
                json.dumps({"url": "https://worker.gradio.live", "username": "monster", "token": "tok"}),
                encoding="utf-8",
            )
            rep_off_drift = self.client_mod.MonsterClient.resume_from_registry(
                reg_p,
                root / "out_off",
                intent_ledger_path=ledger_p,
                capability_cache_path=cap_p,
                client_factory=OfflineTransport,
                file_handler=lambda f: f,
                job_id="mjob_alias_ok",
                monster_id_filter="other",
                drive_root=str(drive),
                max_retries=0,
                sleep_fn=lambda _: None,
            )
            self.assertTrue(rep_off_drift["mapping_drift"])
            self.assertEqual(rep_off_drift["recovery_state"], "mapping_drift_blocked")
            self.assertTrue(any("monster_id_drift" in d for d in rep_off_drift["drift_details"]))

    # ------------------------------------------------------------------
    # P1-7: Legacy Worker with /get_progress, without strict_scope_intersection, missing /poll_job -> <=1 then 0 probes
    # ------------------------------------------------------------------
    def test_r1_p1_07_legacy_worker_missing_only_poll_job_nested_zero_second_probe(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ledger_p = root / "state" / "intents.json"
            cap_p = root / "state" / "caps.json"
            poll_probes = {"n": 0}

            class PartialLegacyTransport:
                def __init__(self, *args, **kwargs):
                    pass

                def predict(self, *args, api_name):
                    if api_name == "/heartbeat":
                        return json.dumps(
                            {
                                "protocol_version": 1,
                                "status": "READY",
                                "worker_boot_id": "boot_partial_legacy",
                                "worker_capabilities": {"job_progress_query": True},
                            }
                        )
                    if api_name == "/poll_job":
                        poll_probes["n"] += 1
                        raise ValueError("Cannot find a function with `api_name`: /poll_job.")
                    if api_name == "/get_progress":
                        return json.dumps(
                            {
                                "monster_id": "wolf_leg",
                                "job_id": args[1],
                                "job_type": "reexam_only",
                                "status": "running",
                                "stage": "reexam_inference",
                                "overall_pct": 50.0,
                            }
                        )
                    raise ValueError(api_name)

            # Part A: In read-only resume_status against a legacy Worker lacking readonly_job_query,
            # client MUST NOT fall back to side-effecting plain /poll_job (0 probes on both queries)!
            cli1 = self.client_mod.MonsterClient(
                {"url": "https://legacy.gradio.live", "username": "monster", "token": "tok"},
                root / "out1",
                client_factory=PartialLegacyTransport,
                file_handler=lambda f: f,
                intent_ledger_path=ledger_p,
                capability_cache_path=cap_p,
            )
            cli1.resume_status(monster_id_filter="wolf_leg", job_id="mjob_leg_1", sleep_fn=lambda _: None)
            self.assertEqual(
                poll_probes["n"], 0, f"Expected 0 /poll_job probes without readonly_job_query, got {poll_probes['n']}"
            )

            cli2 = self.client_mod.MonsterClient(
                {"url": "https://legacy.gradio.live", "username": "monster", "token": "tok"},
                root / "out2",
                client_factory=PartialLegacyTransport,
                file_handler=lambda f: f,
                intent_ledger_path=ledger_p,
                capability_cache_path=cap_p,
            )
            r2 = cli2.resume_status(monster_id_filter="wolf_leg", job_id="mjob_leg_1", sleep_fn=lambda _: None)
            self.assertEqual(poll_probes["n"], 0)
            self.assertTrue(r2["capability_cache_hit"])

            # Part B: Explicit get_progress (nested _harden_remote_progress_response calling poll_job)
            # probes missing /poll_job at most ONCE on 1st client and strictly 0 extra times on 2nd brand-new client!
            cli1.get_progress("wolf_leg", job_id="mjob_leg_1")
            self.assertEqual(
                poll_probes["n"],
                1,
                f"Expected <=1 /poll_job probe on first explicit get_progress, got {poll_probes['n']}",
            )

            cli3 = self.client_mod.MonsterClient(
                {"url": "https://legacy.gradio.live", "username": "monster", "token": "tok"},
                root / "out3",
                client_factory=PartialLegacyTransport,
                file_handler=lambda f: f,
                intent_ledger_path=ledger_p,
                capability_cache_path=cap_p,
            )
            cli3.get_progress("wolf_leg", job_id="mjob_leg_1")
            self.assertEqual(
                poll_probes["n"], 1, f"Expected 0 extra /poll_job probes on 2nd client, got {poll_probes['n'] - 1}"
            )
            r3 = cli3.resume_status(monster_id_filter="wolf_leg", job_id="mjob_leg_1", sleep_fn=lambda _: None)
            self.assertTrue(r3["capability_cache_hit"])
            self.assertIn("/poll_job", r3["cached_missing_endpoints"])

    # ------------------------------------------------------------------
    # Polish: queue_state alignment + real failing transport through CLI resume & unfiltered status
    # ------------------------------------------------------------------
    def test_r1_polish_queue_state_alignment_and_real_failing_transport_cli_status_resume(self):
        server = _fresh_server("r1_polish")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            drive = root / "drive"
            work = root / "work"
            with patch.object(server, "DRIVE_ROOT", drive), patch.object(server, "WORK_ROOT", work):
                sub = json.loads(server.api_submit_job("noop", "wolf_p", "{}"))
                pol = json.loads(server.api_poll_job(sub["job_id"]))
                hb = json.loads(server.api_heartbeat())
                gp = json.loads(server.api_get_progress("wolf_p", sub["job_id"]))
                self.assertIn("queue_state", sub)
                self.assertIn("queue_state", pol)
                self.assertIn("queue_state", hb)
                self.assertIn("queue_state", gp)
                self.assertIsInstance(gp["queue_state"], dict)

            # Drive BOTH CLI `resume` and unfiltered CLI `status` through a REAL failing transport (no mocking backoff!)
            reg_p = root / "reg.json"
            reg_p.write_text(
                json.dumps({"url": "https://offline.gradio.live", "username": "monster", "token": "tok"}),
                encoding="utf-8",
            )
            connect_attempts = {"n": 0}

            class RealFailingGradioClient:
                def __init__(self, *args, **kwargs):
                    connect_attempts["n"] += 1
                    raise ConnectionError("real simulated network down")

            fake_gradio = type(sys)("gradio_client")
            fake_gradio.Client = RealFailingGradioClient  # type: ignore[attr-defined]
            fake_gradio.handle_file = lambda p: p  # type: ignore[attr-defined]

            with patch.dict(sys.modules, {"gradio_client": fake_gradio}):
                # 1. CLI `resume --max-retries 2` -> real 3 attempts (1 + 2 retries), real graded backoff!
                buf_res = io.StringIO()
                with redirect_stdout(buf_res):
                    rc_res = self.client_mod.main(
                        [
                            "--registry",
                            str(reg_p),
                            "--output",
                            str(root / "cli_out"),
                            "resume",
                            "--max-retries",
                            "2",
                            "--backoff-base",
                            "0.005",
                        ]
                    )
                self.assertEqual(rc_res, 0)
                out_res = json.loads(buf_res.getvalue())
                self.assertEqual(connect_attempts["n"], 3)
                self.assertEqual(out_res["retry_summary"]["attempts"], 3)
                self.assertEqual(out_res["retry_summary"]["backoff_delays_sec"], [0.005, 0.01])
                self.assertEqual(out_res["recovery_state"], "worker_unreachable")
                self.assertEqual(out_res["auto_resubmit_count"], 0)

                # 2. Unfiltered CLI `status --max-retries 1` -> degrades cleanly offline with legacy top-level `status`!
                connect_attempts["n"] = 0
                buf_st = io.StringIO()
                with redirect_stdout(buf_st):
                    rc_st = self.client_mod.main(
                        [
                            "--registry",
                            str(reg_p),
                            "--output",
                            str(root / "cli_out"),
                            "status",
                            "--max-retries",
                            "1",
                            "--backoff-base",
                            "0.005",
                        ]
                    )
                self.assertEqual(rc_st, 0)
                out_st = json.loads(buf_st.getvalue())
                self.assertEqual(connect_attempts["n"], 2)
                self.assertEqual(out_st["status"], "OFFLINE")
                self.assertTrue(out_st["read_only"])
                self.assertEqual(out_st["auto_resubmit_count"], 0)
                self.assertEqual(out_st["recovery_state"], "worker_unreachable")
                self.assertEqual(out_st["retry_summary"]["attempts"], 2)


class Stage3Round2ReviewRegressions(unittest.TestCase):
    """Automated I/O-barrier regressions closing all 3 Round 2 blockers + get_progress queue_state alignment."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.client_mod = _load_module("stage3_r2_monster_client", INTEGRATION_DIR / "monster_client.py")

    @staticmethod
    def _wait_until(pred, timeout: float = 4.0) -> bool:
        dl = time.time() + timeout
        while time.time() < dl:
            if pred():
                return True
            time.sleep(0.005)
        return False

    # ------------------------------------------------------------------
    # R2 Blocker 1a (P0-1): Takeover mid-start-persist after Drive job write MUST block Drive index/active writes
    # ------------------------------------------------------------------
    def test_r2_p0_01a_mid_start_persist_takeover_blocks_drive_index_and_active_writes(self):
        import types

        server = _fresh_server("r2_p0_01a")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            drive = root / "drive"
            work = root / "work"
            calls: list[str] = []
            takeover_ev = threading.Event()
            resume_ev = threading.Event()
            post_takeover_drive_writes: list[str] = []

            orig_write = server.atomic_write_json
            orig_append = server._append_jsonl_line

            def barrier_write(path, data):
                p = Path(path)
                if takeover_ev.is_set() and drive.resolve() in p.resolve().parents:
                    post_takeover_drive_writes.append(p.name)
                ok = orig_write(p, data)
                if (
                    drive.resolve() in p.resolve().parents
                    and p.parent.name == "jobs"
                    and data.get("status") == "running"
                ):
                    takeover_ev.set()
                    assert resume_ev.wait(timeout=4.0)
                return ok

            def barrier_append(path, data):
                p = Path(path)
                if takeover_ev.is_set() and drive.resolve() in p.resolve().parents:
                    post_takeover_drive_writes.append(p.name)
                return orig_append(p, data)

            fake_pr = types.SimpleNamespace(
                DRIVE_ROOT=drive,
                WORK_ROOT=work,
                reexam_existing_monster=lambda mid, **kw: calls.append(mid) or {},
            )

            with (
                patch.object(server, "DRIVE_ROOT", drive),
                patch.object(server, "WORK_ROOT", work),
                patch.object(server, "atomic_write_json", side_effect=barrier_write),
                patch.object(server, "_append_jsonl_line", side_effect=barrier_append),
                patch.dict(sys.modules, {"pipeline_runner": fake_pr}),
            ):
                sub = json.loads(server.api_submit_job("reexam_only", "wolf_mid", "{}"))
                self.assertTrue(takeover_ev.wait(timeout=3.0))
                # External unexpired boot takes over while start_persist is paused right after job file write.
                orig_write(
                    server._get_registry_path(),
                    {
                        "status": "ONLINE",
                        "worker_boot_id": "boot_r2_winner",
                        "lease_expires_unix": time.time() + 1000.0,
                    },
                )
                hb = json.loads(server.api_heartbeat())
                self.assertFalse(hb["exclusive_boot"])
                resume_ev.set()
                self.assertTrue(
                    self._wait_until(lambda: server.ASYNC_JOBS[sub["job_id"]]["status"] in server.TERMINAL_STATUSES)
                )
                time.sleep(0.05)

                self.assertEqual(calls, [], f"Pipeline must not execute after mid-persist takeover: {calls}")
                self.assertEqual(
                    post_takeover_drive_writes,
                    [],
                    f"No Drive index/active writes permitted after takeover: {post_takeover_drive_writes}",
                )
                self.assertEqual(server.ASYNC_JOBS[sub["job_id"]].get("failure_code"), "boot_ownership_lost")

    # ------------------------------------------------------------------
    # R2 Blocker 1b (P0-1): Takeover during train_monster_probe ComfyUI /free MUST block meta overwrite & Popen
    # ------------------------------------------------------------------
    def test_r2_p0_01b_train_prep_takeover_during_comfy_free_blocks_meta_overwrite_and_popen(self):
        server = _fresh_server("r2_p0_01b")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            drive = root / "drive"
            work = root / "work"
            popen_calls: list[tuple[str, bool]] = []
            blocked_in_free = threading.Event()
            resume_free = threading.Event()

            def delayed_free(req, **kw):
                assert req.full_url.endswith("/free")
                blocked_in_free.set()
                resume_free.wait(timeout=4.0)
                return io.BytesIO(b"{}")

            def intercept_popen(cmd, **kw):
                mode = cmd[cmd.index("--mode") + 1] if "--mode" in cmd else "unknown"
                popen_calls.append((mode, bool(server.GUARD.exclusive_boot)))
                raise RuntimeError("intercepted unexpected Popen after lease loss")

            with (
                patch.object(server, "DRIVE_ROOT", drive),
                patch.object(server, "WORK_ROOT", work),
                patch.object(server.urllib.request, "urlopen", side_effect=delayed_free),
                patch.object(server.subprocess, "Popen", side_effect=intercept_popen),
                patch.object(server, "resolve_bpy_python", return_value="stub_bpy_py"),
                patch.dict(sys.modules, {"torch": None}),
            ):
                sub = json.loads(
                    server.api_submit_job(
                        "train_monster_probe",
                        "wolf_train_r2",
                        json.dumps({"custom_meta_json": '{"owner":"old"}'}),
                    )
                )
                self.assertTrue(blocked_in_free.wait(timeout=3.0))
                # External boot takes over & writes authoritative studio_rig_meta.json while old boot blocks in /free.
                server.atomic_write_json(
                    server._get_registry_path(),
                    {
                        "status": "ONLINE",
                        "worker_boot_id": "boot_new_train",
                        "lease_expires_unix": time.time() + 1000.0,
                    },
                )
                hb = json.loads(server.api_heartbeat())
                self.assertFalse(hb["exclusive_boot"])
                meta_path = drive / "monsters" / "wolf_train_r2" / "studio_rig_meta.json"
                server.atomic_write_json(meta_path, {"owner": "new"})

                resume_free.set()
                self.assertTrue(
                    self._wait_until(lambda: server.ASYNC_JOBS[sub["job_id"]]["status"] in server.TERMINAL_STATUSES)
                )

                self.assertEqual(json.loads(meta_path.read_text(encoding="utf-8")), {"owner": "new"})
                self.assertEqual(popen_calls, [], f"render_3000 Popen must NOT run after takeover: {popen_calls}")
                self.assertEqual(server.ASYNC_JOBS[sub["job_id"]].get("failure_code"), "boot_ownership_lost")

    # ------------------------------------------------------------------
    # R2 Blocker 2a (P0-2): readonly_poll / resume_status during cancel persist MUST NOT clear external GPU hold
    # ------------------------------------------------------------------
    def test_r2_p0_02a_cancel_persist_window_readonly_poll_and_resume_preserve_external_gpu_hold(self):
        import types

        for sync_mode in (False, True):
            for query_via_client in (False, True):
                server = _fresh_server(f"r2_p0_02a_{sync_mode}_{query_via_client}")
                with tempfile.TemporaryDirectory() as tmp:
                    root = Path(tmp)
                    drive = root / "drive"
                    work = root / "work"
                    started = threading.Event()
                    second_started = threading.Event()
                    release_second = threading.Event()
                    mid_write = threading.Event()
                    resume_write = threading.Event()
                    prompt_vanished = threading.Event()
                    comfy_posts: list[str] = []
                    reexam_runs: list[tuple[str, bool]] = []
                    sync_errs: list[str] = []

                    def fake_cmd(*a, cancel_ctx=None, **kw):
                        server.atomic_write_json(
                            server._comfy_prompt_registry_path(cancel_ctx.job_id),
                            {"prompts": [{"prompt_id": "P_R2", "status": "submitted"}]},
                        )
                        started.set()
                        self._wait_until(cancel_ctx.is_cancelled, timeout=4.0)
                        cancel_ctx.check_cancelled()

                    def fake_reexam(mid, **kw):
                        reexam_runs.append((mid, prompt_vanished.is_set()))
                        second_started.set()
                        assert release_second.wait(timeout=5.0)
                        return {"verification_complete": True}

                    def fake_urlopen(url, **kw):
                        if not isinstance(url, str):
                            comfy_posts.append(url.full_url.split("/")[-1])
                            return io.BytesIO(b"{}")
                        running = [] if prompt_vanished.is_set() else [[1, "P_R2", {}, {}]]
                        return io.BytesIO(json.dumps({"queue_running": running, "queue_pending": []}).encode("utf-8"))

                    orig_write = server.atomic_write_json
                    orig_prog = server.write_task_progress

                    def pause_async_job_write(path, data):
                        p = Path(path)
                        if (
                            not sync_mode
                            and data.get("cancel_ack") == "cancel_unverified_external_service"
                            and p.parent.name == "jobs"
                        ):
                            mid_write.set()
                            assert resume_write.wait(timeout=4.0)
                        return orig_write(p, data)

                    def pause_sync_progress(**kw):
                        if sync_mode and kw.get("status") == "cancelling" and kw.get("eta_str") == "取消未确认":
                            mid_write.set()
                            assert resume_write.wait(timeout=4.0)
                        return orig_prog(**kw)

                    fake_pr = types.SimpleNamespace(
                        DRIVE_ROOT=drive, WORK_ROOT=work, reexam_existing_monster=fake_reexam
                    )

                    class InProcessTransport:
                        def __init__(self, *a, **k):
                            pass

                        def predict(self, *args, api_name):
                            return getattr(server, "api_" + api_name[1:])(*args)

                    with (
                        patch.object(server, "DRIVE_ROOT", drive),
                        patch.object(server, "WORK_ROOT", work),
                        patch.object(server, "_run_managed_subprocess", side_effect=fake_cmd),
                        patch.object(server.urllib.request, "urlopen", side_effect=fake_urlopen),
                        patch.object(server, "atomic_write_json", side_effect=pause_async_job_write),
                        patch.object(server, "write_task_progress", side_effect=pause_sync_progress),
                        patch.dict(sys.modules, {"pipeline_runner": fake_pr}),
                    ):
                        try:
                            if sync_mode:

                                def _run_sync():
                                    try:
                                        server.api_generate_actions_batch("wolf_sync", "idle:loop")
                                    except Exception as exc:
                                        sync_errs.append(type(exc).__name__)

                                t_sync = threading.Thread(target=_run_sync, daemon=True)
                                t_sync.start()
                                self.assertTrue(started.wait(timeout=3.0), f"sync failed early: {sync_errs}")
                                first_jid = next(iter(server.ASYNC_JOBS))
                            else:
                                first_jid = json.loads(
                                    server.api_submit_job(
                                        "generate_actions_batch", "wolf_async", json.dumps({"actions_csv": "idle:loop"})
                                    )
                                )["job_id"]
                                self.assertTrue(started.wait(timeout=3.0))

                            queued_b = json.loads(server.api_submit_job("reexam_only", "wolf_next", "{}"))
                            queued_c = json.loads(server.api_submit_job("reexam_only", "wolf_revoke", "{}"))

                            server.api_cancel_job(first_jid)
                            self.assertTrue(mid_write.wait(timeout=3.0))

                            holds_before = list(server.SCHEDULER._external_gpu_hold_jobs)
                            self.assertEqual(len(holds_before), 1)
                            if query_via_client:
                                cli = self.client_mod.MonsterClient(
                                    {"url": "https://unit.invalid", "username": "u", "token": "t"},
                                    root / "cli_out",
                                    client_factory=InProcessTransport,
                                    file_handler=lambda f: f,
                                )
                                res_mid = cli.resume_status(job_id=queued_b["job_id"], sleep_fn=lambda _: None)
                                self.assertTrue(res_mid["read_only"])
                            else:
                                json.loads(
                                    server.api_poll_job(
                                        json.dumps({"mode": "readonly_poll", "job_id": queued_b["job_id"]})
                                    )
                                )
                            holds_after = list(server.SCHEDULER._external_gpu_hold_jobs)
                            self.assertEqual(
                                holds_after,
                                holds_before,
                                "Read-only query MUST NOT clear unverified external GPU hold!",
                            )

                            resume_write.set()
                            self.assertTrue(
                                self._wait_until(
                                    lambda: (
                                        server.ASYNC_JOBS[first_jid].get("cancel_ack")
                                        == "cancel_unverified_external_service"
                                    )
                                )
                            )
                            # Queued reexam MUST NOT enter pipeline while ComfyUI prompt is still active!
                            self.assertFalse(
                                second_started.wait(timeout=0.35),
                                "Next GPU job started while ComfyUI prompt still active!",
                            )
                            hb = json.loads(server.api_heartbeat())
                            self.assertEqual(hb["running_job_count"], 1)
                            # Queued item remains immediately revocable while external hold is active.
                            rev = json.loads(server.api_cancel_job(queued_c["job_id"]))
                            self.assertEqual(rev["status"], "cancelled")

                            # Once ComfyUI prompt vanishes, queued_b runs exactly once with vanished=True.
                            prompt_vanished.set()
                            self.assertTrue(second_started.wait(timeout=3.0))
                            release_second.set()
                            self.assertTrue(
                                self._wait_until(
                                    lambda: server.ASYNC_JOBS[queued_b["job_id"]]["status"] in server.TERMINAL_STATUSES
                                )
                            )
                            self.assertEqual(reexam_runs, [("wolf_next", True)])
                        finally:
                            resume_write.set()
                            prompt_vanished.set()
                            release_second.set()

    # ------------------------------------------------------------------
    # R2 Blocker 2b (P0-2): Legacy Worker lacking readonly_job_query -> resume_status NEVER calls /poll_job or /interrupt
    # ------------------------------------------------------------------
    def test_r2_p0_02b_legacy_worker_without_readonly_job_query_resume_never_calls_poll_or_interrupt(self):
        server = _fresh_server("r2_p0_02b")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            drive = root / "drive"
            work = root / "work"
            comfy_posts: list[str] = []
            poll_calls = {"n": 0}

            def fake_urlopen(url, **kw):
                if not isinstance(url, str):
                    comfy_posts.append(url.full_url.split("/")[-1])
                    return io.BytesIO(b"{}")
                running = [[1, "P_LEG", {}, {}]] if not comfy_posts else []
                return io.BytesIO(json.dumps({"queue_running": running, "queue_pending": []}).encode("utf-8"))

            legacy_caps = {k: v for k, v in server.WORKER_CAPABILITIES.items() if k != "readonly_job_query"}

            with (
                patch.object(server, "DRIVE_ROOT", drive),
                patch.object(server, "WORK_ROOT", work),
                patch.object(server, "WORKER_CAPABILITIES", legacy_caps),
                patch.object(server.urllib.request, "urlopen", side_effect=fake_urlopen),
            ):
                server.ASYNC_JOBS["mjob_leg_cancel"] = {
                    "job_id": "mjob_leg_cancel",
                    "monster_id": "wolf_leg",
                    "job_type": "generate_actions_batch",
                    "status": "cancelling",
                    "stage": "generating_actions",
                    "worker_boot_id": server.WORKER_BOOT_ID,
                    "cancel_ack": "cancel_unverified_external_service",
                    "cancel_requested": True,
                    "cancel_confirmed": False,
                }
                server.atomic_write_json(
                    server._comfy_prompt_registry_path("mjob_leg_cancel"),
                    {"prompts": [{"prompt_id": "P_LEG", "status": "submitted"}]},
                )

                class LegacyNoReadonlyTransport:
                    def __init__(self, *a, **k):
                        pass

                    def predict(self, *args, api_name):
                        if api_name == "/poll_job":
                            poll_calls["n"] += 1
                            return server.api_poll_job(*args)
                        return getattr(server, "api_" + api_name[1:])(*args)

                cli = self.client_mod.MonsterClient(
                    {"url": "https://legacy-r1.invalid", "username": "u", "token": "t"},
                    root / "out1",
                    client_factory=LegacyNoReadonlyTransport,
                    file_handler=lambda f: f,
                )
                rep = cli.resume_status(job_id="mjob_leg_cancel", sleep_fn=lambda _: None)
                self.assertTrue(rep["read_only"])
                self.assertEqual(rep["auto_resubmit_count"], 0)
                self.assertEqual(
                    poll_calls["n"], 0, "resume_status MUST NOT call plain /poll_job without readonly_job_query!"
                )
                self.assertEqual(
                    comfy_posts, [], "resume_status MUST NOT trigger ComfyUI POST /interrupt on legacy Worker!"
                )
                self.assertEqual(server.ASYNC_JOBS["mjob_leg_cancel"]["status"], "cancelling")

                # When neither heartbeat nor /get_progress nor Drive confirms the target job, status stays unknown!
                class BareLegacyTransport:
                    def __init__(self, *a, **k):
                        pass

                    def predict(self, *args, api_name):
                        if api_name == "/heartbeat":
                            return json.dumps(
                                {
                                    "protocol_version": 1,
                                    "status": "READY",
                                    "worker_boot_id": "boot_bare_legacy",
                                    "worker_capabilities": {"persistent_jobs": True},
                                }
                            )
                        if api_name == "/get_progress":
                            raise ValueError("Cannot find a function with `api_name`: /get_progress.")
                        if api_name == "/poll_job":
                            poll_calls["n"] += 1
                            raise AssertionError(
                                "Plain /poll_job must never be called by resume_status on bare legacy Worker!"
                            )
                        raise ValueError(api_name)

                cli_bare = self.client_mod.MonsterClient(
                    {"url": "https://bare-legacy.invalid", "username": "u", "token": "t"},
                    root / "out2",
                    client_factory=BareLegacyTransport,
                    file_handler=lambda f: f,
                )
                rep_bare = cli_bare.resume_status(job_id="mjob_unconfirmed", sleep_fn=lambda _: None)
                self.assertTrue(rep_bare["read_only"])
                self.assertEqual(rep_bare["job_status"], "unknown")
                self.assertEqual(poll_calls["n"], 0)

                # Explicit poll_job preserves Stage 1 re-verification compatibility!
                explicit = cli.poll_job("mjob_leg_cancel")
                self.assertEqual(poll_calls["n"], 1)
                self.assertEqual(explicit["status"], "cancelled")
                self.assertTrue(explicit["cancel_confirmed"])
                self.assertIn("interrupt", comfy_posts)

    # ------------------------------------------------------------------
    # R2 Blocker 3 (New P1): Ownership loss detected inside _ORDERED_PERSIST_LOCK MUST NOT deadlock
    # ------------------------------------------------------------------
    def test_r2_p1_01_ownership_loss_inside_ordered_persist_lock_no_deadlock_queued_and_running(self):
        import types

        for stage in ("queued", "running"):
            server = _fresh_server(f"r2_p1_01_{stage}")
            with tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                drive = root / "drive"
                work = root / "work"
                orig_write = server.atomic_write_json
                calls: list[str] = []
                flipped = threading.Event()
                submit_responses: list[dict] = []

                def flip_after_work_write(path, data):
                    p = Path(path)
                    ok = orig_write(p, data)
                    if (
                        work.resolve() in p.resolve().parents
                        and p.parent.name == "jobs"
                        and data.get("status") == stage
                        and data.get("monster_id") == "first"
                        and not flipped.is_set()
                    ):
                        orig_write(
                            server._get_registry_path(),
                            {
                                "status": "ONLINE",
                                "worker_boot_id": "boot_takeover_dl",
                                "lease_expires_unix": time.time() + 1000.0,
                            },
                        )
                        flipped.set()
                    return ok

                fake_pr = types.SimpleNamespace(
                    DRIVE_ROOT=drive,
                    WORK_ROOT=work,
                    reexam_existing_monster=lambda mid, **kw: calls.append(mid) or {},
                )

                with (
                    patch.object(server, "DRIVE_ROOT", drive),
                    patch.object(server, "WORK_ROOT", work),
                    patch.object(server, "atomic_write_json", side_effect=flip_after_work_write),
                    patch.dict(sys.modules, {"pipeline_runner": fake_pr}),
                ):
                    with server.GUARD.lock:
                        th = threading.Thread(
                            target=lambda: submit_responses.append(
                                json.loads(server.api_submit_job("reexam_only", "first", "{}"))
                            ),
                            daemon=True,
                        )
                        th.start()
                        if stage == "running":
                            th.join(timeout=2.0)
                            self.assertFalse(th.is_alive(), "First submit should return before running stage")
                            json.loads(server.api_submit_job("reexam_only", "second", "{}"))

                    self.assertTrue(flipped.wait(timeout=3.0), f"Takeover barrier did not trigger for stage={stage}")
                    th.join(timeout=3.0)
                    self.assertFalse(th.is_alive(), f"/submit_job deadlocked in stage={stage}!")
                    self.assertTrue(submit_responses, f"/submit_job did not return a response in stage={stage}!")
                    self.assertTrue(
                        self._wait_until(lambda: not server._ORDERED_PERSIST_LOCK.locked(), timeout=3.0),
                        f"_ORDERED_PERSIST_LOCK stayed locked (deadlock) in stage={stage}!",
                    )
                    if stage == "running":
                        self.assertTrue(
                            self._wait_until(
                                lambda: all(r.get("status") == "failed" for r in server.ASYNC_JOBS.values()),
                                timeout=3.0,
                            ),
                            f"Running/queued records did not finish fencing cleanly: {[(r.get('monster_id'), r.get('status')) for r in server.ASYNC_JOBS.values()]}",
                        )
                        self.assertEqual(
                            sorted((r.get("monster_id"), r.get("failure_code")) for r in server.ASYNC_JOBS.values()),
                            [("first", "boot_ownership_lost"), ("second", "boot_ownership_lost")],
                        )
                    else:
                        self.assertEqual(submit_responses[0].get("error"), "worker_non_exclusive_read_only")
                        self.assertEqual(len(server.ASYNC_JOBS), 0)

                    self.assertFalse(server.GUARD.exclusive_boot)
                    self.assertEqual(calls, [], f"Pipeline executed despite takeover in stage={stage}: {calls}")

    # ------------------------------------------------------------------
    # R2 Protocol Alignment: submit / poll / heartbeat / get_progress ALL return consistent queue_state
    # ------------------------------------------------------------------
    def test_r2_protocol_all_four_endpoints_return_queue_state(self):
        server = _fresh_server("r2_proto_qstate")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            drive = root / "drive"
            work = root / "work"
            with patch.object(server, "DRIVE_ROOT", drive), patch.object(server, "WORK_ROOT", work):
                with server.GUARD.lock:
                    a = json.loads(server.api_submit_job("reexam_only", "first_q", "{}"))
                    self.assertTrue(
                        self._wait_until(lambda: server.SCHEDULER.queue_state()["gpu_running_job_id"] == a["job_id"])
                    )
                    b = json.loads(server.api_submit_job("reexam_only", "second_q", "{}"))
                    pol = json.loads(server.api_poll_job(b["job_id"]))
                    hb = json.loads(server.api_heartbeat())
                    gp = json.loads(server.api_get_progress("second_q", b["job_id"]))

                    for name, resp in (("submit", b), ("poll", pol), ("heartbeat", hb), ("get_progress", gp)):
                        qs = resp.get("queue_state")
                        self.assertIsInstance(qs, dict, f"{name} response missing queue_state dict")
                        self.assertEqual(qs.get("gpu_concurrency_limit"), 1)
                        self.assertEqual(qs.get("queue_depth"), 1)
                        self.assertIn("max_queue_size", qs)
                        self.assertEqual(qs.get("gpu_running_job_id"), a["job_id"])

                    # Legacy queue_position & depth fields preserved alongside queue_state!
                    self.assertEqual(b.get("queue_position"), 1)
                    self.assertEqual(pol.get("queue_position"), 1)
                    self.assertEqual(gp.get("queue_position"), 1)
                    self.assertEqual(gp.get("queue_depth"), 1)
                    self.assertIsNotNone(gp.get("max_queue_size"))

                    for jid in (b["job_id"], a["job_id"]):
                        server.api_cancel_job(jid)

    # ------------------------------------------------------------------
    # R3 AB-BA Lock-Order Fix: Concurrent heartbeat + GPU scheduler takeover with queued second job MUST NOT deadlock
    # ------------------------------------------------------------------
    def test_r3_concurrent_heartbeat_and_scheduler_takeover_no_abba_deadlock(self):
        import traceback
        import types

        server = _fresh_server("r3_abba_handover")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            drive = root / "drive"
            work = root / "work"
            written = threading.Event()
            waiting = threading.Event()
            go = threading.Event()
            hb_responses: list[dict] = []
            pipeline_calls: list[str] = []
            post_takeover_drive_writes: list[str] = []
            takeover_done = threading.Event()

            orig_write = server.atomic_write_json
            orig_append = server._append_jsonl_line
            orig_read = server.read_json_detailed

            def barrier_write(path, data):
                p = Path(path)
                if takeover_done.is_set() and drive.resolve() in p.resolve().parents:
                    post_takeover_drive_writes.append(p.name)
                ok = orig_write(p, data)
                if (
                    drive.resolve() in p.resolve().parents
                    and p.parent.name == "jobs"
                    and data.get("status") == "running"
                    and data.get("monster_id") == "first"
                ):
                    written.set()
                return ok

            def barrier_append(path, data):
                p = Path(path)
                if takeover_done.is_set() and drive.resolve() in p.resolve().parents:
                    post_takeover_drive_writes.append(p.name)
                return orig_append(p, data)

            def barrier_read(path, *a, **kw):
                if (
                    written.is_set()
                    and Path(path) == server._get_registry_path()
                    and threading.current_thread() is server.SCHEDULER._gpu_thread
                    and not waiting.is_set()
                ):
                    waiting.set()
                    assert go.wait(timeout=5.0)
                return orig_read(path, *a, **kw)

            def stack_top(th: threading.Thread) -> str:
                frame = sys._current_frames().get(th.ident)
                if not frame:
                    return ""
                st = traceback.extract_stack(frame)
                return st[-1].name if st else ""

            fake_pr = types.SimpleNamespace(
                DRIVE_ROOT=drive,
                WORK_ROOT=work,
                reexam_existing_monster=lambda mid, **kw: pipeline_calls.append(mid) or {},
            )

            with (
                patch.object(server, "DRIVE_ROOT", drive),
                patch.object(server, "WORK_ROOT", work),
                patch.object(server, "atomic_write_json", side_effect=barrier_write),
                patch.object(server, "_append_jsonl_line", side_effect=barrier_append),
                patch.object(server, "read_json_detailed", side_effect=barrier_read),
                patch.dict(sys.modules, {"pipeline_runner": fake_pr}),
            ):
                try:
                    with server.GUARD.lock:
                        a = json.loads(server.api_submit_job("reexam_only", "first", "{}"))
                        self.assertTrue(
                            self._wait_until(
                                lambda: server.SCHEDULER.queue_state()["gpu_running_job_id"] == a["job_id"]
                            )
                        )
                        b = json.loads(server.api_submit_job("reexam_only", "second", "{}"))

                    self.assertTrue(written.wait(timeout=3.0))
                    self.assertTrue(waiting.wait(timeout=3.0))
                    self.assertTrue(server._ORDERED_PERSIST_LOCK.locked())

                    # Takeover by unexpired foreign boot while GPU thread holds _ORDERED_PERSIST_LOCK at registry recheck!
                    self.assertTrue(
                        orig_write(
                            server._get_registry_path(),
                            {
                                "status": "ONLINE",
                                "worker_boot_id": "boot_r3_new",
                                "lease_expires_unix": time.time() + 1000.0,
                            },
                        )
                    )
                    takeover_done.set()

                    # Concurrent real api_heartbeat triggers _renew_boot_lease -> _mark_boot_ownership_lost -> revoke + local persist!
                    t_hb = threading.Thread(
                        target=lambda: hb_responses.append(json.loads(server.api_heartbeat())), daemon=True
                    )
                    t_hb.start()
                    self.assertTrue(
                        self._wait_until(
                            lambda: bool(hb_responses) or stack_top(t_hb) == "_persist_job_record", timeout=3.0
                        )
                    )

                    # Release GPU thread registry read — MUST NOT deadlock on AB-BA (_ORDERED_PERSIST_LOCK <-> _BOOT_LEASE_LOCK)!
                    go.set()
                    t_hb.join(timeout=3.0)
                    self.assertFalse(t_hb.is_alive(), "Concurrent api_heartbeat deadlocked with GPU scheduler!")
                    self.assertEqual(len(hb_responses), 1)
                    self.assertFalse(hb_responses[0]["exclusive_boot"])

                    self.assertTrue(
                        self._wait_until(
                            lambda: (
                                server.ASYNC_JOBS[a["job_id"]]["status"] == "failed"
                                and server.ASYNC_JOBS[b["job_id"]]["status"] == "failed"
                            ),
                            timeout=3.0,
                        ),
                        f"Both jobs should converge to failed: {[(j['monster_id'], j['status']) for j in server.ASYNC_JOBS.values()]}",
                    )
                    self.assertFalse(server._ORDERED_PERSIST_LOCK.locked())
                    # Verify _BOOT_LEASE_LOCK is also completely free (non-blocking acquire succeeds immediately).
                    acquired = server._BOOT_LEASE_LOCK.acquire(blocking=False)
                    self.assertTrue(acquired, "_BOOT_LEASE_LOCK remained locked after concurrent takeover!")
                    if acquired:
                        server._BOOT_LEASE_LOCK.release()

                    self.assertEqual(server.ASYNC_JOBS[a["job_id"]].get("failure_code"), "boot_ownership_lost")
                    self.assertEqual(server.ASYNC_JOBS[b["job_id"]].get("failure_code"), "boot_ownership_lost")
                    self.assertEqual(pipeline_calls, [], f"Pipeline must not run after takeover: {pipeline_calls}")
                    self.assertEqual(
                        post_takeover_drive_writes,
                        [],
                        f"Zero post-takeover Drive writes allowed: {post_takeover_drive_writes}",
                    )
                finally:
                    go.set()


if __name__ == "__main__":
    unittest.main()
