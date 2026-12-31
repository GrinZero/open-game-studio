"""Stage 3 (A5 + A6) regression & quantitative acceptance tests for Colab scheduler, index, and read-only resume."""
from __future__ import annotations

import importlib.util
import io
import json
import os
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

            def fake_reexam(monster_id, rerender_exam=False, auto_shutdown_after=False, *, job_id=None, cancel_ctx=None):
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
                    return json.dumps({"verification_complete": True, "execution_status": "completed", "job_id": job_id})
                finally:
                    with active_lock:
                        current_gpu -= 1

            with patch.object(server, "DRIVE_ROOT", drive), \
                 patch.object(server, "WORK_ROOT", work), \
                 patch.object(server, "MAX_JOB_QUEUE_SIZE", 8), \
                 patch.object(server, "_run_reexam_only", side_effect=fake_reexam):
                # 1. Start the first GPU job so the GPU execution slot is actively held.
                first_sub = json.loads(server.api_submit_job("reexam_only", "wolf_00", json.dumps({"idx": 0})))
                first_jid = first_sub["job_id"]
                self.assertTrue(gate_first_started.wait(timeout=3.0), "First GPU job must enter running state")

                # 2. Fire 20 concurrent GPU submission requests simultaneously!
                responses: list[dict] = [None] * 20  # type: ignore[list-item]
                barrier = threading.Barrier(20)

                def _submit_one(i: int):
                    barrier.wait(timeout=3.0)
                    raw = server.api_submit_job("reexam_only", f"wolf_{i+1:02d}", json.dumps({"idx": i + 1}))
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

            def fake_reexam_async(monster_id, rerender_exam=False, auto_shutdown_after=False, *, job_id=None, cancel_ctx=None):
                async_started.set()
                while not async_release.is_set():
                    time.sleep(0.01)
                return json.dumps({"verification_complete": True, "execution_status": "completed"})

            with patch.object(server, "DRIVE_ROOT", drive), \
                 patch.object(server, "WORK_ROOT", work), \
                 patch.object(server, "MAX_JOB_QUEUE_SIZE", 2):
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
            (work / "runtime" / "jobs" / f"{old_active_jid}.json").write_text(json.dumps(old_active_rec), encoding="utf-8")
            (drive / "runtime" / "jobs" / f"{old_active_jid}.json").write_text(json.dumps(old_active_rec), encoding="utf-8")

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

            with patch.object(server, "DRIVE_ROOT", drive), \
                 patch.object(server, "WORK_ROOT", work), \
                 patch.object(server, "INDEX_COMPACT_THRESHOLD", 6), \
                 patch.object(Path, "glob", spy_glob):
                # 1. Heartbeat MUST find old_active_jid even with 20 newer terminal jobs and 10,000 total records!
                hb = json.loads(server.api_heartbeat())
                self.assertEqual(hb["active_job_count"], 1)
                self.assertIsNotNone(hb["active_job"])
                self.assertEqual(hb["active_job"]["job_id"], old_active_jid)
                self.assertEqual(hb["active_jobs"][0]["job_id"], old_active_jid)

                # 2. Normal submit with new idempotency key: ZERO directory scans, incremental delta write (0 full index rewrites)!
                full_writes_before = server._INDEX_STORE.full_index_write_count
                sub = json.loads(server.api_submit_job("noop", "boss_01", json.dumps({"idempotency_key": "brand_new_k1", "x": 1})))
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
                    s = json.loads(server.api_submit_job("noop", "boss_01", json.dumps({"idempotency_key": f"compact_k_{idx_i}"})))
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
                        return json.dumps({
                            "protocol_version": 1,
                            "status": "READY",
                            "worker_boot_id": "boot_drift_1",
                            "worker_capabilities": {"persistent_jobs": True, "job_progress_query": True, "strict_scope_intersection": True},
                        })
                    if api_name == "/poll_job":
                        # Remote job belongs to a DIFFERENT character & DIFFERENT input_fingerprint!
                        return json.dumps({
                            "job_id": "mjob_drift_99",
                            "job_type": "train_monster_probe",
                            "monster_id": "troll_other",
                            "status": "completed",
                            "stage": "awaiting_exam_review",
                            "input_fingerprint": "sha256:other_fingerprint_999",
                            "worker_boot_id": "boot_drift_1",
                        })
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
                        caps = {"job_progress_query": True, "persistent_jobs": True, "strict_scope_intersection": True} if boot_state["upgraded"] else {}
                        return json.dumps({
                            "protocol_version": 1,
                            "status": "READY",
                            "current_job": "IDLE",
                            "worker_boot_id": boot_state["boot_id"],
                            "worker_capabilities": caps,
                        })
                    if api_name == "/get_progress":
                        if not boot_state["upgraded"]:
                            raise ValueError("Cannot find a function with `api_name`: /get_progress.")
                        return json.dumps({
                            "monster_id": "wolf_01",
                            "job_id": "",
                            "status": "idle",
                            "stage": "idle",
                            "worker_boot_id": boot_state["boot_id"],
                        })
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
            intent = ledger.record_pre_submit(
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
                json.dumps({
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
                }),
                encoding="utf-8",
            )
            (drive / "runtime" / "jobs_index.json").write_text(
                json.dumps({
                    "schema_version": 2,
                    "jobs": {},
                    "idempotency": {"train_monster_probe::wolf_off::idem_offline_1": "mjob_off_1"},
                    "updated_unix": time.time(),
                }),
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
                        return json.dumps({
                            "protocol_version": 1,
                            "status": "READY",
                            "worker_boot_id": "boot_off_1",
                            "worker_capabilities": {"persistent_jobs": True},
                        })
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
            with patch.object(self.client_mod, "_call_with_graded_backoff", side_effect=ConnectionError("network unreachable")), \
                 redirect_stdout(buf):
                rc = self.client_mod.main([
                    "--registry", str(reg_p),
                    "--output", str(out_dir),
                    "--intent-ledger", str(ledger_p),
                    "resume",
                    "--project-id", "proj_offline",
                    "--drive-root", str(drive),
                    "--max-retries", "1",
                    "--backoff-base", "0.01",
                ])
            self.assertEqual(rc, 0)
            cli_out = json.loads(buf.getvalue())
            self.assertTrue(cli_out["read_only"])
            self.assertEqual(cli_out["auto_resubmit_count"], 0)
            self.assertEqual(cli_out["recovery_state"], "worker_unreachable")
            self.assertEqual(cli_out["binding"]["job_id"], "mjob_off_1")
            self.assertEqual(cli_out["authoritative_job"]["status"], "completed")
            self.assertEqual(cli_out["review_status"], "pending")


if __name__ == "__main__":
    unittest.main()
