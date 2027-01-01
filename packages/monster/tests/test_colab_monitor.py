"""Targeted regression tests for the Monster Colab monitor, persistence, cancellation, and compatibility workflow."""

from __future__ import annotations

import importlib.util
import inspect
import json
import os
import sys
import tempfile
import threading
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


class ColabMonitorRegressionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        if str(ROOT / "worker") not in sys.path:
            sys.path.insert(0, str(ROOT / "worker"))
        cls.runtime = _load_module("monster_colab_runtime_monitor_test", "scripts/colab_runtime.py")
        cls.client_mod = _load_module("monster_client_monitor_test", "integration/monster_client.py")

    def _load_fresh_server(self, tag: str):
        mod_name = f"colab_server_monitor_{tag}_{time.time_ns()}"
        return _load_module(mod_name, "worker/colab_g4_worker_server.py")

    def test_cross_character_isolation_never_leaks_other_monster(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            drive = root / "drive"
            work = root / "work"
            now = time.time()

            # Global current_task_progress belongs to dragon_01.
            global_prog = work / "runtime" / "current_task_progress.json"
            global_prog.parent.mkdir(parents=True, exist_ok=True)
            global_prog.write_text(
                json.dumps(
                    {
                        "schema_version": 2,
                        "monster_id": "dragon_01",
                        "job_id": "mjob_dragon",
                        "stage": "animating",
                        "stage_display": "MiniMax H3 动作生成",
                        "status": "running",
                        "overall_pct": 62.0,
                        "detail": "正在生成 dragon_01 动作",
                        "updated_unix": now + 10.0,
                        "updated_at": "2026-12-28 00:10:00",
                    }
                ),
                encoding="utf-8",
            )

            # wolf_02 has its own earlier completed exam record.
            wolf_prog = drive / "monsters" / "wolf_02" / "task_progress.json"
            wolf_prog.parent.mkdir(parents=True, exist_ok=True)
            wolf_prog.write_text(
                json.dumps(
                    {
                        "schema_version": 2,
                        "monster_id": "wolf_02",
                        "job_id": "mjob_wolf",
                        "stage": "awaiting_exam_review",
                        "stage_display": "考试完成，等待 G3 审阅",
                        "status": "completed",
                        "overall_pct": 100.0,
                        "detail": "wolf_02 考试完成",
                        "updated_unix": now,
                        "updated_at": "2026-12-28 00:05:00",
                    }
                ),
                encoding="utf-8",
            )

            with patch.dict(os.environ, {"MONSTER_DRIVE_ROOT": str(drive), "MONSTER_WORK_ROOT": str(work)}):
                wolf = self.runtime.get_progress_data(monster_id="wolf_02")
                self.assertEqual(wolf["monster_id"], "wolf_02")
                self.assertEqual(wolf["job_id"], "mjob_wolf")
                self.assertEqual(wolf["stage"], "awaiting_exam_review")
                self.assertEqual(wolf["status"], "completed")
                self.assertNotIn("dragon_01", wolf["detail"])

                # Querying an unseen character returns isolated idle state, never dragon_01.
                slime = self.runtime.get_progress_data(monster_id="slime_03")
                self.assertEqual(slime["monster_id"], "slime_03")
                self.assertEqual(slime["status"], "idle")
                self.assertEqual(slime["stage"], "idle")
                self.assertNotIn("dragon_01", slime["detail"])

                # Default global view tracks newest global task (dragon_01).
                latest = self.runtime.get_progress_data()
                self.assertEqual(latest["monster_id"], "dragon_01")
                self.assertEqual(latest["stage"], "animating")

    def test_new_exam_never_hijacked_by_stale_100pct_training_progress(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            drive = root / "drive"
            work = root / "work"
            now = time.time()

            # Old completed training_progress.json sits on disk with 100% and training_completed=True.
            tr_path = work / "work" / "wolf_01" / "training_progress.json"
            tr_path.parent.mkdir(parents=True, exist_ok=True)
            tr_path.write_text(
                json.dumps(
                    {
                        "schema_version": 2,
                        "monster_id": "wolf_01",
                        "job_id": "mjob_old_train",
                        "stage": "stage3_dinov2_done",
                        "stage_display": "DINOv2 姿态头训练完成",
                        "status": "completed",
                        "training_completed": True,
                        "epoch": 15,
                        "epochs": 15,
                        "completed_batches": 120,
                        "batches_per_epoch": 120,
                        "overall_pct": 100.0,
                        "eta_str": "训练完成",
                        "losses": {"uv": 0.01, "heatmap": 0.02, "visibility": 0.01, "total": 0.04},
                        "history": [{"epoch": 15, "uv": 0.01, "heatmap": 0.02, "visibility": 0.01, "total": 0.04}],
                        "updated_unix": now - 60.0,
                        "updated_at": "2026-12-28 00:01:00",
                    }
                ),
                encoding="utf-8",
            )

            # New exam stage is actively running at 20%.
            cur_path = work / "runtime" / "current_task_progress.json"
            cur_path.parent.mkdir(parents=True, exist_ok=True)
            cur_path.write_text(
                json.dumps(
                    {
                        "schema_version": 2,
                        "monster_id": "wolf_01",
                        "job_id": "mjob_new_exam",
                        "job_type": "train_monster_probe",
                        "stage": "exam_rendering",
                        "stage_display": "视频考试渲染",
                        "status": "running",
                        "overall_pct": 20.0,
                        "eta_str": "渲染中",
                        "detail": "正在合成 96 帧连续动作视频测试集...",
                        "updated_unix": now,
                        "updated_at": "2026-12-28 00:02:00",
                    }
                ),
                encoding="utf-8",
            )

            with patch.dict(os.environ, {"MONSTER_DRIVE_ROOT": str(drive), "MONSTER_WORK_ROOT": str(work)}):
                data = self.runtime.get_progress_data(monster_id="wolf_01")
                self.assertEqual(data["stage"], "exam_rendering")
                self.assertEqual(data["status"], "running")
                self.assertEqual(data["overall_pct"], 20.0)
                self.assertEqual(data["eta_str"], "渲染中")
                self.assertEqual(data["losses"], {})
                self.assertEqual(data["history"], [])
                self.assertTrue(any("training_stage_mismatch" in d for d in data["diagnostics"]))

                # Also verify a new training run with a new job_id rejects old job_id's training_progress.json.
                cur_path.write_text(
                    json.dumps(
                        {
                            "schema_version": 2,
                            "monster_id": "wolf_01",
                            "job_id": "mjob_new_train_2",
                            "job_type": "train_monster_probe",
                            "stage": "training",
                            "stage_display": "训练 DINOv2 姿态头",
                            "status": "running",
                            "overall_pct": 0.0,
                            "eta_str": "计算中",
                            "detail": "开始新一轮训练...",
                            "updated_unix": now + 5.0,
                            "updated_at": "2026-12-28 00:03:00",
                        }
                    ),
                    encoding="utf-8",
                )
                data2 = self.runtime.get_progress_data(monster_id="wolf_01")
                self.assertEqual(data2["job_id"], "mjob_new_train_2")
                self.assertEqual(data2["status"], "running")
                self.assertEqual(data2["overall_pct"], 0.0)
                self.assertIn("training_job_id_mismatch", data2["diagnostics"])

    def test_reexam_emits_stage_progress_and_preserves_terminal_success_and_failure(self):
        server = self._load_fresh_server("reexam")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            drive = root / "drive"
            work = root / "work"
            m_drive = drive / "monsters" / "wolf_01"
            m_work = work / "work" / "wolf_01"
            (m_work / "studio_exam").mkdir(parents=True, exist_ok=True)
            m_drive.mkdir(parents=True, exist_ok=True)
            (m_drive / "rigged_pruned.blend").write_bytes(b"blend")
            (m_drive / "studio_rig_meta.json").write_text("{}", encoding="utf-8")
            (m_drive / "dinov2_head.pt").write_bytes(b"ckpt")

            observed_stages: list[tuple[str, str, float]] = []

            def fake_subproc(cmd, *, cancel_ctx=None, env=None, cwd=None):
                cur = json.loads((work / "runtime" / "current_task_progress.json").read_text(encoding="utf-8"))
                observed_stages.append((cur["stage"], cur["status"], float(cur["overall_pct"])))
                if "--mode" in cmd:
                    mode = cmd[cmd.index("--mode") + 1]
                    if mode == "render_exam":
                        out_dir = Path(cmd[cmd.index("--out_dir") + 1])
                        frames_dir = out_dir / "exam_frames"
                        frames_dir.mkdir(parents=True, exist_ok=True)
                        (frames_dir / "exam_0000.jpg").write_bytes(b"JPG_FRAME_0")
                        (out_dir / "exam_gt.json").write_text(
                            json.dumps({"frames": [{"frame": 0, "image": "exam_0000.jpg", "bones": {}}]}),
                            encoding="utf-8",
                        )
                    elif mode == "exam":
                        out_json = Path(cmd[cmd.index("--out_json") + 1])
                        ex_dir = Path(cmd[cmd.index("--exam_dir") + 1])
                        out_json.parent.mkdir(parents=True, exist_ok=True)
                        out_json.write_text(json.dumps({"exam_passed": True, "mpjre_deg": 2.1}), encoding="utf-8")
                        (ex_dir / "exam_pred_traj.json").write_text("{}", encoding="utf-8")
                    elif mode == "bake_ik":
                        out_glb = Path(cmd[cmd.index("--out_glb") + 1])
                        out_glb.parent.mkdir(parents=True, exist_ok=True)
                        out_glb.write_bytes(b"glb")
                    elif mode == "verify_exam_glb":
                        out_rep = Path(cmd[cmd.index("--out_report") + 1])
                        out_rep.parent.mkdir(parents=True, exist_ok=True)
                        out_rep.write_text(
                            json.dumps(
                                {
                                    "glb_roundtrip_verified": True,
                                    "exam_passed": True,
                                    "baked_glb": "stage4_reexam_fixed.glb",
                                }
                            ),
                            encoding="utf-8",
                        )
                return None

            with (
                patch.object(server, "DRIVE_ROOT", drive),
                patch.object(server, "WORK_ROOT", work),
                patch.object(server, "_run_managed_subprocess", side_effect=fake_subproc),
                patch.dict(os.environ, {"MONSTER_DRIVE_ROOT": str(drive), "MONSTER_WORK_ROOT": str(work)}),
            ):
                raw_report = server.api_reexam_only("wolf_01", rerender_exam=True, auto_shutdown_after=False)
                self.assertTrue(json.loads(raw_report)["exam_passed"])

                # Must have emitted progress through all 4 re-exam sub-stages.
                stage_names = [s[0] for s in observed_stages]
                self.assertEqual(
                    stage_names, ["reexam_rendering", "reexam_inference", "reexam_baking", "reexam_verifying"]
                )
                self.assertTrue(all(st == "running" for _, st, _ in observed_stages))

                # Terminal state must remain completed (NOT reset to idle!), while worker is READY.
                prog = self.runtime.get_progress_data(monster_id="wolf_01")
                self.assertEqual(prog["stage"], "awaiting_reexam_review")
                self.assertEqual(prog["status"], "completed")
                self.assertEqual(prog["overall_pct"], 100.0)
                self.assertEqual(prog["worker_state"], "READY")
                self.assertFalse(server.GUARD.busy)

                # Now simulate failure during re-exam inference and verify failure reason is preserved.
                def failing_subproc(cmd, *, cancel_ctx=None, env=None, cwd=None):
                    if "--mode" in cmd and cmd[cmd.index("--mode") + 1] == "exam":
                        raise RuntimeError("CUDA out of memory during exam inference")
                    return None

                with patch.object(server, "_run_managed_subprocess", side_effect=failing_subproc):
                    with self.assertRaises(RuntimeError):
                        server.api_reexam_only("wolf_01", rerender_exam=False, auto_shutdown_after=False)

                failed_prog = self.runtime.get_progress_data(monster_id="wolf_01")
                self.assertEqual(failed_prog["status"], "failed")
                self.assertEqual(failed_prog["stage"], "reexam_inference")
                self.assertIn("CUDA out of memory", str(failed_prog["error"]))
                self.assertEqual(failed_prog["worker_state"], "READY")
                html_out = self.runtime.render_progress_html(failed_prog)
                self.assertIn("CUDA out of memory", html_out)
                self.assertIn("运行失败", html_out)

    def test_refresh_loop_surfaces_exceptions_and_recovers(self):
        updates: list[str] = []

        class FakeHandle:
            def update(self, obj):
                updates.append(obj.data)

        class FakeHTML:
            def __init__(self, data):
                self.data = data

        fake_display_mod = types.ModuleType("IPython.display")
        fake_display_mod.HTML = FakeHTML
        fake_display_mod.display = lambda obj, display_id=True: (updates.append(obj.data), FakeHandle())[1]
        fake_ipython_mod = types.ModuleType("IPython")
        fake_ipython_mod.display = fake_display_mod

        calls = {"n": 0}
        good_payload = {
            "monster_id": "wolf_01",
            "job_id": "mjob_1",
            "stage": "training",
            "stage_display": "训练 DINOv2 姿态头",
            "status": "running",
            "overall_pct": 40.0,
            "eta_str": "约 5 分钟",
            "detail": "第 6 / 15 轮",
            "gpu": {"display": "CPU 模式"},
            "updated_unix": time.time(),
            "updated_at": "2026-12-28 00:10:00",
        }

        def flaky_get_progress(monster_id=None, job_id=None):
            calls["n"] += 1
            if calls["n"] == 2:
                raise OSError("Google Drive mount temporarily disconnected")
            return dict(good_payload)

        with (
            patch.dict(sys.modules, {"IPython": fake_ipython_mod, "IPython.display": fake_display_mod}),
            patch.object(self.runtime, "get_progress_data", side_effect=flaky_get_progress),
        ):
            self.runtime.show_progress(monster_id="wolf_01", interval=0.05, snapshot_only=False)
            deadline = time.time() + 2.0
            while len(updates) < 3 and time.time() < deadline:
                time.sleep(0.03)
            if self.runtime._monster_progress_stop is not None:
                self.runtime._monster_progress_stop.set()

        self.assertGreaterEqual(len(updates), 3)
        self.assertIn("Google Drive mount temporarily disconnected", updates[1])
        self.assertIn("监控刷新异常", updates[1])
        # Recovery clears the error banner on the next successful refresh.
        self.assertNotIn("监控刷新异常", updates[2])

    def test_execution_confirmed_cancel_real_subprocess_and_late_cancel_race(self):
        server = self._load_fresh_server("cancel")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            drive = root / "drive"
            work = root / "work"
            with patch.object(server, "DRIVE_ROOT", drive), patch.object(server, "WORK_ROOT", work):
                # 1. Cancel a running job that spawns a real child Python sleep subprocess.
                started_flag = threading.Event()
                pid_holder: dict[str, int] = {}

                def run_real_child(
                    monster_id, rerender_exam=False, auto_shutdown_after=False, *, job_id=None, cancel_ctx=None
                ):
                    script = (
                        "import os, sys, time; "
                        f"open({str(root / 'child.pid')!r}, 'w').write(str(os.getpid())); "
                        "time.sleep(30)"
                    )
                    started_flag.set()
                    server._run_managed_subprocess([sys.executable, "-c", script], cancel_ctx=cancel_ctx)
                    return "{}"

                with patch.object(server, "_run_reexam_only", side_effect=run_real_child):
                    sub = json.loads(server.api_submit_job("reexam_only", "wolf_01", "{}"))
                    jid = sub["job_id"]
                    self.assertTrue(started_flag.wait(timeout=2.0))
                    # Wait until child process writes its PID file.
                    pid_file = root / "child.pid"
                    deadline = time.time() + 3.0
                    while not pid_file.is_file() and time.time() < deadline:
                        time.sleep(0.02)
                    self.assertTrue(pid_file.is_file())
                    pid_holder["pid"] = int(pid_file.read_text().strip())

                    # Request cancel: must return cancelling (NOT yet cancelled!), cancel_confirmed=False.
                    cancel_resp = json.loads(server.api_cancel_job(jid))
                    self.assertEqual(cancel_resp["status"], "cancelling")
                    self.assertTrue(cancel_resp["cancel_requested"])
                    self.assertFalse(cancel_resp["cancel_confirmed"])

                    # Poll until execution confirms cancellation.
                    deadline = time.time() + 5.0
                    final = {}
                    while time.time() < deadline:
                        final = json.loads(server.api_poll_job(jid))
                        if final["status"] in ("completed", "failed", "cancelled"):
                            break
                        time.sleep(0.03)
                    self.assertEqual(final["status"], "cancelled")
                    self.assertTrue(final["cancel_confirmed"])

                    # Verify cancelled terminal state is synced to task_progress and survives restart reconciliation.
                    with patch.dict(os.environ, {"MONSTER_DRIVE_ROOT": str(drive), "MONSTER_WORK_ROOT": str(work)}):
                        panel_cancel = self.runtime.get_progress_data(job_id=jid)
                        self.assertEqual(panel_cancel["status"], "cancelled")
                        self.assertTrue(panel_cancel["cancel_confirmed"])
                        server_next = self._load_fresh_server("cancel_after_restart")
                        with (
                            patch.object(server_next, "DRIVE_ROOT", drive),
                            patch.object(server_next, "WORK_ROOT", work),
                        ):
                            server_next.reconcile_persisted_state_on_startup()
                            panel_after_restart = self.runtime.get_progress_data(job_id=jid)
                            self.assertEqual(panel_after_restart["status"], "cancelled")
                            self.assertTrue(panel_after_restart["cancel_confirmed"])
                            self.assertFalse(panel_after_restart["interrupted"])

                    # Verify child process was truly terminated (not left running to completion).
                    time.sleep(0.1)
                    try:
                        os.kill(pid_holder["pid"], 0)
                        alive = True
                    except OSError:
                        alive = False
                    self.assertFalse(alive, "Child subprocess should be terminated on cancel")

                # 2. Late cancel race: job finishes normally without raising JobCancelledError -> MUST stay completed!
                allow_finish = threading.Event()
                entered = threading.Event()

                def uninterruptible_finish(
                    monster_id, rerender_exam=False, auto_shutdown_after=False, *, job_id=None, cancel_ctx=None
                ):
                    entered.set()
                    allow_finish.wait(timeout=3.0)
                    # Finishes its work normally instead of aborting.
                    return json.dumps({"exam_passed": True})

                with patch.object(server, "_run_reexam_only", side_effect=uninterruptible_finish):
                    sub2 = json.loads(server.api_submit_job("reexam_only", "wolf_01", "{}"))
                    jid2 = sub2["job_id"]
                    self.assertTrue(entered.wait(timeout=2.0))
                    c2 = json.loads(server.api_cancel_job(jid2))
                    self.assertEqual(c2["status"], "cancelling")
                    self.assertFalse(c2["cancel_confirmed"])
                    allow_finish.set()

                    deadline = time.time() + 3.0
                    final2 = {}
                    while time.time() < deadline:
                        final2 = json.loads(server.api_poll_job(jid2))
                        if final2["status"] in ("completed", "failed", "cancelled"):
                            break
                        time.sleep(0.02)
                    self.assertEqual(final2["status"], "completed")
                    self.assertFalse(final2["cancel_confirmed"])
                    self.assertEqual(final2["cancel_ack"], "completed_before_cancel")

                    # Cancelling an already-terminal job does not mutate status.
                    c_after = json.loads(server.api_cancel_job(jid2))
                    self.assertEqual(c_after["status"], "completed")
                    self.assertEqual(c_after["cancel_ack"], "already_terminal")

    def test_persistence_across_restart_reconciles_interrupted_and_deduplicates(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            drive = root / "drive"
            work = root / "work"

            # Boot 1: complete one idempotent job, and leave another job simulating an active crash.
            server1 = self._load_fresh_server("boot1")
            with patch.object(server1, "DRIVE_ROOT", drive), patch.object(server1, "WORK_ROOT", work):
                sub_done = json.loads(
                    server1.api_submit_job(
                        "noop",
                        "wolf_01",
                        json.dumps({"hello": "persist", "idempotency_key": "idem_wolf_001"}),
                    )
                )
                jid_done = sub_done["job_id"]
                deadline = time.time() + 3.0
                while time.time() < deadline:
                    polled = json.loads(server1.api_poll_job(jid_done))
                    if polled["status"] == "completed":
                        break
                    time.sleep(0.02)
                self.assertEqual(polled["status"], "completed")

                # Duplicate submission with same idempotency_key returns existing job without re-running.
                sub_dup = json.loads(
                    server1.api_submit_job(
                        "noop",
                        "wolf_01",
                        json.dumps({"hello": "persist", "idempotency_key": "idem_wolf_001"}),
                    )
                )
                self.assertEqual(sub_dup["job_id"], jid_done)
                self.assertTrue(sub_dup.get("deduplicated"))

                # Simulate an active job persisted on disk right before a sudden Worker crash.
                crashed_jid = "mjob_crashed_active"
                crashed_rec = {
                    "job_id": crashed_jid,
                    "job_type": "train_monster_probe",
                    "monster_id": "wolf_01",
                    "status": "running",
                    "stage": "training",
                    "stage_display": "训练 DINOv2 姿态头",
                    "overall_pct": 47.5,
                    "detail": "第 7 / 15 轮",
                    "worker_boot_id": server1.WORKER_BOOT_ID,
                    "idempotency_key": "idem_train_crash",
                    "created_at": "2026-12-28T00:00:00+08:00",
                    "created_unix": time.time() - 30.0,
                    "updated_at": "2026-12-28 00:00:30",
                    "updated_unix": time.time(),
                    "cancel_requested": False,
                    "cancel_confirmed": False,
                    "interrupted": False,
                    "result": None,
                    "error": None,
                }
                server1._persist_job_record(crashed_rec)
                server1.write_task_progress(
                    monster_id="wolf_01",
                    job_id=crashed_jid,
                    job_type="train_monster_probe",
                    stage="training",
                    stage_display="训练 DINOv2 姿态头",
                    status="running",
                    detail="第 7 / 15 轮",
                    overall_pct=47.5,
                    worker_busy=True,
                )

            # Boot 2: brand new Worker process with a different WORKER_BOOT_ID.
            server2 = self._load_fresh_server("boot2")
            self.assertNotEqual(server1.WORKER_BOOT_ID, server2.WORKER_BOOT_ID)
            with (
                patch.object(server2, "DRIVE_ROOT", drive),
                patch.object(server2, "WORK_ROOT", work),
                patch.dict(os.environ, {"MONSTER_DRIVE_ROOT": str(drive), "MONSTER_WORK_ROOT": str(work)}),
            ):
                summary = server2.reconcile_persisted_state_on_startup()
                self.assertIn(crashed_jid, summary["interrupted_jobs"])

                # Completed job from Boot 1 is still queryable after restart.
                done_after = json.loads(server2.api_poll_job(jid_done))
                self.assertEqual(done_after["status"], "completed")
                self.assertEqual(done_after["result"]["echo"]["hello"], "persist")

                # Re-submitting same idempotency_key after restart still deduplicates!
                dup_after = json.loads(
                    server2.api_submit_job(
                        "noop",
                        "wolf_01",
                        json.dumps({"hello": "persist", "idempotency_key": "idem_wolf_001"}),
                    )
                )
                self.assertEqual(dup_after["job_id"], jid_done)
                self.assertTrue(dup_after.get("deduplicated"))

                # Crashed active job is reconciled to failed + interrupted=True (NEVER completed or running!).
                crashed_after = json.loads(server2.api_poll_job(crashed_jid))
                self.assertEqual(crashed_after["status"], "failed")
                self.assertTrue(crashed_after["interrupted"])
                self.assertEqual(crashed_after["failure_code"], "worker_restarted")
                self.assertIn("重启", str(crashed_after["error"]))

                # Monitor panel and /get_progress both reflect the interrupted state accurately.
                panel_data = self.runtime.get_progress_data(job_id=crashed_jid)
                self.assertEqual(panel_data["status"], "failed")
                self.assertTrue(panel_data["interrupted"])
                api_prog = json.loads(server2.api_get_progress("wolf_01", crashed_jid))
                self.assertEqual(api_prog["status"], "failed")
                self.assertTrue(api_prog["interrupted"])

    def test_legacy_worker_compatibility_and_explicit_warnings(self):
        # Case A: Legacy Worker lacking /get_progress, persistent_jobs, cooperative_cancel.
        class LegacyV1Transport:
            def __init__(self, url, **kwargs):
                self.calls = []

            def predict(self, *args, api_name):
                self.calls.append((api_name, args))
                if api_name == "/heartbeat":
                    return json.dumps(
                        {
                            "protocol_version": 1,
                            "status": "READY",
                            "current_job": "IDLE",
                            "idle_timeout_sec": 0,
                            "orientation_contract": self.orientation_contract,
                        }
                    )
                if api_name == "/get_progress":
                    raise ValueError("Cannot find a function with `api_name`: /get_progress.")
                if api_name == "/poll_job":
                    return json.dumps({"error": "job_not_found", "job_id": args[0]})
                if api_name == "/cancel_job":
                    return json.dumps({"job_id": args[0], "status": "running", "cancel_requested": True})
                if api_name == "/submit_job":
                    return json.dumps({"job_id": "mjob_legacy", "status": "queued"})
                return "{}"

            orientation_contract = self.client_mod.PROTOCOL["orientation_contract"]

        with tempfile.TemporaryDirectory() as tmp:
            cli = self.client_mod.MonsterClient(
                {"url": "https://legacy.gradio.live", "username": "monster", "token": "tok"},
                tmp,
                client_factory=LegacyV1Transport,
                file_handler=lambda f: f,
            )
            prog = cli.get_progress("wolf_01")
            self.assertTrue(prog["legacy_worker_fallback"])
            self.assertTrue(any("/get_progress" in w for w in prog["capability_warnings"]))

            can = cli.cancel_job("mjob_legacy")
            self.assertTrue(any("执行端确认取消" in w for w in can["capability_warnings"]))

            pol = cli.poll_job("mjob_legacy")
            self.assertTrue(any("内存中保存" in w for w in pol["capability_warnings"]))

            sub = cli.submit_job("noop", "wolf_01", {"k": 1}, idempotency_key="idem_1")
            self.assertTrue(any("idempotency_key" in w for w in sub["capability_warnings"]))

        # Case B: Very old Worker lacking /submit_job entirely fails clearly with upgrade hint.
        class PreAsyncTransport(LegacyV1Transport):
            def predict(self, *args, api_name):
                if api_name == "/submit_job":
                    raise ValueError("Cannot find a function with `api_name`: /submit_job.")
                return super().predict(*args, api_name=api_name)

        with tempfile.TemporaryDirectory() as tmp:
            cli_old = self.client_mod.MonsterClient(
                {"url": "https://old.gradio.live", "username": "monster", "token": "tok"},
                tmp,
                client_factory=PreAsyncTransport,
                file_handler=lambda f: f,
            )
            with self.assertRaisesRegex(RuntimeError, "Cell 1 \\+ Cell 4"):
                cli_old.submit_job("noop", "wolf_01")

    def test_idle_release_defaults_and_docs_alignment(self):
        server = self._load_fresh_server("defaults")
        self.assertEqual(inspect.signature(self.runtime.configure).parameters["idle_timeout"].default, 0)
        self.assertEqual(
            inspect.signature(server.ColabLifecycleGuard.__init__).parameters["idle_timeout_sec"].default, 0
        )
        self.assertFalse(inspect.signature(server.api_train_monster_probe).parameters["auto_shutdown_after"].default)
        self.assertFalse(inspect.signature(server.api_reexam_only).parameters["auto_shutdown_after"].default)
        self.assertFalse(inspect.signature(server.api_generate_actions_batch).parameters["auto_shutdown_after"].default)

        nb_text = (ROOT / "notebooks/colab.ipynb").read_text(encoding="utf-8")
        readme_text = (ROOT / "README.md").read_text(encoding="utf-8")
        self.assertNotIn("心跳会重置 600 秒空闲释放计时", nb_text)
        self.assertIn("MONSTER_IDLE_TIMEOUT=0", nb_text)
        self.assertNotIn("重置 600 秒空闲计时", readme_text)
        self.assertIn("MONSTER_IDLE_TIMEOUT=0", readme_text)

    def test_q2_dual_copy_reconcile_quarantines_conflicting_terminals_and_rebuilds_index(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            drive = root / "drive"
            work = root / "work"

            # 1. Conflicting terminal records (completed vs failed on same attempt) must be quarantined.
            base = {
                "schema_version": 2,
                "job_id": "mjob_conflict",
                "job_type": "train_monster_probe",
                "monster_id": "wolf_01",
                "attempt": 1,
                "seq": 5,
                "worker_boot_id": "boot_old",
                "created_at": "2026-12-31T00:00:00+08:00",
                "updated_at": "2026-12-31 00:01:00",
                "updated_unix": 100.0,
            }
            local_p = work / "runtime" / "jobs" / "mjob_conflict.json"
            drive_p = drive / "runtime" / "jobs" / "mjob_conflict.json"
            local_p.parent.mkdir(parents=True, exist_ok=True)
            drive_p.parent.mkdir(parents=True, exist_ok=True)
            local_p.write_text(json.dumps({**base, "status": "failed", "error": "oom"}), encoding="utf-8")
            drive_p.write_text(json.dumps({**base, "status": "completed", "result": {"ok": True}}), encoding="utf-8")

            # 2. Valid completed job whose jobs_index.json is missing must be recovered by index rebuild.
            ok_job = {
                **base,
                "job_id": "mjob_rebuild_ok",
                "idempotency_key": "idem_rebuild_1",
                "status": "completed",
                "stage": "awaiting_exam_review",
                "result": {"exam_passed": True},
            }
            (drive / "runtime" / "jobs" / "mjob_rebuild_ok.json").write_text(json.dumps(ok_job), encoding="utf-8")

            server = self._load_fresh_server("q2_conflict_rebuild")
            with patch.object(server, "DRIVE_ROOT", drive), patch.object(server, "WORK_ROOT", work):
                summary = server.reconcile_persisted_state_on_startup()
                self.assertIn("mjob_conflict", summary["quarantined_jobs"])
                self.assertIn("mjob_rebuild_ok", summary["preserved_terminal_jobs"])
                # Neither conflicting copy is overwritten!
                self.assertEqual(json.loads(local_p.read_text(encoding="utf-8"))["status"], "failed")
                self.assertEqual(json.loads(drive_p.read_text(encoding="utf-8"))["status"], "completed")
                # Index rebuilt cleanly from job files -> idempotency lookup works!
                rebuilt_idx = json.loads((drive / "runtime" / "jobs_index.json").read_text(encoding="utf-8"))
                self.assertIn("mjob_rebuild_ok", rebuilt_idx["jobs"])
                dup = json.loads(
                    server.api_submit_job(
                        "train_monster_probe", "wolf_01", json.dumps({"idempotency_key": "idem_rebuild_1"})
                    )
                )
                self.assertEqual(dup["job_id"], "mjob_rebuild_ok")
                self.assertTrue(dup.get("deduplicated"))


if __name__ == "__main__":
    unittest.main()
