#!/usr/bin/env python3
"""colab_g4_worker_server.py — Headless Colab G4 GPU Compute Worker with Anti-Idle Watchdog.

Designed for Pattern B (Local MCP Server / Blender Plugin / Codex CLI + Remote Colab G4 Worker):
  1. Exposes stateless/resumable sync & persistent async RPC endpoints via Gradio / FastAPI (`share=True` tunnel):
     - `rig_candidates`: Pre-sanitizes mesh, runs VAST-AI SkinTokens (`num_beams=10`,
                         `use_postprocess=True`, 4 seeds), repairs air-bridging chords, and returns
                         4 `.glb` candidates + `candidates_contact_sheet.jpg` + `rigged_pruned.blend`
                         and `studio_rig_meta.json`.
     - `train_monster_probe`: Renders 5,000 dual-ortho poses in headless `bpy==5.2.3`, trains the
                              DINOv2 + Deconv Probe, and runs the 96-frame Studio Exam.
     - `reexam_only`: Fast Stage 4 re-exam and IK GLB round-trip verification with stage progress.
     - `generate_actions_batch`: Drives the 15-node ComfyUI MiniMax H3 FL2VA workflow (8-step Turbo,
                                 loop-locked), runs the DINOv2 Epipolar Consistency Gate, and returns
                                 lightweight 3D joint trajectories (`joints_3d_traj.json`) + `.glb`s.
     - `heartbeat`: Refreshes the activity timer and returns GPU VRAM / job progress / capability telemetry.
     - `submit_job` / `poll_job` / `cancel_job` / `get_progress`: Persistent async job queue with
                                 idempotent submission, restart reconciliation, and execution-confirmed cancel.
     - `shutdown`: Immediately flushes Drive buffers and calls `google.colab.runtime.unassign()`
                   to hard-release the Colab G4 GPU VM and stop Compute Unit billing.
"""

from __future__ import annotations

from collections import deque
import json
import os
import secrets
import shutil
import signal
import subprocess
import sys
import threading
import time
import urllib.request
import zipfile
from pathlib import Path
from typing import Any

from blender_runtime import resolve_bpy_python
from pose_features import (
    FEATURE_VERSION,
    dataset_cache_matches,
    dense_surface_enabled,
    features_enabled,
    idle_split_filename,
    resolution_2k_enabled,
    studio_resolution,
    studio_view_order,
    three_view_enabled,
)
from runtime_metadata import runtime_metadata
from task_progress import (
    ACTIVE_STATUSES,
    PROGRESS_SCHEMA_VERSION,
    TERMINAL_STATUSES,
    atomic_write_json,
    dedupe_paths_preserve_order,
    get_gpu_telemetry_sampler,
    now_taipei_iso,
    now_taipei_str,
    read_json_with_diagnostics,
    resolve_progress_snapshot,
    select_authoritative_job_record,
    stage_display_for,
    training_progress_matches_task,
)


DRIVE_ROOT = Path(os.environ.get("MONSTER_DRIVE_ROOT", "/content/drive/MyDrive/MonsterStudio"))
WORK_ROOT = Path(os.environ.get("MONSTER_WORK_ROOT", "/content/monster-studio"))
SKINTOKENS_ROOT = Path(os.environ.get("SKINTOKENS_ROOT", "/content/skintokens-service"))
SKINTOKENS_PY = SKINTOKENS_ROOT / "venv" / "bin" / "python"
COMFY_URL = os.environ.get("H3_COMFY_URL", "http://127.0.0.1:8193")
REGISTRY_PATH = DRIVE_ROOT / "runtime" / "endpoint_registry.json"

WORKER_BOOT_ID = f"boot_{secrets.token_hex(6)}"
WORKER_CAPABILITIES: dict[str, Any] = {
    "async_jobs": True,
    "persistent_jobs": True,
    "cooperative_cancel": True,
    "ordered_cancel": True,
    "reexam_progress": True,
    "reexam_manifest_v2": True,
    "progress_schema_version": PROGRESS_SCHEMA_VERSION,
    "job_progress_query": True,
    "strict_scope_intersection": True,
    "idempotent_submit": True,
    "verified_shutdown": True,
    "throttled_progress_sync": True,
}


class JobCancelledError(RuntimeError):
    """Raised inside worker execution when cooperative cancellation is confirmed."""


class JobCancelContext:
    """Tracks cooperative cancel state, commit point, and active child subprocesses for one job."""

    def __init__(self, job_id: str):
        self.job_id = job_id
        self._event = threading.Event()
        self._committed = threading.Event()
        self._lock = threading.Lock()
        self._procs: set[subprocess.Popen[Any]] = set()
        self.reason: str = ""
        self.cancelled_mono: float | None = None
        self.committed_mono: float | None = None

    def is_cancelled(self) -> bool:
        return self._event.is_set()

    def is_committed(self) -> bool:
        return self._committed.is_set()

    def mark_committed(self) -> None:
        with self._lock:
            if not self._committed.is_set():
                self.committed_mono = time.monotonic()
                self._committed.set()

    def check_cancelled(self) -> None:
        if self._event.is_set() and not self._committed.is_set():
            raise JobCancelledError(self.reason or "执行端已确认取消任务")

    def register_proc(self, proc: subprocess.Popen[Any]) -> None:
        should_terminate = False
        with self._lock:
            self._procs.add(proc)
            should_terminate = self._event.is_set() and not self._committed.is_set()
        if should_terminate:
            self._terminate_proc(proc)

    def unregister_proc(self, proc: subprocess.Popen[Any]) -> None:
        with self._lock:
            self._procs.discard(proc)

    @staticmethod
    def _terminate_proc(proc: subprocess.Popen[Any]) -> None:
        if proc.poll() is not None:
            return
        try:
            if os.name != "nt":
                try:
                    os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
                except Exception:
                    proc.terminate()
            else:
                proc.terminate()
        except Exception:
            pass

        def _force_kill_later() -> None:
            deadline = time.time() + 1.5
            while time.time() < deadline:
                if proc.poll() is not None:
                    return
                time.sleep(0.05)
            if proc.poll() is None:
                try:
                    if os.name != "nt":
                        try:
                            os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
                        except Exception:
                            proc.kill()
                    else:
                        proc.kill()
                except Exception:
                    pass

        threading.Thread(target=_force_kill_later, daemon=True).start()

    def request_cancel(self, reason: str = "执行端已确认取消任务") -> None:
        with self._lock:
            self.reason = reason
            if self.cancelled_mono is None:
                self.cancelled_mono = time.monotonic()
            self._event.set()
            procs = [] if self._committed.is_set() else list(self._procs)
        for proc in procs:
            self._terminate_proc(proc)


def _format_exception_reason(exc: BaseException) -> str:
    if isinstance(exc, subprocess.CalledProcessError):
        detail = ""
        if getattr(exc, "stderr", None):
            detail = f" | stderr: {str(exc.stderr).strip()[-400:]}"
        return f"CalledProcessError (exit={exc.returncode}): {exc.cmd}{detail}"
    return f"{type(exc).__name__}: {exc}"


def _build_subprocess_env(
    *,
    monster_id: str = "",
    job_id: str = "",
    job_type: str = "",
) -> dict[str, str]:
    env = os.environ.copy()
    env["MONSTER_DRIVE_ROOT"] = str(DRIVE_ROOT)
    env["MONSTER_WORK_ROOT"] = str(WORK_ROOT)
    env["MONSTER_WORKER_BOOT_ID"] = WORKER_BOOT_ID
    if monster_id:
        env["MONSTER_ACTIVE_MONSTER_ID"] = monster_id
    if job_id:
        env["MONSTER_ACTIVE_JOB_ID"] = job_id
    if job_type:
        env["MONSTER_ACTIVE_JOB_TYPE"] = job_type
    return env


def _run_managed_subprocess(
    cmd: list[str],
    *,
    cancel_ctx: JobCancelContext | None = None,
    env: dict[str, str] | None = None,
    cwd: str | Path | None = None,
) -> subprocess.CompletedProcess[str]:
    """Runs a child subprocess with stderr tail capture and cooperative termination."""
    if cancel_ctx is not None:
        cancel_ctx.check_cancelled()

    popen_kwargs: dict[str, Any] = {
        "stderr": subprocess.PIPE,
        "text": True,
        "env": env,
        "cwd": str(cwd) if cwd is not None else None,
    }
    if os.name != "nt":
        popen_kwargs["start_new_session"] = True

    proc = subprocess.Popen(cmd, **popen_kwargs)
    stderr_tail: deque[str] = deque(maxlen=40)

    def _drain_stderr() -> None:
        if proc.stderr is None:
            return
        try:
            for line in proc.stderr:
                stderr_tail.append(line.rstrip("\n"))
                try:
                    sys.stderr.write(line)
                except Exception:
                    pass
        except Exception:
            pass
        finally:
            try:
                proc.stderr.close()
            except Exception:
                pass

    reader = threading.Thread(target=_drain_stderr, daemon=True)
    reader.start()

    if cancel_ctx is not None:
        cancel_ctx.register_proc(proc)
    try:
        exit_mono: float | None = None
        while True:
            rc = proc.poll()
            if rc is not None:
                exit_mono = time.monotonic()
                break
            if cancel_ctx is not None and cancel_ctx.is_cancelled() and not cancel_ctx.is_committed():
                cancel_ctx._terminate_proc(proc)
                try:
                    proc.wait(timeout=3.0)
                except subprocess.TimeoutExpired:
                    try:
                        proc.kill()
                    except Exception:
                        pass
                    proc.wait(timeout=2.0)
                reader.join(timeout=1.0)
                raise JobCancelledError(cancel_ctx.reason or "子进程已在执行端终止并确认取消")
            time.sleep(0.05)
        reader.join(timeout=2.0)
        if cancel_ctx is not None and cancel_ctx.is_cancelled():
            # Q4 commit-point arbitration: if the process exited cleanly with rc == 0 BEFORE
            # cancellation was requested (or executor already committed), honor the commit point.
            cancelled_at = getattr(cancel_ctx, "cancelled_mono", None)
            arrived_after_clean_exit = (
                rc == 0
                and (
                    cancel_ctx.is_committed()
                    or (exit_mono is not None and cancelled_at is not None and cancelled_at > exit_mono)
                )
            )
            if not arrived_after_clean_exit:
                raise JobCancelledError(cancel_ctx.reason or "任务在子进程退出时已确认取消")
        if rc != 0:
            tail_text = "\n".join(stderr_tail).strip()
            msg = f"Command failed with exit code {rc}: {' '.join(str(x) for x in cmd[:6])}"
            if tail_text:
                msg = f"{msg} | stderr: {tail_text[-500:]}"
            raise RuntimeError(msg)
        return subprocess.CompletedProcess(cmd, rc, stdout="", stderr="\n".join(stderr_tail))
    finally:
        if cancel_ctx is not None:
            cancel_ctx.unregister_proc(proc)


DEFAULT_LEASE_TTL_SEC = float(os.environ.get("MONSTER_LEASE_TTL_SEC", "14400"))
DEFAULT_DRIVE_PROGRESS_THROTTLE_SEC = float(os.environ.get("MONSTER_DRIVE_PROGRESS_THROTTLE_SEC", "3.0"))


def _load_active_session_leases_for_shutdown() -> dict[str, dict[str, Any]]:
    """Reads active session leases from local and Drive registries, pruning expired TTL entries."""
    now = time.time()
    merged: dict[str, dict[str, Any]] = {}
    for p in dedupe_paths_preserve_order([
        WORK_ROOT / "runtime" / "active_sessions.json",
        DRIVE_ROOT / "runtime" / "active_sessions.json",
    ]):
        data, _ = read_json_with_diagnostics(p)
        if not data or not isinstance(data.get("sessions"), dict):
            continue
        for sid, sinfo in data["sessions"].items():
            if not isinstance(sinfo, dict):
                continue
            ttl = float(sinfo.get("ttl_sec", DEFAULT_LEASE_TTL_SEC) or DEFAULT_LEASE_TTL_SEC)
            updated = float(sinfo.get("updated_unix", 0.0) or 0.0)
            if ttl > 0 and updated > 0.0 and (now - updated) > ttl:
                continue
            if sid not in merged or updated > float(merged[sid].get("updated_unix", 0.0) or 0.0):
                merged[sid] = dict(sinfo)
    return merged


class ColabLifecycleGuard:
    """Thread-safe GPU mutex + activity tracker + verified shutdown gate (idle_timeout=0 default per SOP §7.1)."""

    def __init__(self, idle_timeout_sec: int = 0):
        self.idle_timeout_sec = idle_timeout_sec
        self.lock = threading.Lock()
        self._state_lock = threading.Lock()
        self.busy = False
        self.current_job = "IDLE"
        self.last_activity_ts = time.time()
        self.stopped = False
        self.accepting_jobs = True
        self.shutdown_state = "ONLINE"
        self.last_shutdown_report: dict[str, Any] | None = None
        self._watchdog = threading.Thread(target=self._loop, daemon=True)
        self._watchdog.start()

    def touch(self, job_label: str | None = None) -> None:
        self.last_activity_ts = time.time()
        if job_label is not None:
            self.current_job = job_label

    def idle_seconds(self) -> float:
        if self.busy:
            self.last_activity_ts = time.time()
            return 0.0
        return max(0.0, time.time() - self.last_activity_ts)

    def _loop(self) -> None:
        while not self.stopped:
            time.sleep(15)
            idle_s = self.idle_seconds()
            if self.idle_timeout_sec > 0 and not self.busy and idle_s >= self.idle_timeout_sec:
                print(
                    f"\n[IdleWatchdog] Worker idle for {idle_s:.0f}s (>= {self.idle_timeout_sec}s). "
                    "Triggering controlled Colab G4 runtime.unassign() check!"
                )
                self.request_safe_shutdown(reason=f"auto_idle_timeout_{self.idle_timeout_sec}s")
                break

    def request_safe_shutdown(
        self,
        reason: str = "client_requested_shutdown",
        *,
        expected_boot_id: str | None = None,
        session_id: str | None = None,
        exclude_job_id: str | None = None,
        check_leases: bool = True,
        stage_gate_verified: bool | None = None,
        archive_verified: bool | None = None,
        force: bool = False,
        external_unassign_fn: Any | None = None,
        external_verifier_fn: Any | None = None,
    ) -> dict[str, Any]:
        """Atomically stops accepting new jobs, re-verifies preconditions, and requests runtime unassign.

        Strictly distinguishes requested / terminating / unverified / verified states and never
        writes TERMINATED/verified without external confirmation.
        """
        now = time.time()
        blockers: list[str] = []

        # Atomically pause new job admissions while verifying active/queued jobs & leases.
        with self._state_lock:
            prev_accepting = self.accepting_jobs
            self.accepting_jobs = False

        try:
            if expected_boot_id and str(expected_boot_id).strip() != WORKER_BOOT_ID:
                blockers.append(
                    f"Worker boot 不匹配：期望 {expected_boot_id}，实际 {WORKER_BOOT_ID}，拒绝关机。"
                )

            active_ids: list[str] = []
            queued_ids: list[str] = []
            with ASYNC_JOB_LOCK:
                for jid, rec in ASYNC_JOBS.items():
                    if exclude_job_id and jid == exclude_job_id:
                        continue
                    st = str(rec.get("status") or "")
                    if st == "queued":
                        queued_ids.append(jid)
                    elif st in ACTIVE_STATUSES:
                        active_ids.append(jid)
            if active_ids:
                blockers.append(f"服务端仍有活动作业未结束：{active_ids}，禁止关机。")
            if queued_ids:
                blockers.append(f"服务端仍有排队作业待执行：{queued_ids}，禁止关机。")
            if self.busy and not exclude_job_id:
                blockers.append(f"服务端 GPU 正在执行任务 ({self.current_job})，禁止关机。")

            if check_leases:
                leases = _load_active_session_leases_for_shutdown()
                other_leases = [
                    s for sid, s in leases.items()
                    if sid != session_id and str(s.get("status") or "").upper() in ("ACTIVE", "QUEUED")
                ]
                if other_leases:
                    desc = ", ".join(str(s.get("session_id") or k) for k, s in enumerate(other_leases))
                    blockers.append(f"服务端复核发现其他活跃会话租约：{desc}，拒绝关机。")

            if stage_gate_verified is False:
                blockers.append("阶段门禁未通过（stage_gate_verified=False），拒绝关机。")
            if archive_verified is False:
                blockers.append("产物归档未核实（archive_verified=False），拒绝关机。")

            if blockers and not force:
                with self._state_lock:
                    self.accepting_jobs = prev_accepting
                report = {
                    "allowed": False,
                    "status": "RETAINED",
                    "termination_state": "retained",
                    "verified_terminated": False,
                    "accepting_jobs": self.accepting_jobs,
                    "active_job_count": len(active_ids),
                    "queued_job_count": len(queued_ids),
                    "worker_boot_id": WORKER_BOOT_ID,
                    "reason": reason,
                    "blockers": blockers,
                    "timestamp": now,
                }
                self.last_shutdown_report = report
                return report
        except Exception:
            with self._state_lock:
                self.accepting_jobs = prev_accepting
            raise

        # Preconditions passed (or explicitly forced): transition to requested -> terminating.
        self.stopped = True
        with self._state_lock:
            self.shutdown_state = "TERMINATING"

        def _update_registry_termination(state_label: str, term_state: str, extra: dict[str, Any] | None = None) -> None:
            try:
                if REGISTRY_PATH.exists():
                    reg = json.loads(REGISTRY_PATH.read_text(encoding="utf-8"))
                    reg["status"] = state_label
                    reg["termination_state"] = term_state
                    reg["terminated_reason"] = reason
                    reg["termination_requested_at"] = now
                    reg["worker_boot_id"] = WORKER_BOOT_ID
                    if extra:
                        reg.update(extra)
                    atomic_write_json(REGISTRY_PATH, reg)
            except Exception:
                pass

        # NEVER claim TERMINATED before external runtime confirmation.
        _update_registry_termination("TERMINATING", "terminating")

        termination_state = "terminating"
        verified_terminated = False
        unassign_error: str | None = None

        if external_unassign_fn is not None:
            try:
                external_unassign_fn()
                if external_verifier_fn is not None:
                    v_ok = bool(external_verifier_fn())
                    if v_ok:
                        termination_state = "verified"
                        verified_terminated = True
                        with self._state_lock:
                            self.shutdown_state = "VERIFIED"
                        _update_registry_termination("TERMINATED", "verified", {"verified_terminated_at": time.time()})
                    else:
                        termination_state = "unverified"
                        with self._state_lock:
                            self.shutdown_state = "UNVERIFIED"
                        _update_registry_termination("TERMINATING", "unverified")
                else:
                    termination_state = "unverified"
                    with self._state_lock:
                        self.shutdown_state = "UNVERIFIED"
                    _update_registry_termination("TERMINATING", "unverified")
            except Exception as exc:
                unassign_error = f"{type(exc).__name__}: {exc}"
                termination_state = "unverified"
                with self._state_lock:
                    self.shutdown_state = "UNVERIFIED"
                _update_registry_termination("TERMINATING", "unverified", {"unassign_error": unassign_error})
        else:
            def _delayed_kill() -> None:
                time.sleep(2.0)
                try:
                    from google.colab import runtime  # type: ignore

                    runtime.unassign()
                    # Even after calling unassign, without an external verifier API, mark unverified rather than falsely verified.
                    if external_verifier_fn is not None and bool(external_verifier_fn()):
                        with self._state_lock:
                            self.shutdown_state = "VERIFIED"
                        _update_registry_termination("TERMINATED", "verified", {"verified_terminated_at": time.time()})
                    else:
                        with self._state_lock:
                            self.shutdown_state = "UNVERIFIED"
                        _update_registry_termination("TERMINATING", "unverified", {"unassign_invoked_at": time.time()})
                except Exception as exc:
                    err_txt = f"{type(exc).__name__}: {exc}"
                    print(f"[ColabLifecycleGuard] google.colab.runtime.unassign() failed/unavailable: {err_txt}")
                    with self._state_lock:
                        self.shutdown_state = "UNVERIFIED"
                    _update_registry_termination("TERMINATING", "unverified", {"unassign_error": err_txt})

            threading.Thread(target=_delayed_kill, daemon=True).start()

        report = {
            "allowed": True,
            "status": "TERMINATED" if verified_terminated else "TERMINATING",
            "termination_state": termination_state,
            "verified_terminated": verified_terminated,
            "accepting_jobs": False,
            "worker_boot_id": WORKER_BOOT_ID,
            "reason": reason,
            "unassign_error": unassign_error,
            "timestamp": now,
            "manual_verify_hint": (
                "已获外部确认实例释放。"
                if verified_terminated
                else "已发出释放请求但尚未获得外部运行状态确认，请勿假定 CU 计费已停止，请在 Colab Runtime -> Manage sessions 核实。"
            ),
        }
        self.last_shutdown_report = report
        return report

    def hard_unassign_colab(self, reason: str = "client_requested_shutdown", **kwargs: Any) -> dict[str, Any]:
        """Delegates to the unified verified shutdown flow."""
        return self.request_safe_shutdown(reason=reason, **kwargs)


def free_comfyui_vram() -> None:
    """Releases MiniMax H3 weights from VRAM via ComfyUI's /free endpoint before running PyTorch/bpy."""
    try:
        req = urllib.request.Request(
            f"{COMFY_URL}/free",
            data=json.dumps({"unload_models": True, "free_memory": True}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        urllib.request.urlopen(req, timeout=5)
    except Exception:
        pass
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass


def query_gpu_telemetry(*, allow_subprocess: bool = True, force: bool = False) -> dict[str, Any]:
    """Queries the single-instance timestamped GPU telemetry sampler (Q10)."""
    return get_gpu_telemetry_sampler().snapshot(allow_subprocess=allow_subprocess, force=force)


GUARD = ColabLifecycleGuard(idle_timeout_sec=int(os.environ.get("MONSTER_IDLE_TIMEOUT", "0")))

_DRIVE_PROGRESS_SYNC_LOCK = threading.Lock()
_DRIVE_PROGRESS_LAST_STATE: dict[str, tuple[float, str, str, str]] = {}


def _drive_progress_throttle_sec() -> float:
    try:
        return max(0.0, float(os.environ.get("MONSTER_DRIVE_PROGRESS_THROTTLE_SEC", str(DEFAULT_DRIVE_PROGRESS_THROTTLE_SEC))))
    except Exception:
        return DEFAULT_DRIVE_PROGRESS_THROTTLE_SEC


def _reset_progress_throttle_cache() -> None:
    with _DRIVE_PROGRESS_SYNC_LOCK:
        _DRIVE_PROGRESS_LAST_STATE.clear()


def _progress_content_fingerprint(payload: dict[str, Any]) -> str:
    """Stable content signature ignoring timestamps and live telemetry jitter."""
    stable = {
        k: payload.get(k)
        for k in (
            "monster_id",
            "job_id",
            "job_type",
            "stage",
            "stage_display",
            "status",
            "detail",
            "overall_pct",
            "stage_pct",
            "eta_str",
            "error",
            "failure_code",
            "interrupted",
            "cancel_requested",
            "cancel_confirmed",
            "cancel_note",
            "epoch",
            "epochs",
            "completed_batches",
            "batches_per_epoch",
            "review_status",
            "seq",
        )
    }
    return json.dumps(stable, sort_keys=True, ensure_ascii=False, default=str)


def save_stage_state(monster_id: str, stage: str, meta: dict[str, Any]) -> None:
    """Persists atomic checkpoint state to Google Drive so preempted sessions resume cleanly."""
    state_file = DRIVE_ROOT / "monsters" / monster_id / "stage_state.json"
    state_file.parent.mkdir(parents=True, exist_ok=True)
    current = {}
    if state_file.exists():
        try:
            current = json.loads(state_file.read_text(encoding="utf-8"))
        except Exception:
            current = {}
    current[stage] = {"updated_at": time.time(), **meta}
    atomic_write_json(state_file, current)


def write_task_progress(
    monster_id: str | None = None,
    stage: str = "idle",
    stage_display: str = "就绪",
    status: str = "idle",
    detail: str = "",
    epochs: int | None = None,
    extra: dict[str, Any] | None = None,
    *,
    job_id: str | None = None,
    job_type: str | None = None,
    overall_pct: float | None = None,
    eta_str: str | None = None,
    error: str | None = None,
    failure_code: str | None = None,
    interrupted: bool = False,
    cancel_requested: bool = False,
    cancel_confirmed: bool = False,
    cancel_note: str | None = None,
    worker_busy: bool | None = None,
    started_at: str | None = None,
    started_unix: float | None = None,
    finished_at: str | None = None,
    finished_unix: float | None = None,
    update_global: bool = True,
    force_drive_sync: bool | None = None,
    allow_telemetry_subprocess: bool = False,
    review_status: str | None = None,
    seq: int | None = None,
) -> dict[str, Any]:
    now = time.time()
    stamp = now_taipei_str()
    # Non-blocking cached telemetry on routine/control progress writes (Q4 & Q10).
    telemetry = query_gpu_telemetry(allow_subprocess=allow_telemetry_subprocess)
    busy_flag = GUARD.busy if worker_busy is None else bool(worker_busy)
    worker_state = "BUSY" if busy_flag else "READY"
    mid = str(monster_id or "").strip()
    jid = str(job_id or "").strip()
    jtype = str(job_type or "").strip()
    payload: dict[str, Any] = {
        "schema_version": PROGRESS_SCHEMA_VERSION,
        "monster_id": mid,
        "job_id": jid,
        "job_type": jtype,
        "worker_boot_id": WORKER_BOOT_ID,
        "worker_state": worker_state,
        "worker_busy": busy_flag,
        "stage": stage,
        "stage_display": stage_display or stage_display_for(stage),
        "status": status,
        "job_status": status,
        "detail": detail,
        "epochs": int(epochs or 0),
        "gpu": telemetry,
        "telemetry_age_sec": telemetry.get("telemetry_age_sec"),
        "updated_unix": now,
        "updated_at": stamp,
        "interrupted": bool(interrupted),
        "cancel_requested": bool(cancel_requested),
        "cancel_confirmed": bool(cancel_confirmed),
    }
    if seq is not None:
        payload["seq"] = int(seq)
    if review_status is not None:
        payload["review_status"] = review_status
    if overall_pct is not None:
        rounded = round(float(overall_pct), 1)
        payload["overall_pct"] = rounded
        payload["stage_pct"] = rounded
    if eta_str is not None:
        payload["eta_str"] = eta_str
    if error:
        payload["error"] = str(error)
    if failure_code:
        payload["failure_code"] = str(failure_code)
    if cancel_note:
        payload["cancel_note"] = str(cancel_note)
    if started_at:
        payload["started_at"] = started_at
    if started_unix is not None:
        payload["started_unix"] = float(started_unix)
        payload["stage_started_unix"] = float(started_unix)
    if finished_at:
        payload["finished_at"] = finished_at
    if finished_unix is not None:
        payload["finished_unix"] = float(finished_unix)
    if extra:
        payload.update(extra)

    local_targets: list[Path] = []
    drive_targets: list[Path] = []
    if update_global:
        local_targets.append(WORK_ROOT / "runtime" / "current_task_progress.json")
        drive_targets.append(DRIVE_ROOT / "runtime" / "current_task_progress.json")
    if mid:
        local_targets.append(WORK_ROOT / "work" / mid / "task_progress.json")
        drive_targets.append(DRIVE_ROOT / "monsters" / mid / "task_progress.json")

    local_targets = dedupe_paths_preserve_order(local_targets)
    drive_targets = dedupe_paths_preserve_order(drive_targets)

    # Decide whether Drive sync should flush now (Q10: immediate on stage/status/error/cancel/terminal,
    # throttled by 2-5s for routine unchanged/same-stage running updates).
    cache_key = f"{DRIVE_ROOT}::{mid}::{jid}"
    fp = _progress_content_fingerprint(payload)
    immediate_event = bool(
        force_drive_sync is True
        or status in TERMINAL_STATUSES
        or status in ("cancelling", "idle")
        or bool(error)
        or bool(interrupted)
        or bool(cancel_requested)
        or bool(cancel_confirmed)
    )
    should_sync_drive = immediate_event
    throttle_sec = _drive_progress_throttle_sec()
    if not should_sync_drive and force_drive_sync is not False:
        with _DRIVE_PROGRESS_SYNC_LOCK:
            prev = _DRIVE_PROGRESS_LAST_STATE.get(cache_key)
        if prev is None:
            should_sync_drive = True
        else:
            prev_ts, prev_stage, prev_status, prev_fp = prev
            if stage != prev_stage or status != prev_status:
                should_sync_drive = True
            elif fp != prev_fp and (now - prev_ts) >= throttle_sec:
                should_sync_drive = True
            else:
                should_sync_drive = False

    if should_sync_drive:
        payload["drive_synced_unix"] = now
    else:
        with _DRIVE_PROGRESS_SYNC_LOCK:
            prev = _DRIVE_PROGRESS_LAST_STATE.get(cache_key)
        if prev is not None:
            payload["drive_synced_unix"] = prev[0]

    local_ok_count = 0
    for target in local_targets:
        if atomic_write_json(target, payload):
            local_ok_count += 1

    drive_ok_count = 0
    if should_sync_drive:
        for target in drive_targets:
            if atomic_write_json(target, payload):
                drive_ok_count += 1
        if drive_ok_count > 0 or not drive_targets:
            with _DRIVE_PROGRESS_SYNC_LOCK:
                _DRIVE_PROGRESS_LAST_STATE[cache_key] = (now, stage, status, fp)

    payload["_write_meta"] = {
        "local_targets": len(local_targets),
        "local_ok": local_ok_count,
        "drive_synced": should_sync_drive,
        "drive_targets": len(drive_targets),
        "drive_ok": drive_ok_count,
    }
    return payload


ASYNC_JOB_LOCK = threading.Lock()
ASYNC_JOBS: dict[str, dict[str, Any]] = {}
ASYNC_CANCEL_CTXS: dict[str, JobCancelContext] = {}

_ORDERED_PERSIST_LOCK = threading.Lock()
_PERSIST_HIGH_WATER: dict[str, tuple[int, int, bool]] = {}
_PENDING_DRIVE_SYNC_JOBS: set[str] = set()
_ORDERED_QUEUE_LOCK = threading.Lock()
_ORDERED_QUEUE_COND = threading.Condition(_ORDERED_QUEUE_LOCK)
_ORDERED_QUEUE: deque[Any] = deque()
_ORDERED_WRITER_STARTED = False


def _ordered_writer_loop() -> None:
    while True:
        with _ORDERED_QUEUE_COND:
            while not _ORDERED_QUEUE:
                _ORDERED_QUEUE_COND.wait(timeout=1.0)
            task_fn = _ORDERED_QUEUE.popleft()
        try:
            task_fn()
        except Exception:
            pass
        finally:
            with _ORDERED_QUEUE_COND:
                _ORDERED_QUEUE_COND.notify_all()


def _ensure_ordered_writer_started() -> None:
    global _ORDERED_WRITER_STARTED
    with _ORDERED_QUEUE_LOCK:
        if not _ORDERED_WRITER_STARTED:
            _ORDERED_WRITER_STARTED = True
            threading.Thread(target=_ordered_writer_loop, daemon=True, name="monster-ordered-persist").start()


def _enqueue_ordered_task(task_fn: Any) -> None:
    _ensure_ordered_writer_started()
    with _ORDERED_QUEUE_COND:
        _ORDERED_QUEUE.append(task_fn)
        _ORDERED_QUEUE_COND.notify()


def _flush_ordered_writer(timeout: float = 5.0) -> bool:
    deadline = time.time() + max(0.05, float(timeout))
    done_ev = threading.Event()
    _enqueue_ordered_task(done_ev.set)
    return done_ev.wait(timeout=max(0.05, deadline - time.time()))


def _bump_job_seq(rec: dict[str, Any]) -> int:
    rec["attempt"] = max(1, int(rec.get("attempt") or 1))
    seq = int(rec.get("seq") or 0) + 1
    rec["seq"] = seq
    return seq


def _job_file_paths(job_id: str) -> list[Path]:
    safe_id = Path(str(job_id).strip()).name
    return [
        WORK_ROOT / "runtime" / "jobs" / f"{safe_id}.json",
        DRIVE_ROOT / "runtime" / "jobs" / f"{safe_id}.json",
    ]


def _jobs_index_paths() -> list[Path]:
    return [
        WORK_ROOT / "runtime" / "jobs_index.json",
        DRIVE_ROOT / "runtime" / "jobs_index.json",
    ]


def _idempotency_composite_key(job_type: str, monster_id: str, idempotency_key: str) -> str:
    return f"{job_type}::{monster_id}::{idempotency_key}"


def _snapshot_async_job(rec: dict[str, Any], *, deduplicated: bool = False) -> dict[str, Any]:
    stage = rec.get("stage") or ("queued" if rec["status"] == "queued" else rec["job_type"])
    pct = round(float(rec.get("overall_pct") or 0.0), 1)
    snap: dict[str, Any] = {
        "schema_version": PROGRESS_SCHEMA_VERSION,
        "job_id": rec["job_id"],
        "job_type": rec["job_type"],
        "monster_id": rec["monster_id"],
        "attempt": max(1, int(rec.get("attempt") or 1)),
        "seq": int(rec.get("seq") or 0),
        "status": rec["status"],
        "job_status": rec["status"],
        "stage": stage,
        "stage_display": rec.get("stage_display") or stage_display_for(stage),
        "stage_pct": pct,
        "overall_pct": pct,
        "review_status": rec.get("review_status") or (
            "pending"
            if stage in ("stage1_completed", "awaiting_exam_review", "awaiting_reexam_review", "reexam_verification_incomplete")
            else "not_required"
        ),
        "detail": rec.get("detail") or "",
        "eta_str": rec.get("eta_str") or "",
        "cancel_requested": bool(rec.get("cancel_requested", False)),
        "cancel_confirmed": bool(rec.get("cancel_confirmed", False)),
        "cancel_ack": rec.get("cancel_ack"),
        "cancel_phase": rec.get("cancel_phase"),
        "cancel_note": rec.get("cancel_note"),
        "interrupted": bool(rec.get("interrupted", False)),
        "failure_code": rec.get("failure_code"),
        "idempotency_key": rec.get("idempotency_key"),
        "sync_mode": bool(rec.get("sync_mode", False)),
        "worker_boot_id": rec.get("worker_boot_id") or WORKER_BOOT_ID,
        "created_at": rec["created_at"],
        "created_unix": rec.get("created_unix"),
        "started_at": rec.get("started_at"),
        "started_unix": rec.get("started_unix"),
        "finished_at": rec.get("finished_at"),
        "finished_unix": rec.get("finished_unix"),
        "updated_at": rec.get("updated_at") or rec["created_at"],
        "updated_unix": rec.get("updated_unix") or rec.get("created_unix") or time.time(),
        "result": rec.get("result"),
        "error": rec.get("error"),
    }
    if rec.get("persistence") is not None:
        snap["persistence"] = rec["persistence"]
    if rec.get("warnings"):
        snap["warnings"] = list(rec["warnings"])
    if deduplicated:
        snap["deduplicated"] = True
    return snap


def _job_summary_from_snap(snap: dict[str, Any]) -> dict[str, Any]:
    return {
        "job_id": snap["job_id"],
        "job_type": snap["job_type"],
        "monster_id": snap["monster_id"],
        "attempt": snap.get("attempt", 1),
        "seq": snap.get("seq", 0),
        "status": snap["status"],
        "stage": snap["stage"],
        "stage_display": snap["stage_display"],
        "overall_pct": snap["overall_pct"],
        "interrupted": snap["interrupted"],
        "cancel_requested": snap["cancel_requested"],
        "cancel_confirmed": snap["cancel_confirmed"],
        "idempotency_key": snap["idempotency_key"],
        "worker_boot_id": snap["worker_boot_id"],
        "created_at": snap["created_at"],
        "started_at": snap["started_at"],
        "finished_at": snap["finished_at"],
        "updated_at": snap["updated_at"],
        "updated_unix": snap["updated_unix"],
        "error": snap["error"],
    }


def _load_jobs_index() -> dict[str, Any]:
    best: dict[str, Any] = {"schema_version": PROGRESS_SCHEMA_VERSION, "jobs": {}, "idempotency": {}}
    best_ts = -1.0
    for path in _jobs_index_paths():
        data, _ = read_json_with_diagnostics(path)
        if data and isinstance(data.get("jobs"), dict):
            ts = float(data.get("updated_unix") or 0.0)
            if ts >= best_ts:
                best = {
                    "schema_version": PROGRESS_SCHEMA_VERSION,
                    "jobs": dict(data.get("jobs") or {}),
                    "idempotency": dict(data.get("idempotency") or {}),
                }
                best_ts = ts
    return best


def _persist_job_record(
    rec: dict[str, Any],
    *,
    work_root: Path | None = None,
    drive_root: Path | None = None,
    writer_fn: Any | None = None,
    allow_stale_overwrite: bool = False,
) -> dict[str, Any]:
    """Persists job snapshot and index to local WORK & Drive, returning explicit durability status (Q2/Q4)."""
    snap = _snapshot_async_job(rec)
    jid = str(snap["job_id"])
    attempt = int(snap.get("attempt") or 1)
    seq = int(snap.get("seq") or 0)
    is_term = snap["status"] in TERMINAL_STATUSES
    w_root = work_root if work_root is not None else WORK_ROOT
    d_root = drive_root if drive_root is not None else DRIVE_ROOT
    write_fn = writer_fn if writer_fn is not None else atomic_write_json

    local_job_path = w_root / "runtime" / "jobs" / f"{Path(jid).name}.json"
    drive_job_path = d_root / "runtime" / "jobs" / f"{Path(jid).name}.json"
    local_idx_path = w_root / "runtime" / "jobs_index.json"
    drive_idx_path = d_root / "runtime" / "jobs_index.json"

    with _ORDERED_PERSIST_LOCK:
        hw = _PERSIST_HIGH_WATER.get(jid)
        if not allow_stale_overwrite and hw is not None:
            hw_att, hw_seq, hw_term = hw
            # Prevent delayed non-terminal/older-seq write from overwriting newer or terminal state.
            if (attempt < hw_att) or (attempt == hw_att and hw_term and not is_term) or (
                attempt == hw_att and seq > 0 and hw_seq > 0 and seq < hw_seq
            ):
                return {
                    "ok": True,
                    "skipped_stale": True,
                    "durability": "skipped_stale",
                    "local_ok": True,
                    "drive_ok": True,
                    "job_local_ok": True,
                    "job_drive_ok": True,
                    "index_local_ok": True,
                    "index_drive_ok": True,
                    "pending_sync": [],
                    "warnings": [],
                }

        job_local_ok = bool(write_fn(local_job_path, snap))
        job_drive_ok = bool(write_fn(drive_job_path, snap))

        idx = _load_jobs_index()
        idx["jobs"][jid] = _job_summary_from_snap(snap)
        if snap.get("idempotency_key"):
            comp = _idempotency_composite_key(snap["job_type"], snap["monster_id"], str(snap["idempotency_key"]))
            idx["idempotency"][comp] = jid
        idx["updated_unix"] = time.time()
        idx["updated_at"] = now_taipei_str()

        index_local_ok = bool(write_fn(local_idx_path, idx))
        index_drive_ok = bool(write_fn(drive_idx_path, idx))

        local_ok = job_local_ok
        drive_ok = job_drive_ok
        ok = local_ok or drive_ok
        if ok:
            prev_att, prev_seq, prev_term = _PERSIST_HIGH_WATER.get(jid, (0, 0, False))
            if attempt > prev_att or seq >= prev_seq or is_term:
                _PERSIST_HIGH_WATER[jid] = (max(attempt, prev_att), max(seq, prev_seq), prev_term or is_term)

    pending_sync: list[str] = []
    warnings: list[str] = []
    if not job_local_ok:
        pending_sync.append("local_job")
    if not job_drive_ok:
        pending_sync.append("drive_job")
    if not index_local_ok:
        pending_sync.append("local_index")
    if not index_drive_ok:
        pending_sync.append("drive_index")

    if local_ok and drive_ok:
        durability = "both"
        _PENDING_DRIVE_SYNC_JOBS.discard(jid)
    elif local_ok and not drive_ok:
        durability = "local_only"
        _PENDING_DRIVE_SYNC_JOBS.add(jid)
        warnings.append(f"Drive 持久化失败（已落盘本地 WORK，待补传：{pending_sync}）。")
    elif drive_ok and not local_ok:
        durability = "drive_only"
        warnings.append(f"本地 WORK 持久化失败（已落盘 Drive，待补传：{pending_sync}）。")
    else:
        durability = "failed"
        _PENDING_DRIVE_SYNC_JOBS.add(jid)
        warnings.append("警告：本地 WORK 与 Google Drive 作业持久化均失败，存在重启丢失或状态漂移风险！")

    return {
        "ok": ok,
        "skipped_stale": False,
        "durability": durability,
        "local_ok": local_ok,
        "drive_ok": drive_ok,
        "job_local_ok": job_local_ok,
        "job_drive_ok": job_drive_ok,
        "index_local_ok": index_local_ok,
        "index_drive_ok": index_drive_ok,
        "pending_sync": pending_sync,
        "warnings": warnings,
    }


def _check_boot_exclusivity(exclusive_boot: bool | None = None) -> tuple[bool, str | None]:
    """Verifies whether the current WORKER_BOOT_ID has exclusive ownership over persisted state (Q2)."""
    if exclusive_boot is not None:
        return bool(exclusive_boot), (None if exclusive_boot else "caller_marked_non_exclusive")
    reg_path = DRIVE_ROOT / "runtime" / "endpoint_registry.json"
    reg, _ = read_json_with_diagnostics(reg_path)
    if reg:
        reg_status = str(reg.get("status") or "").upper()
        reg_boot = str(reg.get("worker_boot_id") or "").strip()
        if reg_status == "ONLINE" and reg_boot and reg_boot != WORKER_BOOT_ID:
            hb_ts = float(reg.get("last_heartbeat_unix") or reg.get("started_at") or 0.0)
            age = time.time() - hb_ts if hb_ts > 0 else 0.0
            if hb_ts > 0 and age < 300.0:
                return False, f"active_other_worker_boot:{reg_boot}:age={age:.1f}s"
    return True, None


def _reconcile_job_if_stale_boot(rec: dict[str, Any], *, exclusive: bool = True) -> bool:
    """Marks active jobs from an older Worker boot as interrupted failures (only when exclusive)."""
    if rec.get("status") not in ACTIVE_STATUSES:
        return False
    if rec.get("worker_boot_id") == WORKER_BOOT_ID:
        return False
    if not exclusive:
        return False
    now = time.time()
    _bump_job_seq(rec)
    rec["status"] = "failed"
    rec["interrupted"] = True
    rec["failure_code"] = "worker_restarted"
    rec["cancel_confirmed"] = False
    rec["error"] = (
        "Worker 在任务执行期间重启或断开连接，执行端未能确认完成；"
        "请勿视作成功，核实 Drive 产物后再决定是否重新提交。"
    )
    rec["detail"] = "任务因 Worker 重启而中断（未确认完成）"
    rec["eta_str"] = "运行中断"
    rec["finished_at"] = now_taipei_iso()
    rec["finished_unix"] = now
    rec["updated_at"] = now_taipei_str()
    rec["updated_unix"] = now
    persist_res = _persist_job_record(rec)
    rec["persistence"] = persist_res
    return True


def _read_job_copies(job_id: str) -> tuple[dict[str, Any] | None, dict[str, Any] | None, list[str]]:
    """Reads BOTH local WORK and Drive job files without any side effects."""
    diagnostics: list[str] = []
    local_p, drive_p = _job_file_paths(job_id)
    local_rec, local_err = read_json_with_diagnostics(local_p)
    if local_err:
        diagnostics.append(f"local:{local_err}")
    drive_rec, drive_err = read_json_with_diagnostics(drive_p)
    if drive_err:
        diagnostics.append(f"drive:{drive_err}")
    return local_rec, drive_rec, diagnostics


def _load_persisted_job(job_id: str, *, reconcile_stale: bool = True) -> dict[str, Any] | None:
    local_rec, drive_rec, _ = _read_job_copies(job_id)
    sel = select_authoritative_job_record([local_rec, drive_rec], job_id=job_id)
    best = sel["record"]
    if best is None:
        return None
    if sel["conflict"]:
        best["warnings"] = list(sel["warnings"])
        return best
    if reconcile_stale:
        exclusive, _ = _check_boot_exclusivity()
        _reconcile_job_if_stale_boot(best, exclusive=exclusive)
    return best


def rebuild_jobs_index() -> dict[str, Any]:
    """Rebuilds jobs_index.json purely from authoritative individual job files across WORK and Drive (Q2)."""
    job_ids: set[str] = set()
    for jobs_dir in (WORK_ROOT / "runtime" / "jobs", DRIVE_ROOT / "runtime" / "jobs"):
        if not jobs_dir.is_dir():
            continue
        for jf in jobs_dir.glob("*.json"):
            data, _ = read_json_with_diagnostics(jf)
            if data and data.get("job_id"):
                job_ids.add(str(data["job_id"]).strip())

    rebuilt_jobs: dict[str, Any] = {}
    rebuilt_idem: dict[str, str] = {}
    quarantined: list[str] = []
    for jid in sorted(job_ids):
        local_rec, drive_rec, _ = _read_job_copies(jid)
        sel = select_authoritative_job_record([local_rec, drive_rec], job_id=jid)
        rec = sel["record"]
        if rec is None:
            continue
        if sel["conflict"]:
            quarantined.append(jid)
        snap = _snapshot_async_job(rec)
        rebuilt_jobs[jid] = _job_summary_from_snap(snap)
        if snap.get("idempotency_key"):
            comp = _idempotency_composite_key(snap["job_type"], snap["monster_id"], str(snap["idempotency_key"]))
            rebuilt_idem[comp] = jid

    idx = {
        "schema_version": PROGRESS_SCHEMA_VERSION,
        "jobs": rebuilt_jobs,
        "idempotency": rebuilt_idem,
        "updated_unix": time.time(),
        "updated_at": now_taipei_str(),
        "rebuilt_from_job_files": True,
    }
    local_idx_path, drive_idx_path = _jobs_index_paths()
    local_ok = bool(atomic_write_json(local_idx_path, idx))
    drive_ok = bool(atomic_write_json(drive_idx_path, idx))
    return {
        "ok": local_ok or drive_ok,
        "local_ok": local_ok,
        "drive_ok": drive_ok,
        "job_count": len(rebuilt_jobs),
        "quarantined_jobs": quarantined,
        "index": idx,
    }


def _find_job_by_idempotency_unlocked(job_type: str, monster_id: str, idempotency_key: str) -> dict[str, Any] | None:
    exclusive, _ = _check_boot_exclusivity()
    for rec in ASYNC_JOBS.values():
        if (
            rec.get("job_type") == job_type
            and rec.get("monster_id") == monster_id
            and rec.get("idempotency_key") == idempotency_key
        ):
            _reconcile_job_if_stale_boot(rec, exclusive=exclusive)
            return rec

    idx = _load_jobs_index()
    comp = _idempotency_composite_key(job_type, monster_id, idempotency_key)
    jid = idx.get("idempotency", {}).get(comp)
    if jid:
        loaded = _load_persisted_job(str(jid))
        if loaded is not None:
            ASYNC_JOBS[str(jid)] = loaded
            return loaded

    candidate_jids: set[str] = set()
    for jobs_dir in (WORK_ROOT / "runtime" / "jobs", DRIVE_ROOT / "runtime" / "jobs"):
        if not jobs_dir.is_dir():
            continue
        for jf in jobs_dir.glob("*.json"):
            data, _ = read_json_with_diagnostics(jf)
            if (
                data
                and data.get("job_id")
                and data.get("job_type") == job_type
                and data.get("monster_id") == monster_id
                and data.get("idempotency_key") == idempotency_key
            ):
                candidate_jids.add(str(data["job_id"]).strip())
    for cid in sorted(candidate_jids):
        loaded = _load_persisted_job(cid)
        if loaded is not None:
            ASYNC_JOBS[cid] = loaded
            return loaded
    return None


def _list_recent_jobs(monster_id: str | None = None, limit: int = 10) -> list[dict[str, Any]]:
    by_id: dict[str, dict[str, Any]] = {}
    idx = _load_jobs_index()
    for jid, summary in (idx.get("jobs") or {}).items():
        if isinstance(summary, dict):
            by_id[str(jid)] = dict(summary)
    with ASYNC_JOB_LOCK:
        for jid, rec in ASYNC_JOBS.items():
            snap = _snapshot_async_job(rec)
            by_id[jid] = _job_summary_from_snap(snap)
    reconciled: list[dict[str, Any]] = []
    for jid, item in by_id.items():
        if item.get("status") in ACTIVE_STATUSES and item.get("worker_boot_id") != WORKER_BOOT_ID:
            loaded = _load_persisted_job(jid)
            if loaded is not None:
                item = {
                    **item,
                    "status": loaded["status"],
                    "interrupted": loaded.get("interrupted", False),
                    "error": loaded.get("error"),
                    "finished_at": loaded.get("finished_at"),
                    "updated_at": loaded.get("updated_at"),
                    "updated_unix": loaded.get("updated_unix"),
                }
        if monster_id and item.get("monster_id") != monster_id:
            continue
        reconciled.append(item)
    reconciled.sort(key=lambda x: float(x.get("updated_unix") or 0.0), reverse=True)
    return reconciled[:limit]


def reconcile_persisted_state_on_startup(*, exclusive_boot: bool | None = None) -> dict[str, Any]:
    """Reconciles persisted job & progress copies on startup without losing Drive/local terminal records (Q2).

    Phase 1: Read-only scan across WORK & Drive to collect unique job_ids (ZERO writes during scan!).
    Phase 2: Read BOTH copies for every job_id and run pure authoritative selector.
    Phase 3: Only after confirming new-boot exclusivity, sync authoritative terminal copies and mark
             old-boot non-terminal jobs as interrupted; conflicting terminal copies are quarantined.
    """
    exclusive, excl_reason = _check_boot_exclusivity(exclusive_boot)
    warnings: list[str] = []
    if not exclusive:
        warnings.append(
            f"未确认新实例独占权 ({excl_reason})，启动对账进入只读模式：禁止将旧 boot 活动作业改写为 interrupted，请人工核实是否双实例同时在线。"
        )

    # Phase 1: Pure read-only discovery of all job_ids across both roots (no writes!).
    discovered_ids: set[str] = set()
    for jobs_dir in (WORK_ROOT / "runtime" / "jobs", DRIVE_ROOT / "runtime" / "jobs"):
        if not jobs_dir.is_dir():
            continue
        for jf in jobs_dir.glob("*.json"):
            data, _ = read_json_with_diagnostics(jf)
            if data and data.get("job_id"):
                discovered_ids.add(str(data["job_id"]).strip())

    interrupted_jobs: list[str] = []
    preserved_terminal_jobs: list[str] = []
    quarantined_jobs: list[str] = []
    unreconciled_active_jobs: list[str] = []

    # Phase 2 & 3: Read BOTH copies completely before any decision or write.
    for jid in sorted(discovered_ids):
        local_rec, drive_rec, _ = _read_job_copies(jid)
        sel = select_authoritative_job_record([local_rec, drive_rec], job_id=jid)
        auth_rec = sel["record"]
        if auth_rec is None:
            continue
        warnings.extend(sel["warnings"])

        if sel["conflict"]:
            quarantined_jobs.append(jid)
            with ASYNC_JOB_LOCK:
                ASYNC_JOBS[jid] = dict(auth_rec)
            continue

        if auth_rec.get("status") in TERMINAL_STATUSES:
            preserved_terminal_jobs.append(jid)
            with ASYNC_JOB_LOCK:
                ASYNC_JOBS[jid] = dict(auth_rec)
            # Converge stale or missing mirror copy back to the authoritative terminal record.
            if exclusive:
                local_status = (local_rec or {}).get("status")
                drive_status = (drive_rec or {}).get("status")
                if local_status != auth_rec.get("status") or drive_status != auth_rec.get("status"):
                    _persist_job_record(auth_rec, allow_stale_overwrite=True)
            continue

        if auth_rec.get("status") in ACTIVE_STATUSES and auth_rec.get("worker_boot_id") != WORKER_BOOT_ID:
            if exclusive:
                if _reconcile_job_if_stale_boot(auth_rec, exclusive=True):
                    interrupted_jobs.append(jid)
                    with ASYNC_JOB_LOCK:
                        ASYNC_JOBS[jid] = auth_rec
            else:
                unreconciled_active_jobs.append(jid)
                with ASYNC_JOB_LOCK:
                    ASYNC_JOBS[jid] = dict(auth_rec)
        else:
            with ASYNC_JOB_LOCK:
                ASYNC_JOBS[jid] = dict(auth_rec)

    # Rebuild jobs_index.json from authoritative job files when exclusive.
    index_rebuild_result: dict[str, Any] | None = None
    if exclusive and discovered_ids:
        index_rebuild_result = rebuild_jobs_index()

    # Reconcile global current_task_progress.json without wiping terminal results or writing in read-only mode.
    latest_global: dict[str, Any] | None = None
    latest_ts = -1.0
    for p in (WORK_ROOT / "runtime" / "current_task_progress.json", DRIVE_ROOT / "runtime" / "current_task_progress.json"):
        data, _ = read_json_with_diagnostics(p)
        if data:
            ts = float(data.get("updated_unix") or 0.0)
            if ts >= latest_ts:
                latest_global = data
                latest_ts = ts

    if exclusive:
        if latest_global is None:
            write_task_progress(
                stage="idle",
                stage_display="就绪（等待任务）",
                status="idle",
                detail="Worker 正在运行并监听请求，随时可提交新任务。",
                overall_pct=0.0,
                eta_str="等待任务",
                worker_busy=False,
                force_drive_sync=True,
            )
        elif latest_global.get("status") in ACTIVE_STATUSES and latest_global.get("worker_boot_id") != WORKER_BOOT_ID:
            mid = str(latest_global.get("monster_id") or "").strip() or None
            jid = str(latest_global.get("job_id") or "").strip() or None
            authoritative_job = _load_persisted_job(jid, reconcile_stale=False) if jid else None
            if authoritative_job is not None and authoritative_job.get("status") == "conflict_quarantined":
                pass  # Keep quarantined untouched
            elif authoritative_job is not None and authoritative_job.get("status") in TERMINAL_STATUSES:
                write_task_progress(
                    monster_id=authoritative_job.get("monster_id") or mid,
                    job_id=jid,
                    job_type=str(authoritative_job.get("job_type") or ""),
                    stage=str(authoritative_job.get("stage") or "idle"),
                    stage_display=str(authoritative_job.get("stage_display") or stage_display_for(str(authoritative_job.get("stage") or "idle"))),
                    status=str(authoritative_job["status"]),
                    detail=str(authoritative_job.get("detail") or ""),
                    overall_pct=float(authoritative_job.get("overall_pct") or 0.0),
                    eta_str=str(authoritative_job.get("eta_str") or ""),
                    error=authoritative_job.get("error"),
                    failure_code=authoritative_job.get("failure_code"),
                    interrupted=bool(authoritative_job.get("interrupted", False)),
                    cancel_requested=bool(authoritative_job.get("cancel_requested", False)),
                    cancel_confirmed=bool(authoritative_job.get("cancel_confirmed", False)),
                    cancel_note=authoritative_job.get("cancel_note"),
                    worker_busy=False,
                    started_at=authoritative_job.get("started_at"),
                    started_unix=authoritative_job.get("started_unix"),
                    finished_at=authoritative_job.get("finished_at"),
                    finished_unix=authoritative_job.get("finished_unix"),
                    force_drive_sync=True,
                )
            else:
                write_task_progress(
                    monster_id=mid,
                    job_id=jid,
                    job_type=str(latest_global.get("job_type") or ""),
                    stage=str(latest_global.get("stage") or "idle"),
                    stage_display=str(latest_global.get("stage_display") or stage_display_for(str(latest_global.get("stage") or "idle"))),
                    status="failed",
                    detail="任务因 Worker 重启而中断（未确认完成），请核实产物后决定是否重提。",
                    overall_pct=float(latest_global.get("overall_pct") or 0.0),
                    eta_str="运行中断",
                    error="Worker 在任务执行期间重启或断连，任务未确认完成；请勿视作成功。",
                    failure_code="worker_restarted",
                    interrupted=True,
                    worker_busy=False,
                    started_at=latest_global.get("started_at"),
                    started_unix=latest_global.get("started_unix"),
                    finished_at=now_taipei_iso(),
                    finished_unix=time.time(),
                    force_drive_sync=True,
                )
        else:
            preserved = dict(latest_global)
            preserved["schema_version"] = PROGRESS_SCHEMA_VERSION
            preserved["worker_boot_id"] = WORKER_BOOT_ID
            preserved["worker_state"] = "BUSY" if GUARD.busy else "READY"
            preserved["worker_busy"] = bool(GUARD.busy)
            for target in dedupe_paths_preserve_order([
                WORK_ROOT / "runtime" / "current_task_progress.json",
                DRIVE_ROOT / "runtime" / "current_task_progress.json",
            ]):
                atomic_write_json(target, preserved)

    return {
        "worker_boot_id": WORKER_BOOT_ID,
        "exclusive_boot": exclusive,
        "read_only": not exclusive,
        "interrupted_jobs": interrupted_jobs,
        "preserved_terminal_jobs": preserved_terminal_jobs,
        "quarantined_jobs": quarantined_jobs,
        "unreconciled_active_jobs": unreconciled_active_jobs,
        "index_rebuilt": index_rebuild_result,
        "warnings": warnings,
    }


def _update_job_progress_record(
    job_id: str | None,
    *,
    stage: str,
    stage_display: str,
    status: str,
    detail: str,
    overall_pct: float | None = None,
    eta_str: str | None = None,
    error: str | None = None,
    failure_code: str | None = None,
    cancel_confirmed: bool | None = None,
    cancel_note: str | None = None,
    review_status: str | None = None,
) -> dict[str, Any] | None:
    if not job_id:
        return None
    with ASYNC_JOB_LOCK:
        rec = ASYNC_JOBS.get(job_id)
        if rec is None:
            return None
        if rec.get("status") in TERMINAL_STATUSES:
            return None
        _bump_job_seq(rec)
        rec["stage"] = stage
        rec["stage_display"] = stage_display
        if status == "running" and rec.get("cancel_requested"):
            rec["status"] = "cancelling"
        else:
            rec["status"] = status
        rec["detail"] = detail
        if overall_pct is not None:
            rec["overall_pct"] = round(float(overall_pct), 1)
        if eta_str is not None:
            rec["eta_str"] = eta_str
        if error is not None:
            rec["error"] = error
        if failure_code is not None:
            rec["failure_code"] = failure_code
        if cancel_confirmed is not None:
            rec["cancel_confirmed"] = bool(cancel_confirmed)
        if cancel_note is not None:
            rec["cancel_note"] = cancel_note
        if review_status is not None:
            rec["review_status"] = review_status
        rec["updated_at"] = now_taipei_str()
        rec["updated_unix"] = time.time()
        snap_copy = dict(rec)
    persist_res = _persist_job_record(snap_copy)
    with ASYNC_JOB_LOCK:
        if job_id in ASYNC_JOBS:
            ASYNC_JOBS[job_id]["persistence"] = persist_res
    return persist_res


def _create_sync_job_record(job_type: str, monster_id: str) -> str:
    now = time.time()
    job_id = f"msync_{secrets.token_hex(8)}"
    rec: dict[str, Any] = {
        "job_id": job_id,
        "job_type": job_type,
        "monster_id": str(monster_id).strip(),
        "attempt": 1,
        "seq": 1,
        "payload": {},
        "status": "running",
        "stage": job_type,
        "stage_display": stage_display_for(job_type),
        "overall_pct": 0.0,
        "detail": "",
        "eta_str": "",
        "cancel_requested": False,
        "cancel_confirmed": False,
        "cancel_ack": None,
        "cancel_phase": None,
        "cancel_note": None,
        "interrupted": False,
        "failure_code": None,
        "idempotency_key": None,
        "sync_mode": True,
        "worker_boot_id": WORKER_BOOT_ID,
        "created_at": now_taipei_iso(),
        "created_unix": now,
        "started_at": now_taipei_iso(),
        "started_unix": now,
        "finished_at": None,
        "finished_unix": None,
        "updated_at": now_taipei_str(),
        "updated_unix": now,
        "result": None,
        "error": None,
    }
    cancel_ctx = JobCancelContext(job_id)
    with ASYNC_JOB_LOCK:
        ASYNC_JOBS[job_id] = rec
        ASYNC_CANCEL_CTXS[job_id] = cancel_ctx
        snap_copy = dict(rec)
    persist_res = _persist_job_record(snap_copy)
    with ASYNC_JOB_LOCK:
        if job_id in ASYNC_JOBS:
            ASYNC_JOBS[job_id]["persistence"] = persist_res
    return job_id


def _finalize_sync_job_record(
    job_id: str,
    *,
    status: str,
    stage: str,
    stage_display: str,
    detail: str,
    overall_pct: float,
    eta_str: str,
    result: Any = None,
    error: str | None = None,
    failure_code: str | None = None,
    cancel_confirmed: bool = False,
    review_status: str | None = None,
) -> dict[str, Any] | None:
    now = time.time()
    with ASYNC_JOB_LOCK:
        rec = ASYNC_JOBS.get(job_id)
        if rec is None:
            ASYNC_CANCEL_CTXS.pop(job_id, None)
            return None
        _bump_job_seq(rec)
        rec["status"] = status
        rec["stage"] = stage
        rec["stage_display"] = stage_display
        rec["detail"] = detail
        rec["overall_pct"] = round(float(overall_pct), 1)
        rec["eta_str"] = eta_str
        rec["result"] = result
        rec["error"] = error
        rec["failure_code"] = failure_code
        rec["cancel_confirmed"] = bool(cancel_confirmed)
        if status == "cancelled" and cancel_confirmed:
            rec["cancel_phase"] = "execution_confirmed"
        elif status == "completed" and rec.get("cancel_requested"):
            rec["cancel_phase"] = "completed_before_cancel"
            rec["cancel_ack"] = "completed_before_cancel"
        if review_status is not None:
            rec["review_status"] = review_status
        rec["finished_at"] = now_taipei_iso()
        rec["finished_unix"] = now
        rec["updated_at"] = now_taipei_str()
        rec["updated_unix"] = now
        snap_copy = dict(rec)
        ASYNC_CANCEL_CTXS.pop(job_id, None)
    persist_res = _persist_job_record(snap_copy)
    with ASYNC_JOB_LOCK:
        if job_id in ASYNC_JOBS:
            ASYNC_JOBS[job_id]["persistence"] = persist_res
            if not persist_res["ok"]:
                warns = list(ASYNC_JOBS[job_id].get("warnings") or [])
                warns.append("终态持久化双端失败，结果与幂等键保留在内存中，请核实磁盘与 Drive。")
                ASYNC_JOBS[job_id]["warnings"] = warns
    return persist_res


def _read_best_progress_snapshot(monster_id: str = "", job_id: str = "") -> dict[str, Any]:
    """Reads validated progress snapshot using the shared pure resolver in task_progress.py (Q5)."""
    mid = str(monster_id or "").strip()
    jid = str(job_id or "").strip()
    diagnostics: list[str] = []

    job_candidates: list[dict[str, Any]] = []
    if jid:
        with ASYNC_JOB_LOCK:
            mem_rec = ASYNC_JOBS.get(jid)
            if mem_rec is not None:
                job_candidates.append(_snapshot_async_job(mem_rec))
        local_rec, drive_rec, read_diags = _read_job_copies(jid)
        diagnostics.extend(read_diags)
        if local_rec is not None:
            job_candidates.append(local_rec)
        if drive_rec is not None:
            job_candidates.append(drive_rec)

    # Determine target monster for reading scoped task/training files without leaking across characters.
    probe_mid = mid
    if not probe_mid and job_candidates:
        sel_probe = select_authoritative_job_record(job_candidates, job_id=jid)
        if sel_probe["record"]:
            probe_mid = str(sel_probe["record"].get("monster_id") or "").strip()

    scoped_progress_candidates: list[dict[str, Any]] = []
    if probe_mid:
        for p in dedupe_paths_preserve_order([
            WORK_ROOT / "work" / probe_mid / "task_progress.json",
            DRIVE_ROOT / "monsters" / probe_mid / "task_progress.json",
        ]):
            cand, err = read_json_with_diagnostics(p)
            if err:
                diagnostics.append(err)
            if cand:
                scoped_progress_candidates.append(cand)

    global_progress_candidates: list[dict[str, Any]] = []
    for p in dedupe_paths_preserve_order([
        WORK_ROOT / "runtime" / "current_task_progress.json",
        DRIVE_ROOT / "runtime" / "current_task_progress.json",
    ]):
        cand, err = read_json_with_diagnostics(p)
        if err:
            diagnostics.append(err)
        if cand:
            global_progress_candidates.append(cand)

    if not probe_mid and global_progress_candidates:
        newest_g = max(global_progress_candidates, key=lambda d: float(d.get("updated_unix") or 0.0))
        probe_mid = str(newest_g.get("monster_id") or "").strip()

    # If scoped by monster_id only, also pull job_candidates for any referenced job_id so job owns terminal status.
    if not jid:
        ref_jids = {
            str(c.get("job_id") or "").strip()
            for c in (*scoped_progress_candidates, *global_progress_candidates)
            if c.get("job_id") and (not probe_mid or str(c.get("monster_id") or "").strip() == probe_mid)
        }
        for rjid in ref_jids:
            with ASYNC_JOB_LOCK:
                m_rec = ASYNC_JOBS.get(rjid)
                if m_rec is not None:
                    job_candidates.append(_snapshot_async_job(m_rec))
            l_rec, d_rec, r_diags = _read_job_copies(rjid)
            diagnostics.extend(r_diags)
            if l_rec is not None:
                job_candidates.append(l_rec)
            if d_rec is not None:
                job_candidates.append(d_rec)

    train_progress_candidates: list[dict[str, Any]] = []
    if probe_mid:
        for p in dedupe_paths_preserve_order([
            WORK_ROOT / "work" / probe_mid / "training_progress.json",
            DRIVE_ROOT / "monsters" / probe_mid / "training_progress.json",
        ]):
            cand, err = read_json_with_diagnostics(p)
            if err:
                diagnostics.append(err)
            if cand:
                train_progress_candidates.append(cand)

    worker_info = {
        "worker_state": "BUSY" if GUARD.busy else ("TERMINATING" if GUARD.shutdown_state == "TERMINATING" else "READY"),
        "worker_busy": bool(GUARD.busy),
        "worker_boot_id": WORKER_BOOT_ID,
        "worker_capabilities": dict(WORKER_CAPABILITIES),
        "idle_timeout_sec": GUARD.idle_timeout_sec,
        "online": not GUARD.stopped,
    }
    return resolve_progress_snapshot(
        monster_id=mid or None,
        job_id=jid or None,
        job_candidates=job_candidates,
        scoped_progress_candidates=scoped_progress_candidates,
        global_progress_candidates=global_progress_candidates,
        train_progress_candidates=train_progress_candidates,
        worker_info=worker_info,
        gpu_telemetry=query_gpu_telemetry(allow_subprocess=True),
        drive_root=DRIVE_ROOT,
        recent_jobs=_list_recent_jobs(monster_id=mid or None, limit=8),
        diagnostics=diagnostics,
    )


def api_heartbeat() -> str:
    """Endpoint 0: Returns worker status + GPU telemetry + queue counts + capabilities (no passive keepalive reset)."""
    _, _, comp_w, comp_h = studio_resolution()
    with ASYNC_JOB_LOCK:
        active_jobs = [_snapshot_async_job(r) for r in ASYNC_JOBS.values() if r.get("status") in ACTIVE_STATUSES]
        queued_count = sum(1 for r in active_jobs if r.get("status") == "queued")
        running_count = sum(1 for r in active_jobs if r.get("status") in ("running", "cancelling"))
    recent = _list_recent_jobs(limit=5)
    active_job = active_jobs[0] if active_jobs else next((j for j in recent if j.get("status") in ACTIVE_STATUSES), None)
    last_job = recent[0] if recent else None
    payload = {
        **runtime_metadata(),
        "status": "BUSY" if (GUARD.busy or running_count > 0) else ("TERMINATING" if GUARD.shutdown_state == "TERMINATING" else "READY"),
        "current_job": GUARD.current_job,
        "accepting_jobs": bool(GUARD.accepting_jobs),
        "shutdown_state": GUARD.shutdown_state,
        "active_job_count": len(active_jobs),
        "queued_job_count": queued_count,
        "running_job_count": running_count,
        "worker_boot_id": WORKER_BOOT_ID,
        "worker_capabilities": dict(WORKER_CAPABILITIES),
        "active_job": active_job,
        "last_job": last_job,
        "feature_version": FEATURE_VERSION,
        "depth_visibility_enabled": features_enabled(),
        "dense_surface_enabled": dense_surface_enabled(),
        "resolution_2k_enabled": resolution_2k_enabled(),
        "three_view_enabled": three_view_enabled(),
        "studio_views": list(studio_view_order()),
        "studio_resolution": f"{comp_w}x{comp_h}",
        "h3_profile": os.environ.get("H3_PROFILE", "full"),
        "idle_seconds": round(GUARD.idle_seconds(), 1),
        "idle_timeout_sec": GUARD.idle_timeout_sec,
        "telemetry": query_gpu_telemetry(allow_subprocess=True),
    }
    return json.dumps(payload, ensure_ascii=False, indent=2)


def api_get_progress(monster_id: str = "", job_id: str = "") -> str:
    """Endpoint 5d: Read-only validated progress snapshot & recent jobs scoped by monster_id / job_id."""
    snap = _read_best_progress_snapshot(monster_id=monster_id, job_id=job_id)
    return json.dumps(snap, ensure_ascii=False, indent=2)


def _run_rig_candidates(
    monster_id: str,
    input_glb_file: str,
    run_auto_audit: bool = True,
    *,
    job_id: str | None = None,
    cancel_ctx: JobCancelContext | None = None,
) -> tuple[str, str]:
    from pipeline_runner import run_stage1_skintokens_candidates

    own_sync_job = job_id is None
    active_job_id = _create_sync_job_record("rig_candidates", monster_id) if own_sync_job else str(job_id)
    if cancel_ctx is None:
        with ASYNC_JOB_LOCK:
            cancel_ctx = ASYNC_CANCEL_CTXS.get(active_job_id)
    started_at = now_taipei_iso()
    started_unix = time.time()
    last_stage = "rigging"
    last_stage_display = "候选骨骼生成"
    last_pct = 10.0

    with GUARD.lock:
        GUARD.busy = True
        GUARD.touch(f"Stage1_SkinTokens:{monster_id}")
        try:
            if cancel_ctx is not None:
                cancel_ctx.check_cancelled()
            write_task_progress(
                monster_id=monster_id,
                job_id=active_job_id,
                job_type="rig_candidates",
                stage="rigging",
                stage_display="候选骨骼生成",
                status="running",
                detail=f"正在为 {monster_id} 生成 4 组候选骨骼与拓扑修剪...",
                overall_pct=15.0,
                eta_str="生成中",
                started_at=started_at,
                started_unix=started_unix,
            )
            _update_job_progress_record(
                active_job_id,
                stage="rigging",
                stage_display="候选骨骼生成",
                status="running",
                detail=f"正在为 {monster_id} 生成 4 组候选骨骼与拓扑修剪...",
                overall_pct=15.0,
                eta_str="生成中",
            )
            free_comfyui_vram()
            m_drive = DRIVE_ROOT / "monsters" / monster_id
            m_drive.mkdir(parents=True, exist_ok=True)
            m_work = WORK_ROOT / "work" / monster_id
            cand_dir = m_work / "candidates"
            cand_dir.mkdir(parents=True, exist_ok=True)

            src_glb = Path(input_glb_file) if input_glb_file else None
            archived_input = m_drive / "input_mesh.glb"
            u1_input = m_drive / "u1" / "rig_input_variant.glb"
            if src_glb and src_glb.is_file():
                shutil.copy2(src_glb, archived_input)
            elif u1_input.is_file():
                shutil.copy2(u1_input, archived_input)
            elif not archived_input.is_file():
                raise FileNotFoundError(
                    f"No input GLB provided and no U1 input found at {u1_input} or {archived_input}"
                )

            if cancel_ctx is not None:
                cancel_ctx.check_cancelled()
            cands = run_stage1_skintokens_candidates(archived_input, cand_dir, num_candidates=4)
            drive_cand_dir = m_drive / "candidates"
            drive_cand_dir.mkdir(parents=True, exist_ok=True)
            for c in cands:
                if c.exists():
                    shutil.copy2(c, drive_cand_dir / c.name)
            raw_archive = drive_cand_dir / "provider_originals"
            raw_archive.mkdir(parents=True, exist_ok=True)
            for raw in cand_dir.glob("candidate_*.glb"):
                shutil.copy2(raw, raw_archive / raw.name)
            for receipt in cands[0].parent.glob("*.json"):
                shutil.copy2(receipt, drive_cand_dir / receipt.name)
            GUARD.touch()

            if cancel_ctx is not None:
                cancel_ctx.check_cancelled()
            py_bpy = resolve_bpy_python()
            blend_path = m_drive / "rigged_pruned.blend"
            meta_path = m_drive / "studio_rig_meta.json"
            if run_auto_audit:
                last_stage = "rigging_audit"
                last_stage_display = "候选骨骼几何审计"
                last_pct = 70.0
                write_task_progress(
                    monster_id=monster_id,
                    job_id=active_job_id,
                    job_type="rig_candidates",
                    stage=last_stage,
                    stage_display=last_stage_display,
                    status="running",
                    detail=f"正在对 {monster_id} 的 4 组候选骨骼执行几何审计与修剪...",
                    overall_pct=last_pct,
                    eta_str="审计中",
                    started_at=started_at,
                    started_unix=started_unix,
                )
                _update_job_progress_record(
                    active_job_id,
                    stage=last_stage,
                    stage_display=last_stage_display,
                    status="running",
                    detail=f"正在对 {monster_id} 的 4 组候选骨骼执行几何审计与修剪...",
                    overall_pct=last_pct,
                    eta_str="审计中",
                )
                bpy_worker = Path(__file__).resolve().parent / "studio_bpy_worker.py"
                audit_cmd = [
                    py_bpy,
                    str(bpy_worker),
                    "--mode",
                    "audit",
                    "--candidates",
                    *[str(c) for c in cands],
                    "--blend_path",
                    str(blend_path),
                    "--meta_path",
                    str(meta_path),
                ]
                resolved_skinning_mode = os.environ.get("MONSTER_SKINNING_MODE")
                if resolved_skinning_mode:
                    audit_cmd.extend(["--skinning_mode", resolved_skinning_mode])
                _run_managed_subprocess(
                    audit_cmd,
                    cancel_ctx=cancel_ctx,
                    env=_build_subprocess_env(monster_id=monster_id, job_id=active_job_id, job_type="rig_candidates"),
                )

            if cancel_ctx is not None:
                cancel_ctx.check_cancelled()
            bundle_zip = m_work / f"{monster_id}_stage1_rig_bundle.zip"
            contact_sheet = m_drive / "candidates_contact_sheet.jpg"
            with zipfile.ZipFile(bundle_zip, "w", zipfile.ZIP_DEFLATED) as zf:
                for c in cands:
                    if c.exists():
                        zf.write(c, c.name)
                if blend_path.exists():
                    zf.write(blend_path, blend_path.name)
                if meta_path.exists():
                    zf.write(meta_path, meta_path.name)
                if contact_sheet.exists():
                    zf.write(contact_sheet, contact_sheet.name)

            save_stage_state(
                monster_id,
                "stage1_rig",
                {
                    "status": "awaiting_rig_review",
                    "user_decision": "pending",
                    "bundle": str(bundle_zip),
                    "job_id": active_job_id,
                },
            )
            finished_at = now_taipei_iso()
            finished_unix = time.time()
            meta_text = meta_path.read_text(encoding="utf-8") if meta_path.exists() else "{}"
            write_task_progress(
                monster_id=monster_id,
                job_id=active_job_id,
                job_type="rig_candidates",
                stage="stage1_completed",
                stage_display="候选骨骼生成完成",
                status="completed",
                detail="候选骨骼生成与评审大图已保存，等待 G1 选型。",
                overall_pct=100.0,
                eta_str="等待 G1 选型",
                worker_busy=False,
                started_at=started_at,
                started_unix=started_unix,
                finished_at=finished_at,
                finished_unix=finished_unix,
            )
            if own_sync_job:
                _finalize_sync_job_record(
                    active_job_id,
                    status="completed",
                    stage="stage1_completed",
                    stage_display="候选骨骼生成完成",
                    detail="候选骨骼生成与评审大图已保存，等待 G1 选型。",
                    overall_pct=100.0,
                    eta_str="等待 G1 选型",
                    result=(meta_text, str(bundle_zip)),
                )
            else:
                _update_job_progress_record(
                    active_job_id,
                    stage="stage1_completed",
                    stage_display="候选骨骼生成完成",
                    status="running",
                    detail="候选骨骼生成与评审大图已保存，等待 G1 选型。",
                    overall_pct=100.0,
                    eta_str="等待 G1 选型",
                )
            return meta_text, str(bundle_zip)
        except JobCancelledError as exc:
            reason = str(exc) or "执行端已确认取消候选骨骼生成任务"
            write_task_progress(
                monster_id=monster_id,
                job_id=active_job_id,
                job_type="rig_candidates",
                stage=last_stage,
                stage_display=last_stage_display,
                status="cancelled",
                detail=f"任务已在执行端确认取消：{reason}",
                overall_pct=last_pct,
                eta_str="已取消",
                cancel_requested=True,
                cancel_confirmed=True,
                cancel_note=reason,
                worker_busy=False,
                started_at=started_at,
                started_unix=started_unix,
                finished_at=now_taipei_iso(),
                finished_unix=time.time(),
            )
            if own_sync_job:
                _finalize_sync_job_record(
                    active_job_id,
                    status="cancelled",
                    stage=last_stage,
                    stage_display=last_stage_display,
                    detail=f"任务已在执行端确认取消：{reason}",
                    overall_pct=last_pct,
                    eta_str="已取消",
                    cancel_confirmed=True,
                )
            raise
        except Exception as exc:
            err_text = _format_exception_reason(exc)
            write_task_progress(
                monster_id=monster_id,
                job_id=active_job_id,
                job_type="rig_candidates",
                stage=last_stage,
                stage_display=last_stage_display,
                status="failed",
                detail=f"候选骨骼生成失败：{err_text[:180]}",
                overall_pct=last_pct,
                eta_str="运行失败",
                error=err_text,
                failure_code=type(exc).__name__,
                worker_busy=False,
                started_at=started_at,
                started_unix=started_unix,
                finished_at=now_taipei_iso(),
                finished_unix=time.time(),
            )
            if own_sync_job:
                _finalize_sync_job_record(
                    active_job_id,
                    status="failed",
                    stage=last_stage,
                    stage_display=last_stage_display,
                    detail=f"候选骨骼生成失败：{err_text[:180]}",
                    overall_pct=last_pct,
                    eta_str="运行失败",
                    error=err_text,
                    failure_code=type(exc).__name__,
                )
            raise
        finally:
            GUARD.busy = False
            GUARD.touch("IDLE")


def api_rig_candidates(monster_id: str, input_glb_file: str, run_auto_audit: bool = True) -> tuple[str, str]:
    """Endpoint 1: Pre-sanitizes mesh, runs SkinTokens 4-seed stochastic beam-search rigging
    (`num_beams=10`, `use_postprocess=True`), repairs air-bridging chords, and packages
    `candidate_0..3.glb` + `candidates_contact_sheet.jpg` + `rigged_pruned.blend` + `studio_rig_meta.json`.
    """
    return _run_rig_candidates(monster_id, input_glb_file, run_auto_audit=run_auto_audit)


def _run_train_monster_probe(
    monster_id: str,
    custom_blend_file: str | None = None,
    custom_meta_json: str | None = None,
    num_samples: int = 5000,
    epochs: int = 15,
    auto_shutdown_after: bool = False,
    *,
    job_id: str | None = None,
    cancel_ctx: JobCancelContext | None = None,
) -> str:
    own_sync_job = job_id is None
    active_job_id = _create_sync_job_record("train_monster_probe", monster_id) if own_sync_job else str(job_id)
    if cancel_ctx is None:
        with ASYNC_JOB_LOCK:
            cancel_ctx = ASYNC_CANCEL_CTXS.get(active_job_id)
    started_at = now_taipei_iso()
    started_unix = time.time()
    last_stage = "synthesizing"
    last_stage_display = "合成训练图"
    last_pct = 5.0
    sub_env = _build_subprocess_env(monster_id=monster_id, job_id=active_job_id, job_type="train_monster_probe")

    with GUARD.lock:
        GUARD.busy = True
        GUARD.touch(f"Stage2_3_4_TrainExam:{monster_id}")
        try:
            if cancel_ctx is not None:
                cancel_ctx.check_cancelled()
            free_comfyui_vram()
            m_drive = DRIVE_ROOT / "monsters" / monster_id
            m_drive.mkdir(parents=True, exist_ok=True)
            m_work = WORK_ROOT / "work" / monster_id
            m_work.mkdir(parents=True, exist_ok=True)

            blend_path = m_drive / "rigged_pruned.blend"
            meta_path = m_drive / "studio_rig_meta.json"
            if custom_blend_file and Path(custom_blend_file).exists():
                shutil.copy2(custom_blend_file, blend_path)
            if custom_meta_json and custom_meta_json.strip():
                meta_path.write_text(custom_meta_json, encoding="utf-8")

            py_bpy = resolve_bpy_python()
            here = Path(__file__).resolve().parent
            bpy_worker = here / "studio_bpy_worker.py"
            dino_worker = here / "dinov2_pose_trainer.py"
            synth_dir = m_work / "synth_3000"
            ckpt_path = m_drive / "dinov2_head.pt"
            exam_dir = m_work / "studio_exam"
            exam_report_path = m_drive / "exam_report.json"
            progress_file = m_work / "training_progress.json"

            limits_path = m_drive / "joint_limits.json"
            if not dataset_cache_matches(synth_dir, blend_path, meta_path, num_samples):
                if cancel_ctx is not None:
                    cancel_ctx.check_cancelled()
                GUARD.touch(f"Stage2_Render3000:{monster_id}")
                last_stage = "synthesizing"
                last_stage_display = "合成训练图"
                last_pct = 5.0
                write_task_progress(
                    monster_id=monster_id,
                    job_id=active_job_id,
                    job_type="train_monster_probe",
                    stage=last_stage,
                    stage_display=last_stage_display,
                    status="running",
                    detail=f"正在生成 {num_samples} 姿态双视图...",
                    epochs=epochs,
                    overall_pct=last_pct,
                    eta_str="渲染中",
                    started_at=started_at,
                    started_unix=started_unix,
                )
                _update_job_progress_record(
                    active_job_id,
                    stage=last_stage,
                    stage_display=last_stage_display,
                    status="running",
                    detail=f"正在生成 {num_samples} 姿态双视图...",
                    overall_pct=last_pct,
                    eta_str="渲染中",
                )
                render_3000_cmd = [
                    py_bpy,
                    str(bpy_worker),
                    "--mode",
                    "render_3000",
                    "--blend_path",
                    str(blend_path),
                    "--meta_path",
                    str(meta_path),
                    "--out_dir",
                    str(synth_dir),
                    "--num_samples",
                    str(int(num_samples)),
                ]
                if limits_path.is_file():
                    render_3000_cmd.extend(["--limits_path", str(limits_path)])
                _run_managed_subprocess(render_3000_cmd, cancel_ctx=cancel_ctx, env=sub_env)
                idle_name = idle_split_filename()
                shutil.copy2(synth_dir / idle_name, m_drive / idle_name)
                _, _, comp_w, comp_h = studio_resolution()
                save_stage_state(
                    monster_id,
                    "stage2_synth",
                    {
                        "num_samples": int(num_samples),
                        "depth_visibility_enabled": features_enabled(),
                        "dense_surface_enabled": dense_surface_enabled(),
                        "resolution_2k_enabled": resolution_2k_enabled(),
                        "three_view_enabled": three_view_enabled(),
                        "studio_views": list(studio_view_order()),
                        "studio_resolution": f"{comp_w}x{comp_h}",
                        "feature_version": FEATURE_VERSION,
                        "job_id": active_job_id,
                    },
                )

            if cancel_ctx is not None:
                cancel_ctx.check_cancelled()
            GUARD.touch(f"Stage3_DINOv2Train:{monster_id}")
            if ckpt_path.exists():
                backup_dir = m_drive / "backups"
                backup_dir.mkdir(parents=True, exist_ok=True)
                shutil.copy2(ckpt_path, backup_dir / f"dinov2_head_{int(time.time())}.pt")
            last_stage = "training"
            last_stage_display = "训练 DINOv2 姿态头"
            last_pct = 0.0
            train_stage_started = time.time()
            write_task_progress(
                monster_id=monster_id,
                job_id=active_job_id,
                job_type="train_monster_probe",
                stage=last_stage,
                stage_display=last_stage_display,
                status="running",
                detail=f"开始 DINOv2 姿态估计训练（共 {epochs} 轮）...",
                epochs=epochs,
                overall_pct=0.0,
                eta_str="计算中",
                started_at=started_at,
                started_unix=started_unix,
                extra={"stage_started_unix": train_stage_started},
            )
            _update_job_progress_record(
                active_job_id,
                stage=last_stage,
                stage_display=last_stage_display,
                status="running",
                detail=f"开始 DINOv2 姿态估计训练（共 {epochs} 轮）...",
                overall_pct=0.0,
                eta_str="计算中",
            )
            _run_managed_subprocess(
                [
                    sys.executable,
                    str(dino_worker),
                    "--mode",
                    "train",
                    "--synth_dir",
                    str(synth_dir),
                    "--meta_path",
                    str(meta_path),
                    "--ckpt_path",
                    str(ckpt_path),
                    "--epochs",
                    str(int(epochs)),
                    "--progress_file",
                    str(progress_file),
                    "--monster_id",
                    str(monster_id),
                    "--job_id",
                    str(active_job_id),
                ],
                cancel_ctx=cancel_ctx,
                env=sub_env,
            )
            training_report = json.loads(ckpt_path.with_suffix(".training.json").read_text())
            save_stage_state(
                monster_id,
                "stage3_dinov2",
                {
                    "ckpt": str(ckpt_path),
                    "epochs": int(epochs),
                    "training_config": training_report["training_config"],
                    "best_validation_loss": training_report["best_validation_loss"],
                    "depth_visibility_enabled": features_enabled(),
                    "dense_surface_enabled": dense_surface_enabled(),
                    "feature_version": FEATURE_VERSION,
                    "job_id": active_job_id,
                },
            )

            if cancel_ctx is not None:
                cancel_ctx.check_cancelled()
            GUARD.touch(f"Stage4_StudioExam:{monster_id}")
            last_stage = "exam_rendering"
            last_stage_display = "视频考试渲染"
            last_pct = 20.0
            write_task_progress(
                monster_id=monster_id,
                job_id=active_job_id,
                job_type="train_monster_probe",
                stage=last_stage,
                stage_display=last_stage_display,
                status="running",
                detail="正在合成 96 帧连续动作视频测试集...",
                epochs=epochs,
                overall_pct=last_pct,
                eta_str="渲染中",
                started_at=started_at,
                started_unix=started_unix,
            )
            _update_job_progress_record(
                active_job_id,
                stage=last_stage,
                stage_display=last_stage_display,
                status="running",
                detail="正在合成 96 帧连续动作视频测试集...",
                overall_pct=last_pct,
                eta_str="渲染中",
            )
            render_exam_cmd = [
                py_bpy,
                str(bpy_worker),
                "--mode",
                "render_exam",
                "--blend_path",
                str(blend_path),
                "--meta_path",
                str(meta_path),
                "--out_dir",
                str(exam_dir),
                "--exam_frames",
                "96",
            ]
            if limits_path.is_file():
                render_exam_cmd.extend(["--limits_path", str(limits_path)])
            _run_managed_subprocess(render_exam_cmd, cancel_ctx=cancel_ctx, env=sub_env)

            if cancel_ctx is not None:
                cancel_ctx.check_cancelled()
            last_stage = "exam_inference"
            last_stage_display = "已有视频考试推理"
            last_pct = 65.0
            write_task_progress(
                monster_id=monster_id,
                job_id=active_job_id,
                job_type="train_monster_probe",
                stage=last_stage,
                stage_display=last_stage_display,
                status="running",
                detail="正在执行双视图 3D 姿态重构与骨骼误差评估...",
                epochs=epochs,
                overall_pct=last_pct,
                eta_str="推理中",
                started_at=started_at,
                started_unix=started_unix,
            )
            _update_job_progress_record(
                active_job_id,
                stage=last_stage,
                stage_display=last_stage_display,
                status="running",
                detail="正在执行双视图 3D 姿态重构与骨骼误差评估...",
                overall_pct=last_pct,
                eta_str="推理中",
            )
            _run_managed_subprocess(
                [
                    sys.executable,
                    str(dino_worker),
                    "--mode",
                    "exam",
                    "--ckpt_path",
                    str(ckpt_path),
                    "--exam_dir",
                    str(exam_dir),
                    "--out_json",
                    str(exam_report_path),
                ],
                cancel_ctx=cancel_ctx,
                env=sub_env,
            )
            shutil.rmtree(synth_dir, ignore_errors=True)
            report_str = exam_report_path.read_text(encoding="utf-8")
            exam_payload = json.loads(report_str)
            exam_payload["user_decision"] = "pending"
            exam_payload["job_id"] = active_job_id
            save_stage_state(monster_id, "stage4_exam", exam_payload)
            finished_at = now_taipei_iso()
            finished_unix = time.time()
            write_task_progress(
                monster_id=monster_id,
                job_id=active_job_id,
                job_type="train_monster_probe",
                stage="awaiting_exam_review",
                stage_display="考试完成，等待 G3 审阅",
                status="completed",
                detail="Studio Exam 模拟考评估完成，结果已保存至 Drive，等待用户 G3 审阅。",
                epochs=epochs,
                overall_pct=100.0,
                eta_str="等待 G3 审阅",
                worker_busy=False,
                started_at=started_at,
                started_unix=started_unix,
                finished_at=finished_at,
                finished_unix=finished_unix,
            )
            if own_sync_job:
                _finalize_sync_job_record(
                    active_job_id,
                    status="completed",
                    stage="awaiting_exam_review",
                    stage_display="考试完成，等待 G3 审阅",
                    detail="Studio Exam 模拟考评估完成，结果已保存至 Drive，等待用户 G3 审阅。",
                    overall_pct=100.0,
                    eta_str="等待 G3 审阅",
                    result=report_str,
                )
            else:
                _update_job_progress_record(
                    active_job_id,
                    stage="awaiting_exam_review",
                    stage_display="考试完成，等待 G3 审阅",
                    status="running",
                    detail="Studio Exam 模拟考评估完成，结果已保存至 Drive，等待用户 G3 审阅。",
                    overall_pct=100.0,
                    eta_str="等待 G3 审阅",
                )
            return report_str
        except JobCancelledError as exc:
            reason = str(exc) or "执行端已确认取消训练/考试任务"
            write_task_progress(
                monster_id=monster_id,
                job_id=active_job_id,
                job_type="train_monster_probe",
                stage=last_stage,
                stage_display=last_stage_display,
                status="cancelled",
                detail=f"任务已在执行端确认取消：{reason}",
                epochs=epochs,
                overall_pct=last_pct,
                eta_str="已取消",
                cancel_requested=True,
                cancel_confirmed=True,
                cancel_note=reason,
                worker_busy=False,
                started_at=started_at,
                started_unix=started_unix,
                finished_at=now_taipei_iso(),
                finished_unix=time.time(),
            )
            if own_sync_job:
                _finalize_sync_job_record(
                    active_job_id,
                    status="cancelled",
                    stage=last_stage,
                    stage_display=last_stage_display,
                    detail=f"任务已在执行端确认取消：{reason}",
                    overall_pct=last_pct,
                    eta_str="已取消",
                    cancel_confirmed=True,
                )
            raise
        except Exception as exc:
            err_text = _format_exception_reason(exc)
            write_task_progress(
                monster_id=monster_id,
                job_id=active_job_id,
                job_type="train_monster_probe",
                stage=last_stage,
                stage_display=last_stage_display,
                status="failed",
                detail=f"训练/模拟考失败：{err_text[:180]}",
                epochs=epochs,
                overall_pct=last_pct,
                eta_str="运行失败",
                error=err_text,
                failure_code=type(exc).__name__,
                worker_busy=False,
                started_at=started_at,
                started_unix=started_unix,
                finished_at=now_taipei_iso(),
                finished_unix=time.time(),
            )
            if own_sync_job:
                _finalize_sync_job_record(
                    active_job_id,
                    status="failed",
                    stage=last_stage,
                    stage_display=last_stage_display,
                    detail=f"训练/模拟考失败：{err_text[:180]}",
                    overall_pct=last_pct,
                    eta_str="运行失败",
                    error=err_text,
                    failure_code=type(exc).__name__,
                )
            raise
        finally:
            GUARD.busy = False
            GUARD.touch("IDLE")
            if auto_shutdown_after:
                GUARD.request_safe_shutdown(
                    reason="auto_shutdown_after_train_monster_probe",
                    exclude_job_id=active_job_id,
                    archive_verified=True,
                )


def api_train_monster_probe(
    monster_id: str,
    custom_blend_file: str | None = None,
    custom_meta_json: str | None = None,
    num_samples: int = 5000,
    epochs: int = 15,
    auto_shutdown_after: bool = False,
) -> str:
    """Endpoint 2: Renders 5,000 stratified poses, trains the DINOv2 probe, and runs the 96-frame Studio Exam."""
    return _run_train_monster_probe(
        monster_id,
        custom_blend_file=custom_blend_file,
        custom_meta_json=custom_meta_json,
        num_samples=num_samples,
        epochs=epochs,
        auto_shutdown_after=auto_shutdown_after,
    )


def _run_reexam_only(
    monster_id: str,
    rerender_exam: bool = False,
    auto_shutdown_after: bool = False,
    *,
    job_id: str | None = None,
    cancel_ctx: JobCancelContext | None = None,
) -> str:
    import pipeline_runner

    own_sync_job = job_id is None
    active_job_id = _create_sync_job_record("reexam_only", monster_id) if own_sync_job else str(job_id)
    if cancel_ctx is None:
        with ASYNC_JOB_LOCK:
            cancel_ctx = ASYNC_CANCEL_CTXS.get(active_job_id)
    started_at = now_taipei_iso()
    started_unix = time.time()
    last_stage = "reexam_rendering" if rerender_exam else "reexam_inference"
    last_stage_display = stage_display_for(last_stage)
    last_pct = 5.0
    sub_env = _build_subprocess_env(monster_id=monster_id, job_id=active_job_id, job_type="reexam_only")

    def _on_progress(stage: str, stage_display: str, detail: str, overall_pct: float, eta_str: str) -> None:
        nonlocal last_stage, last_stage_display, last_pct
        if cancel_ctx is not None:
            cancel_ctx.check_cancelled()
        last_stage = stage
        last_stage_display = stage_display
        last_pct = overall_pct
        GUARD.touch(f"Stage4_FastReExam:{monster_id}:{stage}")
        write_task_progress(
            monster_id=monster_id,
            job_id=active_job_id,
            job_type="reexam_only",
            stage=stage,
            stage_display=stage_display,
            status="running",
            detail=detail,
            overall_pct=overall_pct,
            eta_str=eta_str,
            started_at=started_at,
            started_unix=started_unix,
        )
        _update_job_progress_record(
            active_job_id,
            stage=stage,
            stage_display=stage_display,
            status="running",
            detail=detail,
            overall_pct=overall_pct,
            eta_str=eta_str,
        )

    def _run_cmd(cmd: list[str]) -> Any:
        return _run_managed_subprocess(cmd, cancel_ctx=cancel_ctx, env=sub_env)

    with GUARD.lock:
        GUARD.busy = True
        GUARD.touch(f"Stage4_FastReExam:{monster_id}")
        try:
            if cancel_ctx is not None:
                cancel_ctx.check_cancelled()
            write_task_progress(
                monster_id=monster_id,
                job_id=active_job_id,
                job_type="reexam_only",
                stage=last_stage,
                stage_display=last_stage_display,
                status="running",
                detail=f"正在为 {monster_id} 启动快速复考（rerender_exam={bool(rerender_exam)}）...",
                overall_pct=5.0,
                eta_str="准备中",
                started_at=started_at,
                started_unix=started_unix,
            )
            _update_job_progress_record(
                active_job_id,
                stage=last_stage,
                stage_display=last_stage_display,
                status="running",
                detail=f"正在为 {monster_id} 启动快速复考（rerender_exam={bool(rerender_exam)}）...",
                overall_pct=5.0,
                eta_str="准备中",
            )
            # Keep pipeline_runner roots aligned with server roots (including test patches).
            old_drv, old_wrk = pipeline_runner.DRIVE_ROOT, pipeline_runner.WORK_ROOT
            pipeline_runner.DRIVE_ROOT = DRIVE_ROOT
            pipeline_runner.WORK_ROOT = WORK_ROOT
            try:
                report = pipeline_runner.reexam_existing_monster(
                    monster_id,
                    rerender_exam=rerender_exam,
                    progress_callback=_on_progress,
                    run_cmd_fn=_run_cmd,
                )
            finally:
                pipeline_runner.DRIVE_ROOT = old_drv
                pipeline_runner.WORK_ROOT = old_wrk
            report["user_decision"] = "pending"
            report["review_status"] = "pending"
            report["job_id"] = active_job_id
            save_stage_state(monster_id, "stage4_reexam_v2_2", report)
            report_str = json.dumps(report, indent=2, ensure_ascii=False)
            finished_at = now_taipei_iso()
            finished_unix = time.time()
            verification_complete = bool(report.get("verification_complete", True))
            exec_status = str(report.get("execution_status") or ("completed" if verification_complete else "partial"))
            if not verification_complete or exec_status in ("partial", "failed"):
                missing_items = list(report.get("missing_or_unverified") or [])
                detail_msg = (
                    f"{monster_id} 复考产物未完整验证（execution_status={exec_status}，"
                    f"缺失/未验证项：{missing_items}），禁止视作回读校验完成。"
                )
                write_task_progress(
                    monster_id=monster_id,
                    job_id=active_job_id,
                    job_type="reexam_only",
                    stage="reexam_verification_incomplete",
                    stage_display=stage_display_for("reexam_verification_incomplete"),
                    status="failed",
                    detail=detail_msg,
                    overall_pct=last_pct,
                    eta_str="校验未完成",
                    error=detail_msg,
                    failure_code="reexam_verification_incomplete",
                    review_status="pending",
                    worker_busy=False,
                    started_at=started_at,
                    started_unix=started_unix,
                    finished_at=finished_at,
                    finished_unix=finished_unix,
                    force_drive_sync=True,
                )
                if own_sync_job:
                    _finalize_sync_job_record(
                        active_job_id,
                        status="failed",
                        stage="reexam_verification_incomplete",
                        stage_display=stage_display_for("reexam_verification_incomplete"),
                        detail=detail_msg,
                        overall_pct=last_pct,
                        eta_str="校验未完成",
                        result=report_str,
                        error=detail_msg,
                        failure_code="reexam_verification_incomplete",
                        review_status="pending",
                    )
                else:
                    _update_job_progress_record(
                        active_job_id,
                        stage="reexam_verification_incomplete",
                        stage_display=stage_display_for("reexam_verification_incomplete"),
                        status="running",
                        detail=detail_msg,
                        overall_pct=last_pct,
                        eta_str="校验未完成",
                        error=detail_msg,
                        failure_code="reexam_verification_incomplete",
                        review_status="pending",
                    )
                return report_str

            write_task_progress(
                monster_id=monster_id,
                job_id=active_job_id,
                job_type="reexam_only",
                stage="awaiting_reexam_review",
                stage_display="复考完成，等待 G3 审阅",
                status="completed",
                detail=f"{monster_id} 快速复考与 GLB 回读校验已完成，等待用户 G3 审阅。",
                overall_pct=100.0,
                eta_str="等待 G3 审阅",
                review_status="pending",
                worker_busy=False,
                started_at=started_at,
                started_unix=started_unix,
                finished_at=finished_at,
                finished_unix=finished_unix,
                force_drive_sync=True,
            )
            if own_sync_job:
                _finalize_sync_job_record(
                    active_job_id,
                    status="completed",
                    stage="awaiting_reexam_review",
                    stage_display="复考完成，等待 G3 审阅",
                    detail=f"{monster_id} 快速复考与 GLB 回读校验已完成，等待用户 G3 审阅。",
                    overall_pct=100.0,
                    eta_str="等待 G3 审阅",
                    result=report_str,
                    review_status="pending",
                )
            else:
                _update_job_progress_record(
                    active_job_id,
                    stage="awaiting_reexam_review",
                    stage_display="复考完成，等待 G3 审阅",
                    status="running",
                    detail=f"{monster_id} 快速复考与 GLB 回读校验已完成，等待用户 G3 审阅。",
                    overall_pct=100.0,
                    eta_str="等待 G3 审阅",
                    review_status="pending",
                )
            return report_str
        except JobCancelledError as exc:
            reason = str(exc) or "执行端已确认取消复考任务"
            write_task_progress(
                monster_id=monster_id,
                job_id=active_job_id,
                job_type="reexam_only",
                stage=last_stage,
                stage_display=last_stage_display,
                status="cancelled",
                detail=f"复考任务已在执行端确认取消：{reason}",
                overall_pct=last_pct,
                eta_str="已取消",
                cancel_requested=True,
                cancel_confirmed=True,
                cancel_note=reason,
                worker_busy=False,
                started_at=started_at,
                started_unix=started_unix,
                finished_at=now_taipei_iso(),
                finished_unix=time.time(),
            )
            if own_sync_job:
                _finalize_sync_job_record(
                    active_job_id,
                    status="cancelled",
                    stage=last_stage,
                    stage_display=last_stage_display,
                    detail=f"复考任务已在执行端确认取消：{reason}",
                    overall_pct=last_pct,
                    eta_str="已取消",
                    cancel_confirmed=True,
                )
            raise
        except Exception as exc:
            err_text = _format_exception_reason(exc)
            write_task_progress(
                monster_id=monster_id,
                job_id=active_job_id,
                job_type="reexam_only",
                stage=last_stage,
                stage_display=last_stage_display,
                status="failed",
                detail=f"复考失败：{err_text[:180]}",
                overall_pct=last_pct,
                eta_str="运行失败",
                error=err_text,
                failure_code=type(exc).__name__,
                worker_busy=False,
                started_at=started_at,
                started_unix=started_unix,
                finished_at=now_taipei_iso(),
                finished_unix=time.time(),
            )
            if own_sync_job:
                _finalize_sync_job_record(
                    active_job_id,
                    status="failed",
                    stage=last_stage,
                    stage_display=last_stage_display,
                    detail=f"复考失败：{err_text[:180]}",
                    overall_pct=last_pct,
                    eta_str="运行失败",
                    error=err_text,
                    failure_code=type(exc).__name__,
                )
            raise
        finally:
            GUARD.busy = False
            GUARD.touch("IDLE")
            if auto_shutdown_after:
                GUARD.request_safe_shutdown(
                    reason="auto_shutdown_after_reexam_only",
                    exclude_job_id=active_job_id,
                    archive_verified=True,
                )


def api_reexam_only(monster_id: str, rerender_exam: bool = False, auto_shutdown_after: bool = False) -> str:
    """Endpoint 2b: Fast Stage 4 Re-Exam + Swing+Twist IK GLB Round-Trip Verification (0 retraining!)."""
    return _run_reexam_only(
        monster_id,
        rerender_exam=rerender_exam,
        auto_shutdown_after=auto_shutdown_after,
    )


def _run_generate_actions_batch(
    monster_id: str,
    actions_csv: str,
    bake_glb_on_cloud: bool = True,
    auto_shutdown_after: bool = False,
    *,
    job_id: str | None = None,
    cancel_ctx: JobCancelContext | None = None,
) -> tuple[str, str]:
    own_sync_job = job_id is None
    active_job_id = _create_sync_job_record("generate_actions_batch", monster_id) if own_sync_job else str(job_id)
    if cancel_ctx is None:
        with ASYNC_JOB_LOCK:
            cancel_ctx = ASYNC_CANCEL_CTXS.get(active_job_id)
    started_at = now_taipei_iso()
    started_unix = time.time()
    last_stage = "animating"
    last_stage_display = "MiniMax H3 动作生成"
    last_pct = 15.0
    sub_env = _build_subprocess_env(monster_id=monster_id, job_id=active_job_id, job_type="generate_actions_batch")

    with GUARD.lock:
        GUARD.busy = True
        GUARD.touch(f"Stage5_6_AnimateBatch:{monster_id}")
        try:
            if cancel_ctx is not None:
                cancel_ctx.check_cancelled()
            write_task_progress(
                monster_id=monster_id,
                job_id=active_job_id,
                job_type="generate_actions_batch",
                stage="animating",
                stage_display="MiniMax H3 动作生成",
                status="running",
                detail=f"正在为 {monster_id} 批量生成动作: {actions_csv}...",
                overall_pct=15.0,
                eta_str="生成中",
                started_at=started_at,
                started_unix=started_unix,
            )
            _update_job_progress_record(
                active_job_id,
                stage="animating",
                stage_display="MiniMax H3 动作生成",
                status="running",
                detail=f"正在为 {monster_id} 批量生成动作: {actions_csv}...",
                overall_pct=15.0,
                eta_str="生成中",
            )
            specs = [s.strip() for s in actions_csv.replace(",", " ").split() if s.strip()]
            batch_action_names = [s.split(":")[0].strip() for s in specs if s.split(":")[0].strip()]
            batch_action_set = set(batch_action_names)
            runner = Path(__file__).resolve().parent / "pipeline_runner.py"
            _run_managed_subprocess(
                [
                    sys.executable,
                    str(runner),
                    "animate",
                    "--monster_id",
                    monster_id,
                    "--bake_glb_on_cloud",
                    "1" if bake_glb_on_cloud else "0",
                    "--actions",
                    *specs,
                ],
                cancel_ctx=cancel_ctx,
                env=sub_env,
            )

            if cancel_ctx is not None:
                cancel_ctx.check_cancelled()
            last_stage = "animating_packaging"
            last_stage_display = "动作产物打包"
            last_pct = 85.0
            write_task_progress(
                monster_id=monster_id,
                job_id=active_job_id,
                job_type="generate_actions_batch",
                stage=last_stage,
                stage_display=last_stage_display,
                status="running",
                detail=f"正在打包 {monster_id} 的当批动作产物与 3D 轨迹...",
                overall_pct=last_pct,
                eta_str="打包中",
                started_at=started_at,
                started_unix=started_unix,
            )
            m_drive = DRIVE_ROOT / "monsters" / monster_id
            m_work = WORK_ROOT / "work" / monster_id
            m_work.mkdir(parents=True, exist_ok=True)
            out_zip = m_work / f"{monster_id}_animations_bundle.zip"
            summary = []
            with zipfile.ZipFile(out_zip, "w", zipfile.ZIP_DEFLATED) as zf:
                if bake_glb_on_cloud:
                    for act_name in batch_action_names:
                        glb_p = m_drive / "animations" / f"{act_name}_animated.glb"
                        if not glb_p.exists():
                            glb_p = m_drive / "animations" / f"{act_name}.glb"
                        if glb_p.exists():
                            zf.write(glb_p, f"animations/{glb_p.name}")
                            summary.append(glb_p.name)
                actions_dir = m_work / "actions"
                if actions_dir.is_dir():
                    for tj_p in actions_dir.rglob("joints_3d_traj.json"):
                        act_name = tj_p.parent.name
                        if act_name in batch_action_set:
                            zf.write(tj_p, f"trajectories/{act_name}_joints_3d.json")
                batch_manifest = {
                    "monster_id": monster_id,
                    "job_id": active_job_id,
                    "requested_specs": specs,
                    "batch_actions": batch_action_names,
                    "bake_glb_on_cloud": bool(bake_glb_on_cloud),
                    "completed_animations": summary,
                    "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                }
                zf.writestr("batch_manifest.json", json.dumps(batch_manifest, ensure_ascii=False, indent=2))

            res_json = json.dumps(
                {
                    "monster_id": monster_id,
                    "job_id": active_job_id,
                    "requested_specs": specs,
                    "batch_actions": batch_action_names,
                    "bake_glb_on_cloud": bool(bake_glb_on_cloud),
                    "completed_actions": summary,
                    "auto_shutdown_triggered": auto_shutdown_after,
                },
                ensure_ascii=False,
                indent=2,
            )
            finished_at = now_taipei_iso()
            finished_unix = time.time()
            write_task_progress(
                monster_id=monster_id,
                job_id=active_job_id,
                job_type="generate_actions_batch",
                stage="animating_completed",
                stage_display="动作生成与烘焙完成",
                status="completed",
                detail=f"成功完成当前批次 {len(summary)} 个动作生成与打包。",
                overall_pct=100.0,
                eta_str="已完成",
                worker_busy=False,
                started_at=started_at,
                started_unix=started_unix,
                finished_at=finished_at,
                finished_unix=finished_unix,
            )
            if own_sync_job:
                _finalize_sync_job_record(
                    active_job_id,
                    status="completed",
                    stage="animating_completed",
                    stage_display="动作生成与烘焙完成",
                    detail=f"成功完成当前批次 {len(summary)} 个动作生成与打包。",
                    overall_pct=100.0,
                    eta_str="已完成",
                    result=(res_json, str(out_zip)),
                )
            else:
                _update_job_progress_record(
                    active_job_id,
                    stage="animating_completed",
                    stage_display="动作生成与烘焙完成",
                    status="running",
                    detail=f"成功完成当前批次 {len(summary)} 个动作生成与打包。",
                    overall_pct=100.0,
                    eta_str="已完成",
                )
            return res_json, str(out_zip)
        except JobCancelledError as exc:
            reason = str(exc) or "执行端已确认取消动作生成任务"
            write_task_progress(
                monster_id=monster_id,
                job_id=active_job_id,
                job_type="generate_actions_batch",
                stage=last_stage,
                stage_display=last_stage_display,
                status="cancelled",
                detail=f"动作生成任务已在执行端确认取消：{reason}",
                overall_pct=last_pct,
                eta_str="已取消",
                cancel_requested=True,
                cancel_confirmed=True,
                cancel_note=reason,
                worker_busy=False,
                started_at=started_at,
                started_unix=started_unix,
                finished_at=now_taipei_iso(),
                finished_unix=time.time(),
            )
            if own_sync_job:
                _finalize_sync_job_record(
                    active_job_id,
                    status="cancelled",
                    stage=last_stage,
                    stage_display=last_stage_display,
                    detail=f"动作生成任务已在执行端确认取消：{reason}",
                    overall_pct=last_pct,
                    eta_str="已取消",
                    cancel_confirmed=True,
                )
            raise
        except Exception as exc:
            err_text = _format_exception_reason(exc)
            write_task_progress(
                monster_id=monster_id,
                job_id=active_job_id,
                job_type="generate_actions_batch",
                stage=last_stage,
                stage_display=last_stage_display,
                status="failed",
                detail=f"动作生成失败：{err_text[:180]}",
                overall_pct=last_pct,
                eta_str="运行失败",
                error=err_text,
                failure_code=type(exc).__name__,
                worker_busy=False,
                started_at=started_at,
                started_unix=started_unix,
                finished_at=now_taipei_iso(),
                finished_unix=time.time(),
            )
            if own_sync_job:
                _finalize_sync_job_record(
                    active_job_id,
                    status="failed",
                    stage=last_stage,
                    stage_display=last_stage_display,
                    detail=f"动作生成失败：{err_text[:180]}",
                    overall_pct=last_pct,
                    eta_str="运行失败",
                    error=err_text,
                    failure_code=type(exc).__name__,
                )
            raise
        finally:
            GUARD.busy = False
            GUARD.touch("IDLE")
            if auto_shutdown_after:
                GUARD.request_safe_shutdown(
                    reason="auto_shutdown_after_animate_batch",
                    exclude_job_id=active_job_id,
                    archive_verified=True,
                )


def api_generate_actions_batch(
    monster_id: str,
    actions_csv: str,
    bake_glb_on_cloud: bool = True,
    auto_shutdown_after: bool = False,
) -> tuple[str, str]:
    """Endpoint 3: Batch-generates multiple actions via the 15-node ComfyUI MiniMax H3 FL2VA graph."""
    return _run_generate_actions_batch(
        monster_id,
        actions_csv,
        bake_glb_on_cloud=bake_glb_on_cloud,
        auto_shutdown_after=auto_shutdown_after,
    )


def api_shutdown(reason: str = "local_scheduler_explicit_shutdown") -> str:
    """Endpoint 4: Runs unified server-side safe shutdown verification before requesting unassign (Q3)."""
    parsed_reason = str(reason or "local_scheduler_explicit_shutdown")
    kwargs: dict[str, Any] = {}
    if parsed_reason.strip().startswith("{"):
        try:
            obj = json.loads(parsed_reason)
            if isinstance(obj, dict):
                parsed_reason = str(obj.get("reason") or "local_scheduler_explicit_shutdown")
                for key in ("expected_boot_id", "session_id", "exclude_job_id", "stage_gate_verified", "archive_verified"):
                    if key in obj:
                        kwargs[key] = obj[key]
                if "check_leases" in obj:
                    kwargs["check_leases"] = bool(obj["check_leases"])
                if "force" in obj:
                    kwargs["force"] = bool(obj["force"])
        except Exception:
            pass
    return json.dumps(GUARD.request_safe_shutdown(reason=parsed_reason, **kwargs), ensure_ascii=False, indent=2)


def _record_local_cancel_intent(job_id: str, monster_id: str, seq: int, work_root: Path) -> None:
    """Appends a tiny local-only cancel intent entry for crash-reconcile visibility without touching Drive."""
    try:
        intent_path = work_root / "runtime" / "cancel_intents.jsonl"
        intent_path.parent.mkdir(parents=True, exist_ok=True)
        entry = {
            "job_id": job_id,
            "monster_id": monster_id,
            "seq": seq,
            "worker_boot_id": WORKER_BOOT_ID,
            "requested_unix": time.time(),
            "requested_at": now_taipei_iso(),
        }
        with open(intent_path, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(entry, ensure_ascii=False) + "\n")
    except Exception:
        pass


def _execute_async_job(job_id: str) -> None:
    with ASYNC_JOB_LOCK:
        rec = ASYNC_JOBS.get(job_id)
        if not rec or rec.get("status") != "queued":
            return
        if rec.get("cancel_requested"):
            now = time.time()
            _bump_job_seq(rec)
            rec["status"] = "cancelled"
            rec["cancel_confirmed"] = True
            rec["cancel_ack"] = "cancelled_before_start"
            rec["cancel_phase"] = "queued_revoked"
            rec["cancel_note"] = "任务在开始执行前已确认取消。"
            rec["finished_at"] = now_taipei_iso()
            rec["finished_unix"] = now
            rec["updated_at"] = now_taipei_str()
            rec["updated_unix"] = now
            snap_copy = dict(rec)
        else:
            now = time.time()
            _bump_job_seq(rec)
            rec["status"] = "running"
            rec["started_at"] = now_taipei_iso()
            rec["started_unix"] = now
            rec["updated_at"] = now_taipei_str()
            rec["updated_unix"] = now
            job_type = rec["job_type"]
            monster_id = rec["monster_id"]
            payload = dict(rec.get("payload") or {})
            cancel_ctx = JobCancelContext(job_id)
            ASYNC_CANCEL_CTXS[job_id] = cancel_ctx
            snap_copy = dict(rec)

    if snap_copy["status"] == "cancelled":
        persist_res = _persist_job_record(snap_copy)
        with ASYNC_JOB_LOCK:
            if job_id in ASYNC_JOBS:
                ASYNC_JOBS[job_id]["persistence"] = persist_res
        return

    start_persist = _persist_job_record(snap_copy)
    with ASYNC_JOB_LOCK:
        if job_id in ASYNC_JOBS:
            ASYNC_JOBS[job_id]["persistence"] = start_persist

    try:
        if job_type == "noop":
            sleep_sec = float(payload.get("sleep_sec", 0.0) or 0.0)
            if sleep_sec > 0:
                write_task_progress(
                    monster_id=monster_id,
                    job_id=job_id,
                    job_type="noop",
                    stage="noop",
                    stage_display="连通性测试 (noop)",
                    status="running",
                    detail=f"正在执行 noop 测试（预计 {sleep_sec:.1f}s）...",
                    overall_pct=20.0,
                    eta_str=f"约 {round(sleep_sec)} 秒",
                    worker_busy=True,
                )
                deadline = time.time() + sleep_sec
                while time.time() < deadline:
                    cancel_ctx.check_cancelled()
                    time.sleep(min(0.05, max(0.0, deadline - time.time())))
            res: Any = {"ok": True, "echo": payload}
            cancel_ctx.mark_committed()
            write_task_progress(
                monster_id=monster_id,
                job_id=job_id,
                job_type="noop",
                stage="noop",
                stage_display="连通性测试 (noop)",
                status="completed",
                detail="noop 异步作业已完成。",
                overall_pct=100.0,
                eta_str="已完成",
                worker_busy=False,
                finished_at=now_taipei_iso(),
                finished_unix=time.time(),
                force_drive_sync=True,
            )
        elif job_type == "rig_candidates":
            res = _run_rig_candidates(
                monster_id,
                payload.get("input_glb_file"),
                bool(payload.get("run_auto_audit", True)),
                job_id=job_id,
                cancel_ctx=cancel_ctx,
            )
            cancel_ctx.mark_committed()
        elif job_type == "train_monster_probe":
            res = _run_train_monster_probe(
                monster_id,
                payload.get("custom_blend_file"),
                payload.get("custom_meta_json"),
                int(payload.get("num_samples", 5000)),
                int(payload.get("epochs", 15)),
                bool(payload.get("auto_shutdown_after", False)),
                job_id=job_id,
                cancel_ctx=cancel_ctx,
            )
            cancel_ctx.mark_committed()
        elif job_type == "reexam_only":
            res = _run_reexam_only(
                monster_id,
                bool(payload.get("rerender_exam", False)),
                bool(payload.get("auto_shutdown_after", False)),
                job_id=job_id,
                cancel_ctx=cancel_ctx,
            )
            cancel_ctx.mark_committed()
        elif job_type == "generate_actions_batch":
            res = _run_generate_actions_batch(
                monster_id,
                str(payload.get("actions_csv", "")),
                bool(payload.get("bake_glb_on_cloud", True)),
                bool(payload.get("auto_shutdown_after", False)),
                job_id=job_id,
                cancel_ctx=cancel_ctx,
            )
            cancel_ctx.mark_committed()
        else:
            raise ValueError(f"Unsupported async job_type: {job_type!r}")

        # Check Q6 partial/unverified reexam status before marking async job completed.
        reexam_incomplete = False
        reexam_err: str | None = None
        if job_type == "reexam_only" and isinstance(res, str):
            try:
                parsed_res = json.loads(res)
                if isinstance(parsed_res, dict) and (
                    parsed_res.get("verification_complete") is False
                    or parsed_res.get("execution_status") in ("partial", "failed")
                ):
                    reexam_incomplete = True
                    reexam_err = (
                        f"复考产物未完整验证（execution_status={parsed_res.get('execution_status')}，"
                        f"missing_or_unverified={parsed_res.get('missing_or_unverified')}）"
                    )
            except Exception:
                pass

        # Execution completed normally: persist terminal state BEFORE publishing terminal status to memory (Q2).
        now = time.time()
        finished_at = now_taipei_iso()
        updated_at = now_taipei_str()
        late_cancel_note: str | None = None
        with ASYNC_JOB_LOCK:
            rec = ASYNC_JOBS[job_id]
            final_seq = _bump_job_seq(rec)
            snap_copy = dict(rec)
            snap_copy["result"] = res
            if reexam_incomplete:
                snap_copy["status"] = "failed"
                snap_copy["stage"] = "reexam_verification_incomplete"
                snap_copy["stage_display"] = stage_display_for("reexam_verification_incomplete")
                snap_copy["failure_code"] = "reexam_verification_incomplete"
                snap_copy["error"] = reexam_err
                snap_copy["review_status"] = "pending"
            else:
                snap_copy["status"] = "completed"
                snap_copy["overall_pct"] = 100.0
            snap_copy["cancel_confirmed"] = False
            if snap_copy.get("cancel_requested") and not reexam_incomplete:
                snap_copy["cancel_ack"] = "completed_before_cancel"
                snap_copy["cancel_phase"] = "completed_before_cancel"
                snap_copy["cancel_note"] = "取消请求到达时执行端已完成，以实际完成结果为准（未中止）。"
                late_cancel_note = snap_copy["cancel_note"]
            snap_copy["finished_at"] = finished_at
            snap_copy["finished_unix"] = now
            snap_copy["updated_at"] = updated_at
            snap_copy["updated_unix"] = now
            final_stage = str(snap_copy.get("stage") or job_type)
            final_stage_display = str(snap_copy.get("stage_display") or stage_display_for(final_stage))
            final_detail = str(snap_copy.get("detail") or "任务已由执行端正常完成。")

        persist_res = _persist_job_record(snap_copy)
        if late_cancel_note is not None:
            write_task_progress(
                monster_id=monster_id,
                job_id=job_id,
                job_type=job_type,
                stage=final_stage,
                stage_display=final_stage_display,
                status="completed",
                detail=final_detail,
                overall_pct=100.0,
                eta_str="已完成",
                cancel_requested=True,
                cancel_confirmed=False,
                cancel_note=late_cancel_note,
                worker_busy=False,
                finished_at=finished_at,
                finished_unix=now,
                seq=final_seq,
                force_drive_sync=True,
            )

        with ASYNC_JOB_LOCK:
            if job_id in ASYNC_JOBS:
                rec = ASYNC_JOBS[job_id]
                rec.update(snap_copy)
                rec["persistence"] = persist_res
                if not persist_res["ok"]:
                    warns = list(rec.get("warnings") or [])
                    warns.append(
                        "警告：终态持久化在本地 WORK 与 Drive 均失败，结果与幂等键仅保留在内存中；"
                        "存在重启丢失风险，请立即核实产物并切勿盲目重训。"
                    )
                    rec["warnings"] = warns
    except JobCancelledError as exc:
        reason = str(exc) or "执行端已确认取消任务"
        now = time.time()
        finished_at = now_taipei_iso()
        updated_at = now_taipei_str()
        with ASYNC_JOB_LOCK:
            rec = ASYNC_JOBS[job_id]
            cancel_seq = _bump_job_seq(rec)
            snap_copy = dict(rec)
            snap_copy["status"] = "cancelled"
            snap_copy["cancel_requested"] = True
            snap_copy["cancel_confirmed"] = True
            snap_copy["cancel_ack"] = "cancelled_confirmed"
            snap_copy["cancel_phase"] = "execution_confirmed"
            snap_copy["cancel_note"] = reason
            snap_copy["error"] = None
            snap_copy["result"] = None
            snap_copy["eta_str"] = "已取消"
            snap_copy["detail"] = f"任务已在执行端确认取消：{reason}"
            snap_copy["finished_at"] = finished_at
            snap_copy["finished_unix"] = now
            snap_copy["updated_at"] = updated_at
            snap_copy["updated_unix"] = now
            cancel_stage = str(snap_copy.get("stage") or job_type)
            cancel_stage_display = str(snap_copy.get("stage_display") or stage_display_for(cancel_stage))
            cancel_pct = float(snap_copy.get("overall_pct") or 0.0)
            cancel_started_at = snap_copy.get("started_at")
            cancel_started_unix = snap_copy.get("started_unix")

        persist_res = _persist_job_record(snap_copy)
        write_task_progress(
            monster_id=monster_id,
            job_id=job_id,
            job_type=job_type,
            stage=cancel_stage,
            stage_display=cancel_stage_display,
            status="cancelled",
            detail=f"任务已在执行端确认取消：{reason}",
            overall_pct=cancel_pct,
            eta_str="已取消",
            cancel_requested=True,
            cancel_confirmed=True,
            cancel_note=reason,
            worker_busy=False,
            started_at=cancel_started_at,
            started_unix=cancel_started_unix,
            finished_at=finished_at,
            finished_unix=now,
            seq=cancel_seq,
            force_drive_sync=True,
        )
        with ASYNC_JOB_LOCK:
            if job_id in ASYNC_JOBS:
                rec = ASYNC_JOBS[job_id]
                rec.update(snap_copy)
                rec["persistence"] = persist_res
                if not persist_res["ok"]:
                    warns = list(rec.get("warnings") or [])
                    warns.append("警告：取消终态持久化双端失败，已保留内存状态与幂等键。")
                    rec["warnings"] = warns
    except Exception as exc:  # noqa: BLE001
        err_text = _format_exception_reason(exc)
        now = time.time()
        finished_at = now_taipei_iso()
        updated_at = now_taipei_str()
        with ASYNC_JOB_LOCK:
            rec = ASYNC_JOBS[job_id]
            fail_seq = _bump_job_seq(rec)
            snap_copy = dict(rec)
            snap_copy["error"] = err_text
            snap_copy["failure_code"] = type(exc).__name__
            snap_copy["status"] = "failed"
            snap_copy["cancel_confirmed"] = False
            snap_copy["eta_str"] = "运行失败"
            snap_copy["detail"] = f"任务执行失败：{err_text[:180]}"
            snap_copy["finished_at"] = finished_at
            snap_copy["finished_unix"] = now
            snap_copy["updated_at"] = updated_at
            snap_copy["updated_unix"] = now

        persist_res = _persist_job_record(snap_copy)
        if job_type not in ("rig_candidates", "train_monster_probe", "reexam_only", "generate_actions_batch"):
            write_task_progress(
                monster_id=monster_id,
                job_id=job_id,
                job_type=job_type,
                stage=job_type,
                stage_display=stage_display_for(job_type),
                status="failed",
                detail=f"任务执行失败：{err_text[:180]}",
                overall_pct=0.0,
                eta_str="运行失败",
                error=err_text,
                failure_code=type(exc).__name__,
                worker_busy=False,
                finished_at=finished_at,
                finished_unix=now,
                seq=fail_seq,
                force_drive_sync=True,
            )
        with ASYNC_JOB_LOCK:
            if job_id in ASYNC_JOBS:
                rec = ASYNC_JOBS[job_id]
                rec.update(snap_copy)
                rec["persistence"] = persist_res
                if not persist_res["ok"]:
                    warns = list(rec.get("warnings") or [])
                    warns.append("警告：失败终态持久化双端失败，错误信息与幂等键保留在内存中。")
                    rec["warnings"] = warns
    finally:
        with ASYNC_JOB_LOCK:
            ASYNC_CANCEL_CTXS.pop(job_id, None)


def api_submit_job(job_type: str, monster_id: str, payload_json: str = "{}") -> str:
    """Endpoint 5a: Submit a non-blocking persistent background job with verifiable durability (Q2/Q3)."""
    try:
        payload = json.loads(payload_json) if payload_json and payload_json.strip() else {}
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid payload_json: {exc}") from exc
    if not isinstance(payload, dict):
        raise ValueError("payload_json must decode to a JSON object")

    if not GUARD.accepting_jobs:
        return json.dumps(
            {
                "error": "worker_shutting_down",
                "status": "rejected",
                "detail": "Worker 已停止接单（正在关机），请勿提交新任务。",
                "worker_boot_id": WORKER_BOOT_ID,
            },
            ensure_ascii=False,
            indent=2,
        )

    norm_type = str(job_type).strip()
    norm_mid = str(monster_id).strip()
    idem_key = str(payload.get("idempotency_key") or payload.get("request_id") or "").strip() or None

    with ASYNC_JOB_LOCK:
        if idem_key is not None:
            existing = _find_job_by_idempotency_unlocked(norm_type, norm_mid, idem_key)
            if existing is not None:
                return json.dumps(_snapshot_async_job(existing, deduplicated=True), ensure_ascii=False, indent=2)

        now = time.time()
        job_id = f"mjob_{secrets.token_hex(8)}"
        rec: dict[str, Any] = {
            "job_id": job_id,
            "job_type": norm_type,
            "monster_id": norm_mid,
            "attempt": 1,
            "seq": 1,
            "payload": payload,
            "status": "queued",
            "stage": "queued",
            "stage_display": stage_display_for("queued"),
            "overall_pct": 0.0,
            "detail": f"作业 {norm_type} 已入队，等待执行...",
            "eta_str": "排队中",
            "cancel_requested": False,
            "cancel_confirmed": False,
            "cancel_ack": None,
            "cancel_phase": None,
            "cancel_note": None,
            "interrupted": False,
            "failure_code": None,
            "idempotency_key": idem_key,
            "sync_mode": False,
            "worker_boot_id": WORKER_BOOT_ID,
            "created_at": now_taipei_iso(),
            "created_unix": now,
            "started_at": None,
            "started_unix": None,
            "finished_at": None,
            "finished_unix": None,
            "updated_at": now_taipei_str(),
            "updated_unix": now,
            "result": None,
            "error": None,
        }
        ASYNC_JOBS[job_id] = rec
        snap_copy = dict(rec)

    persist_res = _persist_job_record(snap_copy)
    if not persist_res["ok"]:
        with ASYNC_JOB_LOCK:
            ASYNC_JOBS.pop(job_id, None)
        return json.dumps(
            {
                "error": "persistence_failed",
                "status": "rejected",
                "job_id": job_id,
                "job_type": norm_type,
                "monster_id": norm_mid,
                "idempotency_key": idem_key,
                "persistence": persist_res,
                "warnings": persist_res["warnings"],
                "detail": "作业提交持久化在本地 WORK 与 Drive 均失败，已拒绝启动新任务以防止失联孤儿任务。",
            },
            ensure_ascii=False,
            indent=2,
        )

    with ASYNC_JOB_LOCK:
        rec_live = ASYNC_JOBS[job_id]
        rec_live["persistence"] = persist_res
        if persist_res["warnings"]:
            rec_live["warnings"] = list(persist_res["warnings"])
        snap = _snapshot_async_job(rec_live)

    worker = threading.Thread(target=_execute_async_job, args=(job_id,), daemon=True)
    worker.start()
    return json.dumps(snap, ensure_ascii=False, indent=2)


def api_poll_job(job_id: str) -> str:
    """Endpoint 5b: Poll status, timestamps, and result/error of a persisted job (survives restart)."""
    norm_id = str(job_id).strip()
    with ASYNC_JOB_LOCK:
        rec = ASYNC_JOBS.get(norm_id)
    if rec is None:
        loaded = _load_persisted_job(norm_id)
        if loaded is not None:
            with ASYNC_JOB_LOCK:
                rec = ASYNC_JOBS.setdefault(norm_id, loaded)
    else:
        exclusive, _ = _check_boot_exclusivity()
        _reconcile_job_if_stale_boot(rec, exclusive=exclusive)
    if rec is None:
        return json.dumps({"error": "job_not_found", "job_id": str(job_id)}, ensure_ascii=False, indent=2)
    with ASYNC_JOB_LOCK:
        return json.dumps(_snapshot_async_job(rec), ensure_ascii=False, indent=2)


def api_cancel_job(job_id: str) -> str:
    """Endpoint 5c: Fast-path cancellation: short lock -> immediate signal wakeup -> single ordered writer (Q4)."""
    t0 = time.monotonic()
    norm_id = str(job_id).strip()
    cancel_ctx: JobCancelContext | None = None
    queued_cancelled_copy: dict[str, Any] | None = None
    cancelling_copy: dict[str, Any] | None = None
    cancelling_seq: int = 0
    snap: dict[str, Any] | None = None

    with ASYNC_JOB_LOCK:
        rec = ASYNC_JOBS.get(norm_id)
    if rec is None:
        loaded = _load_persisted_job(norm_id)
        if loaded is not None:
            with ASYNC_JOB_LOCK:
                rec = ASYNC_JOBS.setdefault(norm_id, loaded)

    with ASYNC_JOB_LOCK:
        rec = ASYNC_JOBS.get(norm_id)
        if rec is None:
            return json.dumps({"error": "job_not_found", "job_id": str(job_id)}, ensure_ascii=False, indent=2)

        if rec["status"] in TERMINAL_STATUSES:
            snap = _snapshot_async_job(rec)
            snap["cancel_ack"] = "already_terminal"
            snap["cancel_confirmed"] = rec["status"] == "cancelled"
            snap["cancel_phase"] = "execution_confirmed" if rec["status"] == "cancelled" else "completed_before_cancel"
            snap["cancel_note"] = rec.get("cancel_note") or f"任务已处于终态 ({rec['status']})，状态不可变更。"
            return json.dumps(snap, ensure_ascii=False, indent=2)

        now = time.time()
        if rec["status"] == "queued":
            _bump_job_seq(rec)
            rec["cancel_requested"] = True
            rec["status"] = "cancelled"
            rec["cancel_confirmed"] = True
            rec["cancel_ack"] = "cancelled_before_start"
            rec["cancel_phase"] = "queued_revoked"
            rec["cancel_note"] = "任务在排队开始前已确认取消。"
            rec["eta_str"] = "已取消"
            rec["detail"] = "任务在排队阶段已确认取消。"
            rec["finished_at"] = now_taipei_iso()
            rec["finished_unix"] = now
            rec["updated_at"] = now_taipei_str()
            rec["updated_unix"] = now
            queued_cancelled_copy = dict(rec)
            snap = _snapshot_async_job(rec)
        else:
            cancel_ctx = ASYNC_CANCEL_CTXS.get(norm_id)
            if cancel_ctx is None:
                # Transitional path with no active cancel context: report honestly rather than lying.
                snap = _snapshot_async_job(rec)
                snap["cancellable"] = False
                snap["cancel_confirmed"] = False
                snap["cancel_ack"] = "not_cancellable_no_context"
                snap["cancel_note"] = "该运行中任务未绑定可中止执行上下文（不可安全中止），未标记取消。"
                return json.dumps(snap, ensure_ascii=False, indent=2)

            cancelling_seq = _bump_job_seq(rec)
            rec["cancel_requested"] = True
            rec["status"] = "cancelling"
            rec["cancel_confirmed"] = False
            rec["cancel_ack"] = "cancel_requested_pending_confirmation"
            rec["cancel_phase"] = "signal_sent"
            rec["cancel_note"] = "已发送取消信号至执行端，等待子进程终止并确认。"
            rec["eta_str"] = "取消中"
            rec["detail"] = "已请求取消，等待执行端停止并确认..."
            rec["updated_at"] = now_taipei_str()
            rec["updated_unix"] = now
            cancelling_copy = dict(rec)
            snap = _snapshot_async_job(rec)

    if queued_cancelled_copy is not None:
        persist_res = _persist_job_record(queued_cancelled_copy)
        with ASYNC_JOB_LOCK:
            if norm_id in ASYNC_JOBS:
                ASYNC_JOBS[norm_id]["persistence"] = persist_res
        assert snap is not None
        snap["persistence"] = persist_res
        return json.dumps(snap, ensure_ascii=False, indent=2)

    # CRITICAL Q4 FAST PATH: wake up executor cancel signal IMMEDIATELY before ANY disk/Drive/telemetry I/O!
    assert cancel_ctx is not None and cancelling_copy is not None and snap is not None
    cancel_ctx.request_cancel("执行端收到取消信号并已中止任务")
    signal_latency_ms = round((time.monotonic() - t0) * 1000.0, 3)
    snap["signal_latency_ms"] = signal_latency_ms

    # Capture current roots/hooks for the single ordered writer so slow Drive I/O never stalls cancel signal.
    cap_work_root = WORK_ROOT
    cap_drive_root = DRIVE_ROOT
    cap_writer_fn = atomic_write_json
    cap_progress_fn = write_task_progress
    cap_busy = bool(GUARD.busy)

    _record_local_cancel_intent(norm_id, str(snap.get("monster_id") or ""), cancelling_seq, cap_work_root)

    done_ev = threading.Event()

    def _ordered_cancel_persist() -> None:
        try:
            # Guard against delayed cancelling write clobbering an already-completed/cancelled job!
            with ASYNC_JOB_LOCK:
                live = ASYNC_JOBS.get(norm_id)
                if live is not None and (
                    live.get("status") in TERMINAL_STATUSES or int(live.get("seq") or 0) > cancelling_seq
                ):
                    return
            persist_res = _persist_job_record(
                cancelling_copy,
                work_root=cap_work_root,
                drive_root=cap_drive_root,
                writer_fn=cap_writer_fn,
            )
            with ASYNC_JOB_LOCK:
                live = ASYNC_JOBS.get(norm_id)
                if live is not None and live.get("status") not in TERMINAL_STATUSES and int(live.get("seq") or 0) <= cancelling_seq:
                    live["persistence"] = persist_res
                else:
                    return
            cap_progress_fn(
                monster_id=snap.get("monster_id"),
                job_id=norm_id,
                job_type=snap.get("job_type"),
                stage=snap.get("stage") or "idle",
                stage_display=snap.get("stage_display") or "取消中",
                status="cancelling",
                detail="已向执行端发送取消信号，等待子进程停止并确认...",
                overall_pct=float(snap.get("overall_pct") or 0.0),
                eta_str="取消中",
                cancel_requested=True,
                cancel_confirmed=False,
                cancel_note=snap.get("cancel_note"),
                worker_busy=cap_busy,
                seq=cancelling_seq,
                force_drive_sync=True,
            )
        finally:
            done_ev.set()

    _enqueue_ordered_task(_ordered_cancel_persist)
    # Wait briefly so normal fast local/Drive writes complete before returning, without stalling on slow Drive.
    done_ev.wait(timeout=0.05)
    return json.dumps(snap, ensure_ascii=False, indent=2)


def launch_headless_worker(port: int = 7865) -> None:
    """Launches the Gradio / REST Worker Server and registers its live URL + Token to Google Drive."""
    import gradio as gr

    global APP

    reconcile_persisted_state_on_startup()
    token = os.environ.get("MONSTER_WORKER_TOKEN") or secrets.token_urlsafe(20)
    with gr.Blocks(title="MonsterStudio · Colab G4 Headless Worker") as app:
        gr.Markdown(
            "# 🦖 MonsterStudio · Colab G4 无头算力服务端 (Worker v2.3 · Depth/Visibility)\n"
            f"- **空闲看门狗配置**：`idle_timeout_sec={GUARD.idle_timeout_sec}s`（默认 0 禁用自动断连，由 SOP 阶段受控释放）。\n"
            f"- **启动实例标识**：`{WORKER_BOOT_ID}`（支持作业持久化、重启对账与执行端确认取消）。"
        )
        hb_btn = gr.Button("刷新心跳 / 查看 GPU 遥测")
        hb_out = gr.Code(language="json", label="Worker Telemetry")
        hb_btn.click(api_heartbeat, inputs=[], outputs=[hb_out], api_name="heartbeat")

        with gr.Tab("1. SkinTokens 候选生成"):
            m_id1 = gr.Textbox(label="Monster ID", value="swamp_troll_01")
            in_glb = gr.File(label="Input Static GLB", type="filepath")
            auto_aud = gr.Checkbox(label="Run Auto Geometric Audit & Pruning", value=True)
            rig_btn = gr.Button("Run SkinTokens (4 Seeds)")
            rig_meta_out = gr.Code(language="json", label="studio_rig_meta.json")
            rig_zip_out = gr.File(label="Stage 1 Bundle ZIP")
            rig_btn.click(
                api_rig_candidates,
                inputs=[m_id1, in_glb, auto_aud],
                outputs=[rig_meta_out, rig_zip_out],
                api_name="rig_candidates",
            )

        with gr.Tab("2. 5000 姿态渲染 + DINOv2 训练 + 模拟考"):
            _, _, comp_w, comp_h = studio_resolution()
            views_label = "三视图 [Left | Front | Right]" if three_view_enabled() else "双视图 [Front | Side]"
            gr.Markdown(
                f"**{FEATURE_VERSION}** · 深度/可见性监督：**{'开启' if features_enabled() else '关闭'}** · "
                f"稠密表面坐标与LBS拟合：**{'开启' if dense_surface_enabled() else '关闭'}** · "
                f"视角模式：**{views_label}** · "
                f"画布分辨率：**{comp_w}x{comp_h} ({'2K 特性开关已开启' if resolution_2k_enabled() else '默认 768P'})** · "
                f"H3 权重：**{os.environ.get('H3_PROFILE', 'full')}**。"
                "在 Notebook Cell 1 修改总开关后重新运行 Cell 1 和 Cell 4。"
            )
            m_id2 = gr.Textbox(label="Monster ID", value="swamp_troll_01")
            c_blend = gr.File(label="Optional Locally Adjusted .blend", type="filepath")
            c_meta = gr.Textbox(label="Optional Locally Adjusted studio_rig_meta.json", lines=4)
            n_samp = gr.Number(label="Num Synthetic Poses", value=5000)
            n_ep = gr.Number(label="DINOv2 Epochs", value=15)
            auto_kill_train = gr.Checkbox(label="训练与模拟考完成后立即自动释放 G4 GPU", value=False)
            tr_btn = gr.Button("Run Synthetic Studio + DINOv2 + Exam")
            tr_out = gr.Code(language="json", label="Studio Exam Report")
            tr_btn.click(
                api_train_monster_probe,
                inputs=[m_id2, c_blend, c_meta, n_samp, n_ep, auto_kill_train],
                outputs=[tr_out],
                api_name="train_monster_probe",
            )
            reexam_rerender = gr.Checkbox(label="Re-render Exam Video before Re-Exam", value=False)
            reexam_kill = gr.Checkbox(label="复考完成后自动释放 G4 GPU", value=False)
            reexam_btn = gr.Button("Fast Re-Exam Only (0 Retraining)")
            reexam_btn.click(
                api_reexam_only,
                inputs=[m_id2, reexam_rerender, reexam_kill],
                outputs=[tr_out],
                api_name="reexam_only",
            )

        with gr.Tab("3. MiniMax H3 批量动作生成 + 自动关机"):
            m_id3 = gr.Textbox(label="Monster ID", value="swamp_troll_01")
            acts = gr.Textbox(label="Action Specs", value="idle:loop walk:loop run:loop slash:once")
            bake_cloud = gr.Checkbox(label="Bake GLB on Cloud", value=True)
            auto_kill_anim = gr.Checkbox(label="批量生成完成后立即调用 runtime.unassign() 释放 G4", value=False)
            an_btn = gr.Button("Run MiniMax H3 Batch")
            an_json = gr.Code(language="json", label="Batch Summary")
            an_zip = gr.File(label="Animations & 3D Trajectories ZIP")
            an_btn.click(
                api_generate_actions_batch,
                inputs=[m_id3, acts, bake_cloud, auto_kill_anim],
                outputs=[an_json, an_zip],
                api_name="generate_actions_batch",
            )

        with gr.Tab("4. 立即释放 GPU"):
            kill_reason = gr.Textbox(label="Reason", value="manual_or_client_shutdown")
            kill_btn = gr.Button("立即销毁并释放 Colab G4 实例", variant="stop")
            kill_out = gr.Code(language="json")
            kill_btn.click(api_shutdown, inputs=[kill_reason], outputs=[kill_out], api_name="shutdown")

        with gr.Tab("5. 异步作业队列与进度查询 (vNext Persistent)"):
            aj_type = gr.Textbox(label="Job Type", value="noop")
            aj_mid = gr.Textbox(label="Monster ID", value="swamp_troll_01")
            aj_payload = gr.Textbox(label="Payload JSON", value="{}")
            aj_submit_btn = gr.Button("Submit Async Job")
            aj_id = gr.Textbox(label="Job ID")
            aj_poll_btn = gr.Button("Poll Async Job")
            aj_cancel_btn = gr.Button("Cancel Async Job")
            aj_prog_btn = gr.Button("Query Scoped Progress")
            aj_out = gr.Code(language="json", label="Async Job / Progress State")
            aj_submit_btn.click(api_submit_job, inputs=[aj_type, aj_mid, aj_payload], outputs=[aj_out], api_name="submit_job")
            aj_poll_btn.click(api_poll_job, inputs=[aj_id], outputs=[aj_out], api_name="poll_job")
            aj_cancel_btn.click(api_cancel_job, inputs=[aj_id], outputs=[aj_out], api_name="cancel_job")
            aj_prog_btn.click(api_get_progress, inputs=[aj_mid, aj_id], outputs=[aj_out], api_name="get_progress")

    _, local_url, share_url = app.queue(max_size=8, default_concurrency_limit=1).launch(
        server_name="127.0.0.1",
        server_port=port,
        share=True,
        auth=("monster", token),
        prevent_thread_lock=True,
    )

    APP = app
    REGISTRY_PATH.parent.mkdir(parents=True, exist_ok=True)
    _, _, comp_w, comp_h = studio_resolution()
    reg_info = {
        **runtime_metadata(),
        "worker_boot_id": WORKER_BOOT_ID,
        "worker_capabilities": dict(WORKER_CAPABILITIES),
        "feature_version": FEATURE_VERSION,
        "depth_visibility_enabled": features_enabled(),
        "dense_surface_enabled": dense_surface_enabled(),
        "resolution_2k_enabled": resolution_2k_enabled(),
        "three_view_enabled": three_view_enabled(),
        "studio_views": list(studio_view_order()),
        "studio_resolution": f"{comp_w}x{comp_h}",
        "h3_profile": os.environ.get("H3_PROFILE", "full"),
        "status": "ONLINE",
        "url": share_url or local_url,
        "username": "monster",
        "token": token,
        "idle_timeout_sec": GUARD.idle_timeout_sec,
        "started_at": time.time(),
        "telemetry": query_gpu_telemetry(),
    }
    atomic_write_json(REGISTRY_PATH, reg_info)
    print(f"[Worker Online] Public API URL: {share_url} | Registry saved to {REGISTRY_PATH}", flush=True)


if __name__ == "__main__":
    launch_headless_worker()
