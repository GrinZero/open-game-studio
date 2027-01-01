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
from collections import deque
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
    JOB_TASK_VERSION,
    PROGRESS_SCHEMA_VERSION,
    PROTOCOL_VERSION,
    TERMINAL_STATUSES,
    _select_newest_progress,
    atomic_write_json,
    check_idempotency_fingerprint_match,
    compute_job_fingerprint,
    dedupe_paths_preserve_order,
    get_gpu_telemetry_sampler,
    interpret_external_verifier_result,
    iter_valid_jsonl_records,
    now_taipei_iso,
    now_taipei_str,
    read_json_detailed,
    read_json_with_diagnostics,
    resolve_progress_snapshot,
    select_authoritative_job_record,
    stage_display_for,
    validate_job_record,
)

DRIVE_ROOT = Path(os.environ.get("MONSTER_DRIVE_ROOT", "/content/drive/MyDrive/MonsterStudio"))
WORK_ROOT = Path(os.environ.get("MONSTER_WORK_ROOT", "/content/monster-studio"))
SKINTOKENS_ROOT = Path(os.environ.get("SKINTOKENS_ROOT", "/content/skintokens-service"))
SKINTOKENS_PY = SKINTOKENS_ROOT / "venv" / "bin" / "python"
COMFY_URL = os.environ.get("H3_COMFY_URL", "http://127.0.0.1:8193")
_DEFAULT_REGISTRY_PATH = DRIVE_ROOT / "runtime" / "endpoint_registry.json"
REGISTRY_PATH = _DEFAULT_REGISTRY_PATH
BOOT_LEASE_TTL_SEC = float(os.environ.get("MONSTER_BOOT_LEASE_TTL_SEC", "300"))
DEFAULT_TRAIN_PUBLISH_INTERVAL_SEC = float(os.environ.get("MONSTER_TRAIN_PUBLISH_INTERVAL_SEC", "2.5"))
MAX_JOB_QUEUE_SIZE = max(1, int(os.environ.get("MONSTER_MAX_JOB_QUEUE_SIZE", "16")))
INDEX_COMPACT_THRESHOLD = max(1, int(os.environ.get("MONSTER_INDEX_COMPACT_THRESHOLD", "64")))
INDEX_COMPACT_INTERVAL_SEC = max(1.0, float(os.environ.get("MONSTER_INDEX_COMPACT_INTERVAL_SEC", "300")))


def _get_registry_path() -> Path:
    if REGISTRY_PATH != _DEFAULT_REGISTRY_PATH:
        return REGISTRY_PATH
    return DRIVE_ROOT / "runtime" / "endpoint_registry.json"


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
    "idempotency_fingerprint_check": True,
    "bounded_job_queue": True,
    "gpu_concurrency_limit": 1,
    "queue_position_reporting": True,
    "incremental_jobs_index": True,
    "active_jobs_index": True,
    "readonly_job_query": True,
    "idempotency_readonly_lookup": True,
    "verified_shutdown": True,
    "throttled_progress_sync": True,
}


class JobCancelledError(RuntimeError):
    """Raised inside worker execution when cooperative cancellation is confirmed."""


class BootOwnershipLostError(RuntimeError):
    """Raised when this Worker loses exclusive boot ownership before or during execution (P0-1)."""


class IdempotencyUnverifiedError(RuntimeError):
    """Raised when persisted job files are unreadable and idempotency cannot be safely confirmed (P1-4)."""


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
        env["MONSTER_COMFY_PROMPT_REGISTRY"] = str(
            WORK_ROOT / "runtime" / "comfy_prompts" / f"{Path(str(job_id).strip()).name}.json"
        )
    if job_type:
        env["MONSTER_ACTIVE_JOB_TYPE"] = job_type
    return env


def _comfy_prompt_registry_path(job_id: str, *, work_root: Path | None = None) -> Path:
    w_root = work_root if work_root is not None else WORK_ROOT
    return w_root / "runtime" / "comfy_prompts" / f"{Path(str(job_id).strip()).name}.json"


def _extract_comfy_queue_items(queue_payload: Any) -> tuple[list[tuple[str, str | None]], list[tuple[str, str | None]]]:
    """Extracts (prompt_id, client_id) pairs from ComfyUI /queue running & pending lists."""
    running: list[tuple[str, str | None]] = []
    pending: list[tuple[str, str | None]] = []
    if not isinstance(queue_payload, dict):
        return running, pending

    def _collect(items: Any, out: list[tuple[str, str | None]]) -> None:
        if not isinstance(items, list):
            return
        for item in items:
            if isinstance(item, (list, tuple)) and len(item) >= 2 and isinstance(item[1], str):
                cid = None
                if len(item) >= 4 and isinstance(item[3], dict) and item[3].get("client_id"):
                    cid = str(item[3]["client_id"]).strip()
                out.append((item[1], cid))
            elif isinstance(item, dict) and item.get("prompt_id"):
                cid = str(item["client_id"]).strip() if item.get("client_id") else None
                out.append((str(item["prompt_id"]), cid))
            elif isinstance(item, str):
                out.append((item, None))

    _collect(queue_payload.get("queue_running"), running)
    _collect(queue_payload.get("queue_pending"), pending)
    return running, pending


def _check_comfy_prompts_stopped_readonly(
    job_id: str,
    *,
    work_root: Path | None = None,
    timeout: float = 2.0,
) -> tuple[bool, str]:
    """Passively verifies via GET /queue only (0 POST /interrupt) whether ComfyUI prompts have stopped (P0-2)."""
    reg_path = _comfy_prompt_registry_path(job_id, work_root=work_root)
    if not reg_path.exists():
        return True, "no_external_comfy_prompts"
    res = read_json_detailed(reg_path)
    if res["state"] != "ok" or not isinstance(res["data"], dict):
        return False, f"无法读取 ComfyUI prompt 登记文件 ({res.get('error')})"
    prompts = res["data"].get("prompts")
    if not isinstance(prompts, list) or not prompts:
        return True, "no_external_comfy_prompts"
    active_entries = [
        p
        for p in prompts
        if isinstance(p, dict)
        and (str(p.get("prompt_id") or "").strip() or str(p.get("client_id") or "").strip())
        and str(p.get("status") or "submitted").lower() not in ("completed", "cancelled", "failed")
    ]
    if not active_entries:
        return True, "external_comfy_prompts_already_finished"

    by_url: dict[str, list[dict[str, Any]]] = {}
    for entry in active_entries:
        url = str(entry.get("comfy_url") or COMFY_URL).rstrip("/")
        by_url.setdefault(url, []).append(entry)

    unresolved: list[str] = []
    for base_url, entries in by_url.items():
        try:
            with urllib.request.urlopen(f"{base_url}/queue", timeout=timeout) as resp:
                q_data = json.loads(resp.read().decode("utf-8"))
            r_items, p_items = _extract_comfy_queue_items(q_data)
            all_items = r_items + p_items
            for e in entries:
                e_pid = str(e.get("prompt_id") or "").strip()
                e_cid = str(e.get("client_id") or "").strip()
                observed = bool(e.get("observed_in_queue", False))
                in_q = any((e_pid and pid == e_pid) or (e_cid and cid == e_cid) for pid, cid in all_items)
                ambiguous = (not e_pid) and any(cid is None for _, cid in all_items)
                if in_q or ambiguous:
                    unresolved.append(f"{base_url}:{e_pid or e_cid or 'running'}")
                elif not e_pid and not observed:
                    unresolved.append(f"{base_url}:pending_submit({e_cid or 'unknown_client'})")
                else:
                    e["status"] = "cancelled"
                    e["cancelled_verified_unix"] = time.time()
        except Exception as exc:
            unresolved.append(f"{base_url}:error({type(exc).__name__}:{exc})")

    if unresolved:
        return False, f"ComfyUI 外部任务仍在运行或未确认停止: {', '.join(unresolved)}"
    atomic_write_json(reg_path, res["data"])
    return True, "external_comfy_prompts_stopped_verified"


def _cancel_and_verify_comfy_prompts(
    job_id: str,
    *,
    work_root: Path | None = None,
    timeout: float = 3.0,
) -> tuple[bool, str]:
    """Cancels and verifies any registered independent ComfyUI prompts (including pre-POST submitting entries) (Q4 P0 #7)."""
    reg_path = _comfy_prompt_registry_path(job_id, work_root=work_root)
    if not reg_path.exists():
        return True, "no_external_comfy_prompts"
    res = read_json_detailed(reg_path)
    if res["state"] != "ok" or not isinstance(res["data"], dict):
        return False, f"无法读取 ComfyUI prompt 登记文件 ({res.get('error')})，无法确认外部任务已中止。"

    prompts = res["data"].get("prompts")
    if not isinstance(prompts, list) or not prompts:
        return True, "no_external_comfy_prompts"

    active_entries = [
        p
        for p in prompts
        if isinstance(p, dict)
        and (str(p.get("prompt_id") or "").strip() or str(p.get("client_id") or "").strip())
        and str(p.get("status") or "submitted").lower() not in ("completed", "cancelled", "failed")
    ]
    if not active_entries:
        return True, "external_comfy_prompts_already_finished"

    by_url: dict[str, list[dict[str, Any]]] = {}
    for entry in active_entries:
        url = str(entry.get("comfy_url") or COMFY_URL).rstrip("/")
        by_url.setdefault(url, []).append(entry)

    unresolved: list[str] = []
    for base_url, entries in by_url.items():
        pid_set = {str(e["prompt_id"]).strip() for e in entries if str(e.get("prompt_id") or "").strip()}
        cid_set = {str(e["client_id"]).strip() for e in entries if str(e.get("client_id") or "").strip()}
        try:

            def _observe_queue_matches(items: list[tuple[str, str | None]]) -> None:
                for pid, cid in items:
                    for e in entries:
                        e_pid = str(e.get("prompt_id") or "").strip()
                        e_cid = str(e.get("client_id") or "").strip()
                        if (e_pid and pid == e_pid) or (e_cid and cid == e_cid):
                            e["observed_in_queue"] = True
                            if not e_pid and pid:
                                e["prompt_id"] = pid
                                pid_set.add(pid)

            def _send_cancel_requests(
                r_items: list[tuple[str, str | None]], p_items: list[tuple[str, str | None]]
            ) -> None:
                has_unbound = any(not str(e.get("prompt_id") or "").strip() for e in entries)
                pending_hits = sorted({pid for pid, cid in p_items if (pid in pid_set) or (cid and cid in cid_set)})
                running_hits = sorted({pid for pid, cid in r_items if (pid in pid_set) or (cid and cid in cid_set)})
                ambiguous_running = [
                    pid for pid, cid in r_items if has_unbound and cid is None and pid not in running_hits
                ]
                if pending_hits:
                    req = urllib.request.Request(
                        f"{base_url}/queue",
                        data=json.dumps({"delete": pending_hits}).encode("utf-8"),
                        headers={"Content-Type": "application/json"},
                        method="POST",
                    )
                    urllib.request.urlopen(req, timeout=timeout).read()
                if running_hits or ambiguous_running:
                    for hit_pid in running_hits or ambiguous_running:
                        req = urllib.request.Request(
                            f"{base_url}/interrupt",
                            data=json.dumps({"prompt_id": hit_pid}).encode("utf-8"),
                            headers={"Content-Type": "application/json"},
                            method="POST",
                        )
                        urllib.request.urlopen(req, timeout=timeout).read()

            with urllib.request.urlopen(f"{base_url}/queue", timeout=timeout) as resp:
                q_data = json.loads(resp.read().decode("utf-8"))
            running_items, pending_items = _extract_comfy_queue_items(q_data)
            _observe_queue_matches(running_items + pending_items)
            _send_cancel_requests(running_items, pending_items)

            all_after: list[tuple[str, str | None]] = []
            for attempt_idx in range(3):
                if attempt_idx > 0:
                    time.sleep(0.12)
                with urllib.request.urlopen(f"{base_url}/queue", timeout=timeout) as resp2:
                    q_after = json.loads(resp2.read().decode("utf-8"))
                r2, p2 = _extract_comfy_queue_items(q_after)
                all_after = r2 + p2
                prev_pids = set(pid_set)
                _observe_queue_matches(all_after)
                # If a previously unbound pre-POST submission just appeared in /queue during re-poll, interrupt/delete it!
                if pid_set != prev_pids:
                    _send_cancel_requests(r2, p2)
                    continue
                has_unbound_now = any(not str(e.get("prompt_id") or "").strip() for e in entries)
                direct_hits = [pid for pid, cid in all_after if (pid in pid_set) or (cid and cid in cid_set)]
                unknown_hits = [pid for pid, cid in all_after if has_unbound_now and cid is None]
                if not direct_hits and not unknown_hits:
                    break

            for e in entries:
                e_pid = str(e.get("prompt_id") or "").strip()
                e_cid = str(e.get("client_id") or "").strip()
                observed = bool(e.get("observed_in_queue", False))
                in_after = any((e_pid and pid == e_pid) or (e_cid and cid == e_cid) for pid, cid in all_after)
                ambiguous_after = (not e_pid) and any(cid is None for _, cid in all_after)
                if in_after or ambiguous_after:
                    unresolved.append(f"{base_url}:{e_pid or e_cid or 'unknown_running'}")
                elif not e_pid and not observed:
                    # Round 3 P0 #7: Pre-POST `submitting`/`submit_uncertain` without prompt_id AND never observed
                    # in `/queue` MUST NOT be falsely confirmed cancelled on a transiently empty `/queue`!
                    unresolved.append(f"{base_url}:pending_submit({e_cid or 'unknown_client'})")
                else:
                    e["status"] = "cancelled"
                    e["cancelled_verified_unix"] = time.time()
        except Exception as exc:
            unresolved.append(f"{base_url}:{sorted(pid_set or cid_set)}({type(exc).__name__}:{exc})")

    atomic_write_json(reg_path, res["data"])
    if unresolved:
        return (
            False,
            f"独立 ComfyUI 服务仍有未确认停止的 prompt/提交（{'; '.join(unresolved)}），保持 cancelling 未确认状态。",
        )
    return True, "external_comfy_prompts_confirmed_stopped"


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
    _require_live_boot_ownership(
        cancel_ctx.job_id if cancel_ctx is not None else None,
        "pre_subprocess_popen",
    )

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
            arrived_after_clean_exit = rc == 0 and (
                cancel_ctx.is_committed()
                or (exit_mono is not None and cancelled_at is not None and cancelled_at > exit_mono)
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


def _load_active_session_leases_for_shutdown() -> tuple[dict[str, dict[str, Any]], list[str]]:
    """Reads active session leases from local and Drive registries, surfacing EIO/corrupt errors fail-closed (Q3 P0 #5)."""
    now = time.time()
    merged: dict[str, dict[str, Any]] = {}
    errors: list[str] = []
    for p in dedupe_paths_preserve_order(
        [
            WORK_ROOT / "runtime" / "active_sessions.json",
            DRIVE_ROOT / "runtime" / "active_sessions.json",
        ]
    ):
        res = read_json_detailed(p)
        st = res["state"]
        if st == "missing":
            continue
        if st in ("unreadable", "corrupt"):
            errors.append(f"{p}:{st}:{res.get('error')}")
            continue
        data = res["data"]
        if not isinstance(data, dict) or not isinstance(data.get("sessions"), dict):
            errors.append(f"{p}:invalid_sessions_schema")
            continue
        for sid, sinfo in data["sessions"].items():
            if not isinstance(sinfo, dict):
                continue
            ttl = _safe_float(sinfo.get("ttl_sec"), DEFAULT_LEASE_TTL_SEC) or DEFAULT_LEASE_TTL_SEC
            updated = _safe_float(sinfo.get("updated_unix"), 0.0)
            if ttl > 0 and updated > 0.0 and (now - updated) > ttl:
                continue
            if sid not in merged or updated > _safe_float(merged[sid].get("updated_unix"), 0.0):
                merged[sid] = dict(sinfo)
    return merged, errors


class ColabLifecycleGuard:
    """Thread-safe GPU mutex + activity tracker + verified shutdown gate (idle_timeout=0 default per SOP §7.1)."""

    def __init__(self, idle_timeout_sec: int = 0):
        self.idle_timeout_sec = idle_timeout_sec
        self.lock = threading.RLock()
        self._state_lock = threading.Lock()
        self.busy = False
        self.current_job = "IDLE"
        self.last_activity_ts = time.time()
        self.stopped = False
        self.exclusive_boot = True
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
        require_evidence: bool = False,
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

        # Atomically pause new job admissions AND scan active/queued jobs under the same lock order
        # (_state_lock -> ASYNC_JOB_LOCK) used by _admit_job_record so submit/shutdown cannot interleave.
        active_ids: list[str] = []
        queued_ids: list[str] = []
        with self._state_lock:
            prev_accepting = self.accepting_jobs
            self.accepting_jobs = False
            with ASYNC_JOB_LOCK:
                for jid in list(ACTIVE_JOB_IDS | _ADMITTING_JOB_IDS):
                    rec = ASYNC_JOBS.get(jid)
                    if rec is None:
                        ACTIVE_JOB_IDS.discard(jid)
                        _ADMITTING_JOB_IDS.discard(jid)
                        continue
                    if exclude_job_id and jid == exclude_job_id:
                        continue
                    st = str(rec.get("status") or "")
                    if st == "queued":
                        queued_ids.append(jid)
                    elif st in ACTIVE_STATUSES:
                        active_ids.append(jid)
                    else:
                        ACTIVE_JOB_IDS.discard(jid)

        try:
            # Round 3 P0 #3: Fenced / non-exclusive boot MUST NEVER call unassign or overwrite another boot's registry!
            if not self.exclusive_boot or not _verify_boot_ownership_before_shared_write():
                with self._state_lock:
                    self.exclusive_boot = False
                    self.accepting_jobs = False
                    if self.shutdown_state == "ONLINE":
                        self.shutdown_state = "FENCED_NON_EXCLUSIVE"
                report = {
                    "allowed": False,
                    "status": "RETAINED",
                    "termination_state": "fenced_non_exclusive",
                    "verified_terminated": False,
                    "accepting_jobs": False,
                    "exclusive_boot": False,
                    "active_job_count": len(active_ids),
                    "queued_job_count": len(queued_ids),
                    "worker_boot_id": WORKER_BOOT_ID,
                    "reason": reason,
                    "blockers": [
                        "当前 Worker 实例已丧失 boot 独占所有权（exclusive_boot=False 或 Drive 注册表已被新实例接管），禁止执行关机或改写 endpoint_registry.json。"
                    ],
                    "timestamp": now,
                }
                self.last_shutdown_report = report
                return report

            if expected_boot_id and str(expected_boot_id).strip() != WORKER_BOOT_ID:
                blockers.append(f"Worker boot 不匹配：期望 {expected_boot_id}，实际 {WORKER_BOOT_ID}，拒绝关机。")

            if active_ids:
                blockers.append(f"服务端仍有活动作业未结束：{active_ids}，禁止关机。")
            if queued_ids:
                blockers.append(f"服务端仍有排队作业待执行：{queued_ids}，禁止关机。")
            if self.busy and not exclude_job_id:
                blockers.append(f"服务端 GPU 正在执行任务 ({self.current_job})，禁止关机。")

            if check_leases:
                leases, lease_errors = _load_active_session_leases_for_shutdown()
                if lease_errors:
                    blockers.append(
                        f"服务端读取会话租约文件失败（无法确认无其他活跃会话，拒绝关机）：{'; '.join(lease_errors)}"
                    )
                other_leases = [
                    s
                    for sid, s in leases.items()
                    if sid != session_id
                    and str(s.get("status") or "").upper() in ("ACTIVE", "QUEUED", "SHUTDOWN_UNVERIFIED")
                ]
                if other_leases:
                    desc = ", ".join(
                        f"{s.get('session_id') or k}({s.get('status')})" for k, s in enumerate(other_leases)
                    )
                    blockers.append(f"服务端复核发现其他活跃/未确认关机租约：{desc}，拒绝关机。")

            if require_evidence:
                if stage_gate_verified is not True:
                    blockers.append("阶段门禁未核实通过（require_evidence=True），拒绝关机。")
                if archive_verified is not True:
                    blockers.append("产物归档未核实成功（require_evidence=True），拒绝关机。")
            else:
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

        def _update_registry_termination(
            state_label: str, term_state: str, extra: dict[str, Any] | None = None
        ) -> None:
            try:
                if not self.exclusive_boot:
                    return
                reg_p = _get_registry_path()
                if reg_p.exists():
                    reg = json.loads(reg_p.read_text(encoding="utf-8"))
                    reg_boot = str(reg.get("worker_boot_id") or "").strip()
                    if reg_boot and reg_boot != WORKER_BOOT_ID:
                        return
                    reg["status"] = state_label
                    reg["termination_state"] = term_state
                    reg["terminated_reason"] = reason
                    reg["termination_requested_at"] = now
                    reg["worker_boot_id"] = WORKER_BOOT_ID
                    if extra:
                        reg.update(extra)
                    atomic_write_json(reg_p, reg)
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
                    v_ok = interpret_external_verifier_result(external_verifier_fn())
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
                    if external_verifier_fn is not None and interpret_external_verifier_result(external_verifier_fn()):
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
_PROGRESS_TARGET_LOCKS_GUARD = threading.Lock()
_PROGRESS_TARGET_LOCKS: dict[str, threading.Lock] = {}
_PROGRESS_TARGET_HIGH_WATER: dict[str, tuple[int, int, bool]] = {}


def _get_progress_target_lock(target_key: str) -> threading.Lock:
    with _PROGRESS_TARGET_LOCKS_GUARD:
        lock = _PROGRESS_TARGET_LOCKS.get(target_key)
        if lock is None:
            lock = threading.Lock()
            _PROGRESS_TARGET_LOCKS[target_key] = lock
        return lock


def _drive_progress_throttle_sec() -> float:
    try:
        return max(
            0.0, float(os.environ.get("MONSTER_DRIVE_PROGRESS_THROTTLE_SEC", str(DEFAULT_DRIVE_PROGRESS_THROTTLE_SEC)))
        )
    except Exception:
        return DEFAULT_DRIVE_PROGRESS_THROTTLE_SEC


def _reset_progress_throttle_cache() -> None:
    with _DRIVE_PROGRESS_SYNC_LOCK:
        _DRIVE_PROGRESS_LAST_STATE.clear()
    with _PROGRESS_TARGET_LOCKS_GUARD:
        _PROGRESS_TARGET_HIGH_WATER.clear()


def _write_progress_target_monotonic(
    target: Path,
    payload: dict[str, Any],
    write_fn: Any,
) -> tuple[bool, bool]:
    """Serializes per-target progress replacement and prevents stale/late non-terminal overwrites (P1 #1)."""
    tkey = str(target.resolve(strict=False))
    jid = str(payload.get("job_id") or "").strip()
    attempt = max(1, int(payload.get("attempt") or 1))
    seq = int(payload.get("seq") or 0)
    is_term = str(payload.get("status") or "") in TERMINAL_STATUSES
    hw_key = f"{tkey}::{jid}" if jid else ""

    lock = _get_progress_target_lock(tkey)
    with lock:
        if jid:
            with _PROGRESS_TARGET_LOCKS_GUARD:
                hw = _PROGRESS_TARGET_HIGH_WATER.get(hw_key)
            if hw is None and target.exists():
                existing_res = read_json_detailed(target)
                if existing_res["state"] == "ok" and isinstance(existing_res["data"], dict):
                    ex = existing_res["data"]
                    if str(ex.get("job_id") or "").strip() == jid:
                        try:
                            ex_att = max(1, int(ex.get("attempt") or 1))
                        except Exception:
                            ex_att = 1
                        try:
                            ex_seq = int(ex.get("seq") or 0)
                        except Exception:
                            ex_seq = 0
                        ex_term = str(ex.get("status") or "") in TERMINAL_STATUSES
                        hw = (ex_att, ex_seq, ex_term)
            if hw is not None:
                hw_att, hw_seq, hw_term = hw
                if (
                    attempt < hw_att
                    or (attempt == hw_att and hw_term and not is_term)
                    or (attempt == hw_att and seq > 0 and hw_seq > 0 and seq < hw_seq)
                ):
                    return True, True

        ok = bool(write_fn(target, payload))
        if ok and jid:
            with _PROGRESS_TARGET_LOCKS_GUARD:
                prev_att, prev_seq, prev_term = _PROGRESS_TARGET_HIGH_WATER.get(hw_key, (0, 0, False))
                if attempt > prev_att or seq >= prev_seq or is_term:
                    _PROGRESS_TARGET_HIGH_WATER[hw_key] = (
                        max(attempt, prev_att),
                        max(seq, prev_seq),
                        prev_term or is_term,
                    )
        return ok, False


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
    if not _verify_boot_ownership_before_shared_write():
        return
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
    attempt: int = 1,
    work_root: Path | None = None,
    drive_root: Path | None = None,
    writer_fn: Any | None = None,
) -> dict[str, Any]:
    now = time.time()
    stamp = now_taipei_str()
    w_root = work_root if work_root is not None else WORK_ROOT
    d_root = drive_root if drive_root is not None else DRIVE_ROOT
    write_fn = writer_fn if writer_fn is not None else atomic_write_json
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
        "attempt": max(1, int(attempt or 1)),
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
        local_targets.append(w_root / "runtime" / "current_task_progress.json")
        drive_targets.append(d_root / "runtime" / "current_task_progress.json")
    if mid:
        local_targets.append(w_root / "work" / mid / "task_progress.json")
        drive_targets.append(d_root / "monsters" / mid / "task_progress.json")

    local_targets = dedupe_paths_preserve_order(local_targets)
    drive_targets = dedupe_paths_preserve_order(drive_targets)

    # Decide whether Drive sync should flush now (Q10: immediate on stage/status/error/cancel/terminal,
    # throttled by 2-5s for routine unchanged/same-stage running updates).
    cache_key = f"{d_root}::{mid}::{jid}"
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
    local_skipped_stale = 0
    for target in local_targets:
        w_ok, skipped = _write_progress_target_monotonic(target, payload, write_fn)
        if w_ok:
            local_ok_count += 1
        if skipped:
            local_skipped_stale += 1

    drive_ok_count = 0
    drive_skipped_stale = 0
    drive_fenced = False
    if should_sync_drive:
        if not _verify_boot_ownership_before_shared_write(drive_root=d_root):
            drive_fenced = True
        else:
            for target in drive_targets:
                if not _verify_boot_ownership_before_shared_write(drive_root=d_root):
                    drive_fenced = True
                    break
                w_ok, skipped = _write_progress_target_monotonic(target, payload, write_fn)
                if w_ok:
                    drive_ok_count += 1
                if skipped:
                    drive_skipped_stale += 1
            if not drive_fenced and (
                (drive_ok_count > 0 and drive_skipped_stale < len(drive_targets)) or not drive_targets
            ):
                with _DRIVE_PROGRESS_SYNC_LOCK:
                    _DRIVE_PROGRESS_LAST_STATE[cache_key] = (now, stage, status, fp)

    payload["_write_meta"] = {
        "local_targets": len(local_targets),
        "local_ok": local_ok_count,
        "local_skipped_stale": local_skipped_stale,
        "drive_synced": should_sync_drive and not drive_fenced,
        "drive_fenced": drive_fenced,
        "drive_targets": len(drive_targets),
        "drive_ok": drive_ok_count,
        "drive_skipped_stale": drive_skipped_stale,
    }
    return payload


ASYNC_JOB_LOCK = threading.Lock()
ACTIVE_JOB_IDS: set[str] = set()
_ADMITTING_JOB_IDS: set[str] = set()
_MEM_IDEMPOTENCY_INDEX: dict[str, str] = {}
ASYNC_CANCEL_CTXS: dict[str, JobCancelContext] = {}
_INFLIGHT_IDEMPOTENCY: dict[str, threading.Event] = {}


def _idempotency_composite_key(job_type: str, monster_id: str, idempotency_key: str) -> str:
    return f"{job_type}::{monster_id}::{idempotency_key}"


def _sync_job_indexes_unlocked(job_id: str, rec: dict[str, Any] | None) -> None:
    """Maintains O(1) in-memory ACTIVE_JOB_IDS and _MEM_IDEMPOTENCY_INDEX (call under ASYNC_JOB_LOCK).

    Pending unpersisted placeholders (`_admitting=True`) are NEVER published to ACTIVE_JOB_IDS or
    _MEM_IDEMPOTENCY_INDEX until Step 3 persistence succeeds (P1-3).
    """
    jid = str(job_id).strip()
    if not jid or not isinstance(rec, dict):
        ACTIVE_JOB_IDS.discard(jid)
        _ADMITTING_JOB_IDS.discard(jid)
        return
    if rec.get("_admitting"):
        _ADMITTING_JOB_IDS.add(jid)
        ACTIVE_JOB_IDS.discard(jid)
        return
    _ADMITTING_JOB_IDS.discard(jid)
    if str(rec.get("status") or "").strip() in ACTIVE_STATUSES:
        ACTIVE_JOB_IDS.add(jid)
    else:
        ACTIVE_JOB_IDS.discard(jid)
    idem = str(rec.get("idempotency_key") or "").strip()
    jtype = str(rec.get("job_type") or "").strip()
    mid = str(rec.get("monster_id") or "").strip()
    if idem and jtype:
        _MEM_IDEMPOTENCY_INDEX[_idempotency_composite_key(jtype, mid, idem)] = jid


class _TrackedJobsDict(dict):
    """dict subclass keeping ACTIVE_JOB_IDS and _MEM_IDEMPOTENCY_INDEX consistent even under direct test mutations."""

    def __setitem__(self, key: Any, value: Any) -> None:
        super().__setitem__(key, value)
        _sync_job_indexes_unlocked(str(key), value)

    def setdefault(self, key: Any, default: Any = None) -> Any:
        if key not in self:
            self[key] = default
            return self[key]
        return self[key]

    def pop(self, key: Any, *args: Any) -> Any:
        res = super().pop(key, *args)
        ACTIVE_JOB_IDS.discard(str(key))
        if isinstance(res, dict):
            idem = str(res.get("idempotency_key") or "").strip()
            jtype = str(res.get("job_type") or "").strip()
            mid = str(res.get("monster_id") or "").strip()
            if idem and jtype:
                comp = _idempotency_composite_key(jtype, mid, idem)
                if _MEM_IDEMPOTENCY_INDEX.get(comp) == str(key):
                    _MEM_IDEMPOTENCY_INDEX.pop(comp, None)
        return res

    def __delitem__(self, key: Any) -> None:
        res = super().get(key)
        super().__delitem__(key)
        ACTIVE_JOB_IDS.discard(str(key))
        if isinstance(res, dict):
            idem = str(res.get("idempotency_key") or "").strip()
            jtype = str(res.get("job_type") or "").strip()
            mid = str(res.get("monster_id") or "").strip()
            if idem and jtype:
                comp = _idempotency_composite_key(jtype, mid, idem)
                if _MEM_IDEMPOTENCY_INDEX.get(comp) == str(key):
                    _MEM_IDEMPOTENCY_INDEX.pop(comp, None)

    def clear(self) -> None:
        super().clear()
        ACTIVE_JOB_IDS.clear()
        _ADMITTING_JOB_IDS.clear()
        _MEM_IDEMPOTENCY_INDEX.clear()
        if "SCHEDULER" in globals():
            SCHEDULER.prune_stale_tickets()


ASYNC_JOBS: dict[str, dict[str, Any]] = _TrackedJobsDict()

_ORDERED_PERSIST_LOCK = threading.Lock()
_PERSIST_TLS = threading.local()
_DEFERRED_REVOKED_LOCK = threading.Lock()
_DEFERRED_REVOKED_LOCAL_PERSISTS: deque[dict[str, Any]] = deque()
_PERSIST_HIGH_WATER: dict[str, tuple[int, int, bool]] = {}
_PENDING_DRIVE_SYNC_JOBS: set[str] = set()
_ORDERED_QUEUE_LOCK = threading.Lock()
_ORDERED_QUEUE_COND = threading.Condition(_ORDERED_QUEUE_LOCK)
_ORDERED_QUEUE: deque[Any] = deque()
_ORDERED_WRITER_STARTED = False


class _QueueTicket:
    """Single queued execution ticket shared by both async and sync GPU jobs."""

    __slots__ = (
        "job_id",
        "job_type",
        "is_gpu",
        "mode",
        "cancel_ctx",
        "revoked",
        "fenced_reason",
        "grant_event",
        "done_event",
    )

    def __init__(self, job_id: str, job_type: str, *, is_gpu: bool, mode: str, cancel_ctx: JobCancelContext) -> None:
        self.job_id = job_id
        self.job_type = job_type
        self.is_gpu = is_gpu
        self.mode = mode  # "async" or "sync"
        self.cancel_ctx = cancel_ctx
        self.revoked = False
        self.fenced_reason: str | None = None
        self.grant_event = threading.Event()
        self.done_event = threading.Event()


class _SingleWorkerScheduler:
    """Single-scheduler bounded queue with strict GPU concurrency 1, lease fencing, and external GPU holds (A5/P0-1/P0-2)."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._gpu_cond = threading.Condition(self._lock)
        self._nongpu_cond = threading.Condition(self._lock)
        self._gpu_queue: deque[_QueueTicket] = deque()
        self._nongpu_queue: deque[_QueueTicket] = deque()
        self._reserved_gpu: dict[str, _QueueTicket] = {}
        self._reserved_nongpu: dict[str, _QueueTicket] = {}
        self._tickets: dict[str, _QueueTicket] = {}
        self._gpu_running_job_id: str | None = None
        self._nongpu_running_job_id: str | None = None
        self._external_gpu_hold_jobs: set[str] = set()
        self._gpu_thread: threading.Thread | None = None
        self._nongpu_thread: threading.Thread | None = None
        self.spawned_thread_count: int = 0

    def _is_ticket_live_unlocked(self, ticket: _QueueTicket) -> bool:
        if ticket.revoked or ticket.fenced_reason or ticket.cancel_ctx.is_cancelled():
            return False
        rec = ASYNC_JOBS.get(ticket.job_id)
        if rec is None:
            return False
        return str(rec.get("status") or "") == "queued"

    def _prune_external_holds_unlocked(self) -> None:
        # Only prune holds for jobs cleared from memory (test reset) or explicitly confirmed terminal;
        # NEVER prune a non-terminal job whose cancel_ack is being published/persisted (P0-2).
        for jid in list(self._external_gpu_hold_jobs):
            rec = ASYNC_JOBS.get(jid)
            if rec is None:
                self._external_gpu_hold_jobs.discard(jid)
                continue
            if str(rec.get("status") or "") in TERMINAL_STATUSES:
                self._external_gpu_hold_jobs.discard(jid)

    def hold_gpu_for_unverified_external(self, job_id: str) -> None:
        """Keeps the GPU execution slot occupied while an independent ComfyUI prompt is still unverified (P0-2)."""
        jid = str(job_id).strip()
        if not jid:
            return
        with self._lock:
            self._external_gpu_hold_jobs.add(jid)
            self._gpu_cond.notify_all()

    def release_external_gpu_hold(self, job_id: str) -> None:
        """Releases the external GPU slot hold once ComfyUI cancellation is verified and wakes next queued GPU job (P0-2)."""
        jid = str(job_id).strip()
        if not jid:
            return
        with self._lock:
            self._external_gpu_hold_jobs.discard(jid)
            self._gpu_cond.notify_all()

    def revoke_all_on_ownership_lost(self, reason: str) -> list[str]:
        """Immediately revokes all queued/reserved tickets & wakes sync waiters upon losing exclusive boot lease (P0-1)."""
        revoked_ids: list[str] = []
        with self._lock:
            all_tickets: list[_QueueTicket] = []
            while self._gpu_queue:
                all_tickets.append(self._gpu_queue.popleft())
            while self._nongpu_queue:
                all_tickets.append(self._nongpu_queue.popleft())
            for rmap in (self._reserved_gpu, self._reserved_nongpu):
                while rmap:
                    _, tk = rmap.popitem()
                    all_tickets.append(tk)
            for jid, tk in list(self._tickets.items()):
                if tk.mode == "sync" and tk not in all_tickets:
                    # Also wake any sync ticket currently waiting for grant_event (already popped or queued).
                    rec = ASYNC_JOBS.get(jid)
                    if rec is not None and str(rec.get("status") or "") == "queued":
                        all_tickets.append(tk)
            for tk in all_tickets:
                tk.revoked = True
                tk.fenced_reason = reason
                tk.grant_event.set()
                tk.done_event.set()
                if self._tickets.get(tk.job_id) is tk:
                    self._tickets.pop(tk.job_id, None)
                if tk.job_id not in revoked_ids:
                    revoked_ids.append(tk.job_id)
            self._gpu_cond.notify_all()
            self._nongpu_cond.notify_all()

        # Mark all revoked unstarted jobs locally as failed/boot_ownership_lost (ZERO Drive writes!).
        local_copies: list[dict[str, Any]] = []
        now = time.time()
        with ASYNC_JOB_LOCK:
            for jid in revoked_ids:
                rec = ASYNC_JOBS.get(jid)
                if rec is None or rec.get("status") != "queued":
                    continue
                _bump_job_seq(rec)
                rec["status"] = "failed"
                rec["interrupted"] = True
                rec["failure_code"] = "boot_ownership_lost"
                rec["error"] = f"Worker 实例已丧失独占租约 ({reason})，未启动的排队任务已本地中止且禁止写入共享 Drive。"
                rec["detail"] = "实例失权，排队任务已本地中止（未执行流水线）"
                rec["eta_str"] = "已失权中止"
                rec.pop("queue_position", None)
                rec.pop("_admitting", None)
                rec["finished_at"] = now_taipei_iso()
                rec["finished_unix"] = now
                rec["updated_at"] = now_taipei_str()
                rec["updated_unix"] = now
                _sync_job_indexes_unlocked(jid, rec)
                ASYNC_CANCEL_CTXS.pop(jid, None)
                local_copies.append(dict(rec))
        if getattr(_PERSIST_TLS, "in_ordered_persist", False):
            # P1 deadlock fix: NEVER recursively call _persist_job_record while holding non-reentrant _ORDERED_PERSIST_LOCK!
            if local_copies:
                with _DEFERRED_REVOKED_LOCK:
                    _DEFERRED_REVOKED_LOCAL_PERSISTS.extend(local_copies)
            return revoked_ids
        for copy_rec in local_copies:
            _persist_job_record(copy_rec)
        return revoked_ids

    def _prune_queue_unlocked(self, q: deque[_QueueTicket]) -> None:
        kept: deque[_QueueTicket] = deque()
        while q:
            tk = q.popleft()
            if self._is_ticket_live_unlocked(tk):
                kept.append(tk)
            else:
                tk.revoked = True
                tk.grant_event.set()
                tk.done_event.set()
                if self._tickets.get(tk.job_id) is tk:
                    self._tickets.pop(tk.job_id, None)
        q.extend(kept)

    def prune_stale_tickets(self) -> None:
        with self._lock:
            self._prune_queue_unlocked(self._gpu_queue)
            self._prune_queue_unlocked(self._nongpu_queue)
            self._prune_external_holds_unlocked()
            for rmap in (self._reserved_gpu, self._reserved_nongpu):
                for jid in list(rmap.keys()):
                    if jid not in ASYNC_JOBS:
                        tk = rmap.pop(jid, None)
                        if tk is not None:
                            tk.revoked = True
                            tk.grant_event.set()
                            tk.done_event.set()
                            if self._tickets.get(jid) is tk:
                                self._tickets.pop(jid, None)
            if self._gpu_running_job_id and self._gpu_running_job_id not in ASYNC_JOBS:
                self._gpu_running_job_id = None
            if self._nongpu_running_job_id and self._nongpu_running_job_id not in ASYNC_JOBS:
                self._nongpu_running_job_id = None

    def _ensure_threads_unlocked(self, *, is_gpu: bool) -> None:
        if is_gpu:
            if self._gpu_thread is None or not self._gpu_thread.is_alive():
                self._gpu_thread = threading.Thread(
                    target=self._gpu_dispatch_loop,
                    daemon=True,
                    name=f"monster-gpu-scheduler-{WORKER_BOOT_ID[-6:]}",
                )
                self.spawned_thread_count += 1
                self._gpu_thread.start()
        else:
            if self._nongpu_thread is None or not self._nongpu_thread.is_alive():
                self._nongpu_thread = threading.Thread(
                    target=self._nongpu_dispatch_loop,
                    daemon=True,
                    name=f"monster-nongpu-scheduler-{WORKER_BOOT_ID[-6:]}",
                )
                self.spawned_thread_count += 1
                self._nongpu_thread.start()

    def reserve_slot(
        self,
        job_id: str,
        job_type: str,
        cancel_ctx: JobCancelContext,
        *,
        mode: str,
    ) -> tuple[bool, int, int]:
        """Atomically checks bounded queue limit and reserves a waiting slot before disk persistence."""
        is_gpu = job_type in _GPU_JOB_TYPES
        cap = max(1, int(MAX_JOB_QUEUE_SIZE))
        with self._lock:
            q = self._gpu_queue if is_gpu else self._nongpu_queue
            rmap = self._reserved_gpu if is_gpu else self._reserved_nongpu
            self._prune_queue_unlocked(q)
            depth = len(q) + len(rmap)
            if depth >= cap:
                return False, depth, cap
            ticket = _QueueTicket(job_id, job_type, is_gpu=is_gpu, mode=mode, cancel_ctx=cancel_ctx)
            rmap[job_id] = ticket
            self._tickets[job_id] = ticket
            return True, depth + 1, cap

    def cancel_reservation(self, job_id: str) -> None:
        """Releases a reserved slot if pre-execution persistence fails."""
        with self._lock:
            tk = self._reserved_gpu.pop(job_id, None) or self._reserved_nongpu.pop(job_id, None)
            if tk is not None:
                tk.revoked = True
                tk.grant_event.set()
                tk.done_event.set()
            if self._tickets.get(job_id) is tk:
                self._tickets.pop(job_id, None)

    def activate_reservation(self, job_id: str) -> tuple[int, int]:
        """Moves a reserved ticket into the active dispatch queue and wakes the single scheduler thread."""
        with self._lock:
            tk = self._reserved_gpu.pop(job_id, None)
            is_gpu = True
            if tk is None:
                tk = self._reserved_nongpu.pop(job_id, None)
                is_gpu = False
            if tk is None or tk.revoked:
                return 0, len(self._gpu_queue)
            q = self._gpu_queue if is_gpu else self._nongpu_queue
            self._prune_queue_unlocked(q)
            q.append(tk)
            pos = len(q)
            depth = len(q)
            self._ensure_threads_unlocked(is_gpu=is_gpu)
            if is_gpu:
                self._gpu_cond.notify()
            else:
                self._nongpu_cond.notify()
            return pos, depth

    def can_admit_unlocked_check(self, job_type: str) -> tuple[bool, int, int]:
        """Checks bounded waiting queue capacity without mutating state."""
        is_gpu = job_type in _GPU_JOB_TYPES
        cap = max(1, int(MAX_JOB_QUEUE_SIZE))
        with self._lock:
            q = self._gpu_queue if is_gpu else self._nongpu_queue
            rmap = self._reserved_gpu if is_gpu else self._reserved_nongpu
            self._prune_queue_unlocked(q)
            depth = len(q) + len(rmap)
            return depth < cap, depth, cap

    def enqueue(self, job_id: str, job_type: str, cancel_ctx: JobCancelContext, *, mode: str) -> tuple[int, int]:
        """Enqueues a newly admitted job onto the bounded scheduler queue; returns (1-based queue_position, queue_depth)."""
        is_gpu = job_type in _GPU_JOB_TYPES
        ticket = _QueueTicket(job_id, job_type, is_gpu=is_gpu, mode=mode, cancel_ctx=cancel_ctx)
        with self._lock:
            q = self._gpu_queue if is_gpu else self._nongpu_queue
            self._prune_queue_unlocked(q)
            q.append(ticket)
            self._tickets[job_id] = ticket
            pos = len(q)
            depth = len(q)
            self._ensure_threads_unlocked(is_gpu=is_gpu)
            if is_gpu:
                self._gpu_cond.notify()
            else:
                self._nongpu_cond.notify()
            return pos, depth

    def revoke_queued(self, job_id: str) -> bool:
        """Immediately revokes a queued or reserved ticket without acquiring GUARD.lock."""
        with self._lock:
            tk = self._tickets.pop(job_id, None)
            self._reserved_gpu.pop(job_id, None)
            self._reserved_nongpu.pop(job_id, None)
            if tk is None:
                return False
            tk.revoked = True
            q = self._gpu_queue if tk.is_gpu else self._nongpu_queue
            try:
                q.remove(tk)
            except ValueError:
                pass
            tk.grant_event.set()
            tk.done_event.set()
            if tk.is_gpu:
                self._gpu_cond.notify_all()
            else:
                self._nongpu_cond.notify_all()
            return True

    def wait_for_sync_gpu_slot(
        self, job_id: str, cancel_ctx: JobCancelContext | None = None, poll_interval: float = 0.02
    ) -> None:
        """Blocks a sync GPU caller until the single GPU scheduler grants it the slot, enforcing cancel & lease ownership (P0-1)."""
        with self._lock:
            tk = self._tickets.get(job_id)
        if tk is None:
            own_state, own_reason = _check_live_boot_ownership_detailed()
            if own_state == "fenced":
                raise BootOwnershipLostError(f"同步作业失权中止: {own_reason}")
            return
        while True:
            if tk.fenced_reason or not GUARD.exclusive_boot:
                self.release_sync_gpu_slot(job_id)
                raise BootOwnershipLostError(
                    f"同步作业在排队等待 GPU 期间丧失实例独占权: {tk.fenced_reason or 'non_exclusive'}"
                )
            if tk.revoked or (cancel_ctx is not None and cancel_ctx.is_cancelled()):
                self.release_sync_gpu_slot(job_id)
                raise JobCancelledError("同步作业在排队等待 GPU 期间已确认取消")
            with ASYNC_JOB_LOCK:
                rec = ASYNC_JOBS.get(job_id)
                if rec is not None and rec.get("failure_code") == "boot_ownership_lost":
                    self.release_sync_gpu_slot(job_id)
                    raise BootOwnershipLostError(str(rec.get("error") or "同步作业因实例失权已中止"))
                if rec is not None and (rec.get("status") == "cancelled" or rec.get("cancel_requested")):
                    self.release_sync_gpu_slot(job_id)
                    raise JobCancelledError(str(rec.get("cancel_note") or "同步作业在排队等待 GPU 期间已确认取消"))
            if tk.grant_event.wait(timeout=poll_interval):
                if tk.fenced_reason or not GUARD.exclusive_boot:
                    self.release_sync_gpu_slot(job_id)
                    raise BootOwnershipLostError(
                        f"同步作业获槽时已丧失实例独占权: {tk.fenced_reason or 'non_exclusive'}"
                    )
                if tk.revoked or (cancel_ctx is not None and cancel_ctx.is_cancelled()):
                    self.release_sync_gpu_slot(job_id)
                    raise JobCancelledError("同步作业在排队等待 GPU 期间已确认取消")
                own_state, own_reason = _check_live_boot_ownership_detailed()
                if own_state == "fenced":
                    self.release_sync_gpu_slot(job_id)
                    raise BootOwnershipLostError(f"同步作业获槽复核失权中止: {own_reason}")
                if own_state == "unverified":
                    # Pause until registry readability is restored or fenced.
                    time.sleep(poll_interval)
                    continue
                return

    def release_sync_gpu_slot(self, job_id: str) -> None:
        """Notifies the single GPU scheduler that a sync GPU job has finished or been cancelled."""
        with self._lock:
            tk = self._tickets.pop(job_id, None)
            if tk is not None:
                tk.done_event.set()
                try:
                    self._gpu_queue.remove(tk)
                except ValueError:
                    pass
            if self._gpu_running_job_id == job_id:
                self._gpu_running_job_id = None
            self._gpu_cond.notify_all()

    def queue_position(self, job_id: str) -> int | None:
        """Returns 0 if running on scheduler slot, 1-based position if queued, else None."""
        with self._lock:
            if self._gpu_running_job_id == job_id or self._nongpu_running_job_id == job_id:
                return 0
            for idx, tk in enumerate(self._gpu_queue, start=1):
                if tk.job_id == job_id and not tk.revoked:
                    return idx
            for idx, tk in enumerate(self._nongpu_queue, start=1):
                if tk.job_id == job_id and not tk.revoked:
                    return idx
            return None

    def queue_state(self) -> dict[str, Any]:
        # Strictly read-only with respect to unverified external GPU holds (P0-2): never prune holds on query!
        with self._lock:
            self._prune_queue_unlocked(self._gpu_queue)
            self._prune_queue_unlocked(self._nongpu_queue)
            gpu_depth = len(self._gpu_queue)
            nongpu_depth = len(self._nongpu_queue)
            return {
                "max_queue_size": max(1, int(MAX_JOB_QUEUE_SIZE)),
                "gpu_concurrency_limit": 1,
                "queue_depth": gpu_depth,
                "gpu_queue_depth": gpu_depth,
                "non_gpu_queue_depth": nongpu_depth,
                "gpu_running_job_id": self._gpu_running_job_id,
                "external_gpu_hold_job_ids": sorted(self._external_gpu_hold_jobs),
                "queued_gpu_job_ids": [tk.job_id for tk in self._gpu_queue],
                "scheduler_threads_spawned": self.spawned_thread_count,
            }

    def _gpu_dispatch_loop(self) -> None:
        while True:
            held_to_probe: list[str] = []
            ticket: _QueueTicket | None = None
            with self._lock:
                while True:
                    self._prune_queue_unlocked(self._gpu_queue)
                    self._prune_external_holds_unlocked()
                    if self._external_gpu_hold_jobs:
                        # P0-2: Keep GPU slot occupied while ComfyUI external prompts remain unverified;
                        # release lock while waiting so queued cancellations and queries stay instant.
                        # Only probe passively when a queued GPU job is waiting to run so an idle hold
                        # does not busy-poll ComfyUI or race with teardown after explicit poll confirmation.
                        if self._gpu_queue:
                            held_to_probe = sorted(self._external_gpu_hold_jobs)
                            self._gpu_cond.wait(timeout=0.08)
                            break
                        self._gpu_cond.wait(timeout=0.5)
                        continue
                    if self._gpu_queue:
                        ticket = self._gpu_queue[0]
                        break
                    self._gpu_cond.wait(timeout=0.5)

            if held_to_probe:
                for held_jid in held_to_probe:
                    try:
                        _reverify_unverified_external_cancel_passive(held_jid)
                    except Exception:
                        pass
                continue

            if ticket is None:
                continue

            # P0-1: Check live boot ownership BEFORE popping/starting any queued paid GPU job!
            own_state, own_reason = _check_live_boot_ownership_detailed()
            if own_state == "fenced":
                self.revoke_all_on_ownership_lost(own_reason or "scheduler_dispatch_fenced")
                continue
            if own_state == "unverified":
                time.sleep(0.05)
                continue

            with self._lock:
                self._prune_queue_unlocked(self._gpu_queue)
                self._prune_external_holds_unlocked()
                if self._external_gpu_hold_jobs or not self._gpu_queue or self._gpu_queue[0] is not ticket:
                    continue
                ticket = self._gpu_queue.popleft()
                self._gpu_running_job_id = ticket.job_id

            try:
                if ticket.revoked or ticket.fenced_reason or ticket.cancel_ctx.is_cancelled():
                    continue
                if ticket.mode == "sync":
                    ticket.grant_event.set()
                    while not ticket.done_event.wait(timeout=0.05):
                        if ticket.revoked or ticket.fenced_reason:
                            break
                else:
                    _execute_async_job(ticket.job_id, from_scheduler=True)
            except Exception:
                pass
            finally:
                with self._lock:
                    if self._tickets.get(ticket.job_id) is ticket:
                        self._tickets.pop(ticket.job_id, None)
                    if self._gpu_running_job_id == ticket.job_id:
                        self._gpu_running_job_id = None
                    self._gpu_cond.notify_all()

    def _nongpu_dispatch_loop(self) -> None:
        while True:
            ticket: _QueueTicket | None = None
            with self._lock:
                while True:
                    self._prune_queue_unlocked(self._nongpu_queue)
                    if self._nongpu_queue:
                        ticket = self._nongpu_queue[0]
                        break
                    self._nongpu_cond.wait(timeout=0.5)
            if ticket is None:
                continue
            own_state, own_reason = _check_live_boot_ownership_detailed()
            if own_state == "fenced":
                self.revoke_all_on_ownership_lost(own_reason or "nongpu_dispatch_fenced")
                continue
            if own_state == "unverified":
                time.sleep(0.05)
                continue
            with self._lock:
                self._prune_queue_unlocked(self._nongpu_queue)
                if not self._nongpu_queue or self._nongpu_queue[0] is not ticket:
                    continue
                ticket = self._nongpu_queue.popleft()
                self._nongpu_running_job_id = ticket.job_id
            try:
                if ticket.revoked or ticket.fenced_reason or ticket.cancel_ctx.is_cancelled():
                    continue
                _execute_async_job(ticket.job_id, from_scheduler=True)
            except Exception:
                pass
            finally:
                with self._lock:
                    if self._tickets.get(ticket.job_id) is ticket:
                        self._tickets.pop(ticket.job_id, None)
                    if self._nongpu_running_job_id == ticket.job_id:
                        self._nongpu_running_job_id = None
                    self._nongpu_cond.notify_all()


SCHEDULER = _SingleWorkerScheduler()


def _acquire_gpu_lock_cancellable(
    cancel_ctx: JobCancelContext | None = None,
    *,
    job_id: str | None = None,
    poll_interval: float = 0.05,
) -> bool:
    """Acquires GUARD.lock with cooperative cancellation polling (Q4 P0 #8)."""
    while True:
        if cancel_ctx is not None:
            cancel_ctx.check_cancelled()
        if job_id:
            with ASYNC_JOB_LOCK:
                rec = ASYNC_JOBS.get(job_id)
                if rec is not None and (rec.get("status") == "cancelled" or rec.get("cancel_requested")):
                    raise JobCancelledError(str(rec.get("cancel_note") or "等待 GPU 锁期间已确认取消"))
        if GUARD.lock.acquire(timeout=poll_interval):
            try:
                if cancel_ctx is not None and cancel_ctx.is_cancelled() and not cancel_ctx.is_committed():
                    GUARD.lock.release()
                    cancel_ctx.check_cancelled()
                if job_id:
                    with ASYNC_JOB_LOCK:
                        rec = ASYNC_JOBS.get(job_id)
                        if rec is not None and (rec.get("status") == "cancelled" or rec.get("cancel_requested")):
                            GUARD.lock.release()
                            raise JobCancelledError(str(rec.get("cancel_note") or "等待 GPU 锁期间已确认取消"))
                return True
            except BaseException:
                raise


class _TrainingProgressPublisher:
    """Polls local training_progress.json every 2-5s during Stage 3 and publishes merged changes to Drive (Q10 P1 #3)."""

    def __init__(
        self,
        *,
        monster_id: str,
        job_id: str,
        epochs: int,
        progress_file: Path,
        started_at: str,
        started_unix: float,
        train_stage_started: float,
        interval_sec: float | None = None,
        work_root: Path | None = None,
        drive_root: Path | None = None,
    ):
        self.monster_id = monster_id
        self.job_id = job_id
        self.epochs = int(epochs)
        self.progress_file = progress_file
        self.started_at = started_at
        self.started_unix = started_unix
        self.train_stage_started = train_stage_started
        raw_interval = (
            interval_sec
            if interval_sec is not None
            else float(os.environ.get("MONSTER_TRAIN_PUBLISH_INTERVAL_SEC", str(DEFAULT_TRAIN_PUBLISH_INTERVAL_SEC)))
        )
        self.interval_sec = max(0.05, float(raw_interval))
        self.work_root = work_root if work_root is not None else WORK_ROOT
        self.drive_root = drive_root if drive_root is not None else DRIVE_ROOT
        self._stop_ev = threading.Event()
        self._thread: threading.Thread | None = None
        self._last_fp: str | None = None
        self.published_count: int = 0

    def start(self) -> None:
        if self._thread is not None:
            return
        self._thread = threading.Thread(
            target=self._run_loop,
            daemon=True,
            name=f"train-pub-{self.job_id[:12]}",
        )
        self._thread.start()

    def stop(self) -> None:
        self._stop_ev.set()
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=2.0)

    def _poll_once(self) -> None:
        if self._stop_ev.is_set():
            return
        res = read_json_detailed(self.progress_file)
        if res["state"] != "ok" or not isinstance(res["data"], dict):
            return
        tr = res["data"]
        if str(tr.get("monster_id") or "").strip() not in ("", self.monster_id):
            return
        if str(tr.get("job_id") or "").strip() not in ("", self.job_id):
            return
        with ASYNC_JOB_LOCK:
            live = ASYNC_JOBS.get(self.job_id)
            if live is not None and live.get("status") in TERMINAL_STATUSES:
                return
            live_seq = int(live.get("seq") or 0) if live is not None else None
            live_attempt = int(live.get("attempt") or 1) if live is not None else 1

        epoch = tr.get("epoch")
        completed_batches = tr.get("completed_batches")
        batches_per_epoch = tr.get("batches_per_epoch")
        pct_raw = tr.get("overall_pct", tr.get("stage_pct", 0.0))
        try:
            pct = max(0.0, min(100.0, float(pct_raw or 0.0)))
        except Exception:
            pct = 0.0
        eta_str = str(tr.get("eta_str") or "训练中")
        detail = str(tr.get("detail") or f"DINOv2 训练中 (Epoch {epoch or 0}/{self.epochs})")
        fp = json.dumps(
            {
                "epoch": epoch,
                "completed_batches": completed_batches,
                "batches_per_epoch": batches_per_epoch,
                "pct": round(pct, 1),
                "train_loss": tr.get("train_loss"),
                "val_loss": tr.get("val_loss"),
                "detail": detail,
                "eta_str": eta_str,
            },
            sort_keys=True,
            default=str,
        )
        if fp == self._last_fp:
            return
        self._last_fp = fp
        GUARD.touch(f"Stage3_DINOv2Train:{self.monster_id}")
        extra_fields: dict[str, Any] = {
            "stage_started_unix": self.train_stage_started,
            "stage_completed": bool(tr.get("stage_completed", False)),
        }
        for k in ("epoch", "completed_batches", "batches_per_epoch", "train_loss", "val_loss", "best_val_loss", "lr"):
            if k in tr:
                extra_fields[k] = tr[k]
        # Trainer telemetry NEVER transitions job_status to completed — Worker owns terminal state!
        write_task_progress(
            monster_id=self.monster_id,
            job_id=self.job_id,
            job_type="train_monster_probe",
            stage="training",
            stage_display="训练 DINOv2 姿态头",
            status="running",
            detail=detail,
            epochs=self.epochs,
            overall_pct=pct,
            eta_str=eta_str,
            started_at=self.started_at,
            started_unix=self.started_unix,
            extra=extra_fields,
            seq=live_seq,
            attempt=live_attempt,
            force_drive_sync=True,
            work_root=self.work_root,
            drive_root=self.drive_root,
        )
        self.published_count += 1

    def _run_loop(self) -> None:
        while not self._stop_ev.wait(timeout=self.interval_sec):
            try:
                self._poll_once()
            except Exception:
                pass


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


def _jobs_index_paths(work_root: Path | None = None, drive_root: Path | None = None) -> list[Path]:
    w = work_root if work_root is not None else WORK_ROOT
    d = drive_root if drive_root is not None else DRIVE_ROOT
    return [
        w / "runtime" / "jobs_index.json",
        d / "runtime" / "jobs_index.json",
    ]


def _jobs_index_delta_paths(work_root: Path | None = None, drive_root: Path | None = None) -> list[Path]:
    w = work_root if work_root is not None else WORK_ROOT
    d = drive_root if drive_root is not None else DRIVE_ROOT
    return [
        w / "runtime" / "jobs_index.jsonl",
        d / "runtime" / "jobs_index.jsonl",
    ]


def _active_jobs_index_paths(work_root: Path | None = None, drive_root: Path | None = None) -> list[Path]:
    w = work_root if work_root is not None else WORK_ROOT
    d = drive_root if drive_root is not None else DRIVE_ROOT
    return [
        w / "runtime" / "active_jobs.json",
        d / "runtime" / "active_jobs.json",
    ]


def _safe_int(val: Any, default: int = 0) -> int:
    if isinstance(val, bool) or val is None:
        return default
    try:
        return int(val)
    except Exception:
        return default


def _safe_float(val: Any, default: float = 0.0) -> float:
    if isinstance(val, bool) or val is None:
        return default
    try:
        return float(val)
    except Exception:
        return default


def _safe_str_list(val: Any) -> list[str]:
    """Safely coerces a potentially malformed warnings field into a list of strings without TypeError (P0 #11)."""
    if val is None:
        return []
    if isinstance(val, (list, tuple)):
        return [str(x) for x in val]
    return [f"invalid_warnings_value:{val!r}"]


def _snapshot_async_job(rec: dict[str, Any], *, deduplicated: bool = False) -> dict[str, Any]:
    job_id = str(rec.get("job_id") or "").strip()
    job_type = str(rec.get("job_type") or "unknown").strip() or "unknown"
    monster_id = str(rec.get("monster_id") or "").strip()
    status = str(rec.get("status") or "unknown").strip() or "unknown"
    stage = str(rec.get("stage") or ("queued" if status == "queued" else job_type))
    pct = round(_safe_float(rec.get("overall_pct"), 0.0), 1)
    created_at = rec.get("created_at") or now_taipei_iso()
    snap: dict[str, Any] = {
        "schema_version": PROGRESS_SCHEMA_VERSION,
        "protocol_version": _safe_int(rec.get("protocol_version"), PROTOCOL_VERSION),
        "task_version": str(rec.get("task_version") or JOB_TASK_VERSION),
        "job_id": job_id,
        "job_type": job_type,
        "monster_id": monster_id,
        "attempt": max(1, _safe_int(rec.get("attempt"), 1)),
        "seq": max(0, _safe_int(rec.get("seq"), 0)),
        "status": status,
        "job_status": status,
        "stage": stage,
        "stage_display": rec.get("stage_display") or stage_display_for(stage),
        "stage_pct": pct,
        "overall_pct": pct,
        "review_status": rec.get("review_status")
        or (
            "pending"
            if stage
            in ("stage1_completed", "awaiting_exam_review", "awaiting_reexam_review", "reexam_verification_incomplete")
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
        "input_fingerprint": rec.get("input_fingerprint"),
        "payload_digest": rec.get("payload_digest"),
        "normalized_params": rec.get("normalized_params"),
        "sync_mode": bool(rec.get("sync_mode", False)),
        "worker_boot_id": rec.get("worker_boot_id") or WORKER_BOOT_ID,
        "created_at": created_at,
        "created_unix": rec.get("created_unix"),
        "started_at": rec.get("started_at"),
        "started_unix": rec.get("started_unix"),
        "finished_at": rec.get("finished_at"),
        "finished_unix": rec.get("finished_unix"),
        "updated_at": rec.get("updated_at") or created_at,
        "updated_unix": _safe_float(rec.get("updated_unix"), _safe_float(rec.get("created_unix"), time.time())),
        "result": rec.get("result"),
        "error": rec.get("error"),
    }
    q_pos = SCHEDULER.queue_position(job_id) if job_id and status in ACTIVE_STATUSES else None
    if q_pos is not None:
        snap["queue_position"] = q_pos
    elif rec.get("queue_position") is not None and status == "queued":
        snap["queue_position"] = rec.get("queue_position")
    if rec.get("read_unverified"):
        snap["read_unverified"] = True
    if rec.get("persistence") is not None and isinstance(rec.get("persistence"), dict):
        snap["persistence"] = rec["persistence"]
    if rec.get("warnings") is not None:
        safe_warns = _safe_str_list(rec.get("warnings"))
        if safe_warns:
            snap["warnings"] = safe_warns
    if deduplicated:
        snap["deduplicated"] = True
    return snap


def _job_summary_from_snap(snap: dict[str, Any]) -> dict[str, Any]:
    summary: dict[str, Any] = {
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
        "input_fingerprint": snap.get("input_fingerprint"),
        "payload_digest": snap.get("payload_digest"),
        "protocol_version": snap.get("protocol_version", PROTOCOL_VERSION),
        "task_version": snap.get("task_version", JOB_TASK_VERSION),
        "worker_boot_id": snap["worker_boot_id"],
        "created_at": snap["created_at"],
        "started_at": snap["started_at"],
        "finished_at": snap["finished_at"],
        "updated_at": snap["updated_at"],
        "updated_unix": snap["updated_unix"],
        "error": snap["error"],
    }
    if snap.get("queue_position") is not None:
        summary["queue_position"] = snap["queue_position"]
    return summary


def _append_jsonl_line(path: Path, entry: dict[str, Any]) -> bool:
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        line = json.dumps(entry, ensure_ascii=False, separators=(",", ":")) + "\n"
        with open(path, "a", encoding="utf-8") as fh:
            fh.write(line)
            fh.flush()
            try:
                os.fsync(fh.fileno())
            except OSError:
                pass
        return True
    except Exception:
        return False


def _truncate_file_quiet(path: Path) -> None:
    try:
        if path.exists():
            path.write_text("", encoding="utf-8")
    except Exception:
        pass


class _JobIndexStore:
    """In-memory hydrated index with incremental JSONL append, periodic compaction, and independent active index (A5)."""

    RECENT_CACHE_CAP = 64

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._root_key: tuple[str, str] | None = None
        self._sig: tuple[Any, ...] | None = None
        self._jobs: dict[str, dict[str, Any]] = {}
        self._idempotency: dict[str, str] = {}
        self._fingerprints: dict[str, dict[str, Any]] = {}
        self._active_ids: set[str] = set()
        self._recent_ids: list[str] = []
        self._delta_count: int = 0
        self._last_compact_unix: float = 0.0
        self._index_present: bool = False
        self._index_corrupt: bool = False
        self._index_incomplete: bool = False
        self._unverified_job_ids: set[str] = set()
        self.full_index_write_count: int = 0
        self.delta_append_count: int = 0
        self.compaction_count: int = 0

    @staticmethod
    def _file_sig(p: Path) -> tuple[bool, int, int]:
        try:
            st = p.stat()
            return (True, int(st.st_mtime_ns), int(st.st_size))
        except OSError:
            return (False, 0, 0)

    def _compute_sig(self, w_root: Path, d_root: Path) -> tuple[Any, ...]:
        paths = (
            *_jobs_index_paths(w_root, d_root),
            *_jobs_index_delta_paths(w_root, d_root),
        )
        return tuple(self._file_sig(p) for p in paths)

    def _apply_summary_unlocked(
        self,
        jid: str,
        summary: dict[str, Any],
        *,
        comp_key: str | None = None,
        fp_meta: dict[str, Any] | None = None,
    ) -> None:
        prev = self._jobs.get(jid)
        if prev is not None:
            prev_att = _safe_int(prev.get("attempt"), 1)
            prev_seq = _safe_int(prev.get("seq"), 0)
            prev_term = str(prev.get("status") or "") in TERMINAL_STATUSES
            prev_ts = _safe_float(prev.get("updated_unix"), 0.0)
            new_att = _safe_int(summary.get("attempt"), 1)
            new_seq = _safe_int(summary.get("seq"), 0)
            new_term = str(summary.get("status") or "") in TERMINAL_STATUSES
            new_ts = _safe_float(summary.get("updated_unix"), 0.0)
            if (
                (new_att < prev_att)
                or (new_att == prev_att and prev_term and not new_term)
                or (new_att == prev_att and new_seq > 0 and prev_seq > 0 and new_seq < prev_seq)
                or (new_att == prev_att and new_seq == prev_seq and new_ts < prev_ts and prev_term == new_term)
            ):
                return
        self._jobs[jid] = dict(summary)
        if str(summary.get("status") or "") in ACTIVE_STATUSES:
            self._active_ids.add(jid)
        else:
            self._active_ids.discard(jid)
        c_key = comp_key
        if not c_key and summary.get("idempotency_key"):
            c_key = _idempotency_composite_key(
                str(summary.get("job_type") or ""),
                str(summary.get("monster_id") or ""),
                str(summary.get("idempotency_key") or ""),
            )
        if c_key:
            self._idempotency[c_key] = jid
            meta = (
                fp_meta
                if isinstance(fp_meta, dict)
                else {
                    "job_id": jid,
                    "input_fingerprint": summary.get("input_fingerprint"),
                    "payload_digest": summary.get("payload_digest"),
                    "protocol_version": summary.get("protocol_version", PROTOCOL_VERSION),
                    "task_version": summary.get("task_version", JOB_TASK_VERSION),
                }
            )
            self._fingerprints[c_key] = meta
        self._touch_recent_unlocked(jid)

    def _touch_recent_unlocked(self, jid: str) -> None:
        try:
            self._recent_ids.remove(jid)
        except ValueError:
            pass
        new_ts = _safe_float(self._jobs.get(jid, {}).get("updated_unix"), 0.0)
        inserted = False
        for i, existing_id in enumerate(self._recent_ids):
            ex_ts = _safe_float(self._jobs.get(existing_id, {}).get("updated_unix"), 0.0)
            if new_ts >= ex_ts:
                self._recent_ids.insert(i, jid)
                inserted = True
                break
        if not inserted and len(self._recent_ids) < self.RECENT_CACHE_CAP:
            self._recent_ids.append(jid)
        if len(self._recent_ids) > self.RECENT_CACHE_CAP:
            del self._recent_ids[self.RECENT_CACHE_CAP :]

    def _rebuild_recent_unlocked(self) -> None:
        import heapq

        top = heapq.nlargest(
            self.RECENT_CACHE_CAP,
            self._jobs.items(),
            key=lambda kv: _safe_float(kv[1].get("updated_unix"), 0.0),
        )
        self._recent_ids = [jid for jid, _ in top]

    def ensure_hydrated(self, work_root: Path | None = None, drive_root: Path | None = None) -> None:
        w = (work_root if work_root is not None else WORK_ROOT).resolve()
        d = (drive_root if drive_root is not None else DRIVE_ROOT).resolve()
        rkey = (str(w), str(d))
        sig = self._compute_sig(w, d)
        with self._lock:
            if self._root_key == rkey and self._sig == sig:
                return
            self._root_key = rkey
            self._jobs = {}
            self._idempotency = {}
            self._fingerprints = {}
            self._active_ids = set()
            self._recent_ids = []
            self._delta_count = 0
            self._index_present = False
            self._index_corrupt = False

            best_base: dict[str, Any] | None = None
            best_ts = -1.0
            for path in _jobs_index_paths(w, d):
                res = read_json_detailed(path)
                if res["state"] == "corrupt":
                    self._index_corrupt = True
                    continue
                if res["state"] == "ok" and isinstance(res["data"], dict) and isinstance(res["data"].get("jobs"), dict):
                    self._index_present = True
                    ts = _safe_float(res["data"].get("updated_unix"), 0.0)
                    if ts >= best_ts:
                        best_base = res["data"]
                        best_ts = ts

            if best_base is not None:
                self._last_compact_unix = _safe_float(best_base.get("updated_unix"), time.time())
                for jid, summary in (best_base.get("jobs") or {}).items():
                    if isinstance(summary, dict):
                        s_jid = str(jid)
                        self._jobs[s_jid] = dict(summary)
                        if str(summary.get("status") or "") in ACTIVE_STATUSES:
                            self._active_ids.add(s_jid)
                for ck, jid in (best_base.get("idempotency") or {}).items():
                    self._idempotency[str(ck)] = str(jid)
                for ck, fm in (best_base.get("fingerprints") or {}).items():
                    if isinstance(fm, dict):
                        self._fingerprints[str(ck)] = dict(fm)
                # Ensure active_ids also honors explicit active_job_ids if present.
                for aj in best_base.get("active_job_ids") or []:
                    s_aj = str(aj)
                    if s_aj in self._jobs and str(self._jobs[s_aj].get("status") or "") in ACTIVE_STATUSES:
                        self._active_ids.add(s_aj)
            else:
                self._last_compact_unix = time.time()

            # Replay incremental delta logs from both local and Drive in binary line-by-line mode (P1-4).
            # Trailing truncated JSON or split multi-byte UTF-8 lines NEVER discard earlier valid records!
            delta_lines_total = 0
            for dpath in dedupe_paths_preserve_order(_jobs_index_delta_paths(w, d)):
                valid_evts, had_bad, existed = iter_valid_jsonl_records(dpath)
                if not existed:
                    continue
                if valid_evts:
                    self._index_present = True
                if had_bad:
                    self._index_corrupt = True
                    self._index_incomplete = True
                for evt in valid_evts:
                    jid = str(evt.get("job_id") or "").strip()
                    summary = evt.get("summary")
                    if jid and isinstance(summary, dict):
                        self._apply_summary_unlocked(
                            jid,
                            summary,
                            comp_key=str(evt.get("comp_key") or "").strip() or None,
                            fp_meta=evt.get("fingerprint") if isinstance(evt.get("fingerprint"), dict) else None,
                        )
                        delta_lines_total += 1
            self._delta_count = delta_lines_total
            self._rebuild_recent_unlocked()
            self._sig = self._compute_sig(w, d)

    def mark_unverified_startup(self, unverified_ids: list[str]) -> None:
        with self._lock:
            self._unverified_job_ids.update(str(j).strip() for j in unverified_ids if str(j).strip())
            if self._unverified_job_ids:
                self._index_incomplete = True

    def clear_unverified_startup(self) -> None:
        with self._lock:
            self._unverified_job_ids.clear()
            self._index_incomplete = False

    def get_unverified_job_ids(self) -> list[str]:
        with self._lock:
            return sorted(self._unverified_job_ids)

    def is_incomplete(self, work_root: Path | None = None, drive_root: Path | None = None) -> bool:
        self.ensure_hydrated(work_root=work_root, drive_root=drive_root)
        with self._lock:
            return bool(self._index_incomplete or self._unverified_job_ids)

    def get_snapshot_dict(self, work_root: Path | None = None, drive_root: Path | None = None) -> dict[str, Any]:
        self.ensure_hydrated(work_root=work_root, drive_root=drive_root)
        with self._lock:
            return {
                "schema_version": PROGRESS_SCHEMA_VERSION,
                "jobs": {k: dict(v) for k, v in self._jobs.items()},
                "idempotency": dict(self._idempotency),
                "fingerprints": {k: dict(v) for k, v in self._fingerprints.items()},
                "active_job_ids": sorted(self._active_ids),
                "updated_unix": time.time(),
            }

    def is_healthy_present(self, work_root: Path | None = None, drive_root: Path | None = None) -> tuple[bool, bool]:
        self.ensure_hydrated(work_root=work_root, drive_root=drive_root)
        with self._lock:
            return self._index_present, self._index_corrupt

    def lookup_idempotency(
        self,
        comp_key: str,
        *,
        work_root: Path | None = None,
        drive_root: Path | None = None,
    ) -> str | None:
        self.ensure_hydrated(work_root=work_root, drive_root=drive_root)
        with self._lock:
            return self._idempotency.get(comp_key)

    def get_active_summaries(
        self,
        *,
        work_root: Path | None = None,
        drive_root: Path | None = None,
    ) -> list[dict[str, Any]]:
        self.ensure_hydrated(work_root=work_root, drive_root=drive_root)
        with self._lock:
            out: list[dict[str, Any]] = []
            for jid in list(self._active_ids):
                s = self._jobs.get(jid)
                if s is not None and str(s.get("status") or "") in ACTIVE_STATUSES:
                    out.append(dict(s))
                else:
                    self._active_ids.discard(jid)
            return out

    def get_recent_summaries(
        self,
        *,
        monster_id: str | None = None,
        limit: int = 10,
        work_root: Path | None = None,
        drive_root: Path | None = None,
    ) -> list[dict[str, Any]]:
        self.ensure_hydrated(work_root=work_root, drive_root=drive_root)
        with self._lock:
            if not monster_id:
                return [dict(self._jobs[jid]) for jid in self._recent_ids[:limit] if jid in self._jobs]
            out: list[dict[str, Any]] = []
            for jid in self._recent_ids:
                s = self._jobs.get(jid)
                if s is not None and s.get("monster_id") == monster_id:
                    out.append(dict(s))
                    if len(out) >= limit:
                        return out
            # Only scan remainder if monster_id had fewer than `limit` items in recent top-K.
            seen = {item["job_id"] for item in out}
            extra = [dict(s) for jid, s in self._jobs.items() if jid not in seen and s.get("monster_id") == monster_id]
            extra.sort(key=lambda x: _safe_float(x.get("updated_unix"), 0.0), reverse=True)
            return (out + extra)[:limit]

    def record_incremental_update(
        self,
        snap: dict[str, Any],
        *,
        work_root: Path,
        drive_root: Path,
        write_fn: Any,
        job_local_ok: bool,
        job_drive_ok: bool,
        drive_allowed: bool,
    ) -> tuple[bool, bool, bool]:
        """Appends one incremental index delta and updates tiny active_jobs.json; compacts on threshold/interval."""
        w = work_root.resolve()
        d = drive_root.resolve()
        self.ensure_hydrated(work_root=w, drive_root=d)
        jid = str(snap["job_id"])
        summary = _job_summary_from_snap(snap)
        comp_key = (
            _idempotency_composite_key(snap["job_type"], snap["monster_id"], str(snap["idempotency_key"]))
            if snap.get("idempotency_key")
            else None
        )
        fp_meta = {
            "job_id": jid,
            "input_fingerprint": snap.get("input_fingerprint"),
            "payload_digest": snap.get("payload_digest"),
            "protocol_version": snap.get("protocol_version", PROTOCOL_VERSION),
            "task_version": snap.get("task_version", JOB_TASK_VERSION),
        }
        now = time.time()
        with self._lock:
            was_active = jid in self._active_ids
            self._apply_summary_unlocked(jid, summary, comp_key=comp_key, fp_meta=fp_meta)
            is_active = jid in self._active_ids
            self._delta_count += 1
            self._index_present = True
            should_compact = self._delta_count >= max(1, int(INDEX_COMPACT_THRESHOLD)) or (
                now - self._last_compact_unix
            ) >= max(1.0, float(INDEX_COMPACT_INTERVAL_SEC))
            active_payload = {
                "schema_version": PROGRESS_SCHEMA_VERSION,
                "worker_boot_id": WORKER_BOOT_ID,
                "active_job_ids": sorted(self._active_ids),
                "active_jobs": {aj: dict(self._jobs[aj]) for aj in sorted(self._active_ids) if aj in self._jobs},
                "updated_unix": now,
                "updated_at": now_taipei_str(),
            }

        delta_evt: dict[str, Any] = {
            "op": "upsert",
            "job_id": jid,
            "summary": summary,
            "ts": now,
        }
        if comp_key:
            delta_evt["comp_key"] = comp_key
            delta_evt["fingerprint"] = fp_meta

        local_delta_p, drive_delta_p = _jobs_index_delta_paths(w, d)
        local_active_p, drive_active_p = _active_jobs_index_paths(w, d)

        index_local_ok = False
        index_drive_ok = False
        compacted = False
        live_drive_allowed = bool(drive_allowed and job_drive_ok)

        if should_compact:
            if live_drive_allowed and not _verify_boot_ownership_before_shared_write(drive_root=d):
                live_drive_allowed = False
            c_res = self.compact(
                work_root=w,
                drive_root=d,
                write_fn=write_fn,
                write_local=job_local_ok,
                write_drive=live_drive_allowed,
            )
            index_local_ok = bool(c_res["local_ok"])
            index_drive_ok = bool(c_res["drive_ok"])
            compacted = bool(c_res["ok"])
            if c_res.get("drive_fenced"):
                live_drive_allowed = False
        else:
            if job_local_ok:
                index_local_ok = _append_jsonl_line(local_delta_p, delta_evt)
                if index_local_ok:
                    self.delta_append_count += 1
            if live_drive_allowed:
                # P0-1: Re-verify live boot ownership RIGHT BEFORE each Drive shared write (never reuse stale drive_allowed!).
                if _verify_boot_ownership_before_shared_write(drive_root=d):
                    index_drive_ok = _append_jsonl_line(drive_delta_p, delta_evt)
                    if index_drive_ok:
                        self.delta_append_count += 1
                else:
                    live_drive_allowed = False

        if was_active or is_active:
            if job_local_ok:
                write_fn(local_active_p, active_payload)
            if live_drive_allowed:
                if _verify_boot_ownership_before_shared_write(drive_root=d):
                    write_fn(drive_active_p, active_payload)
                else:
                    live_drive_allowed = False

        with self._lock:
            self._sig = self._compute_sig(w, d)
        return index_local_ok, index_drive_ok, compacted

    def compact(
        self,
        *,
        work_root: Path | None = None,
        drive_root: Path | None = None,
        write_fn: Any | None = None,
        write_local: bool = True,
        write_drive: bool | None = None,
    ) -> dict[str, Any]:
        w = (work_root if work_root is not None else WORK_ROOT).resolve()
        d = (drive_root if drive_root is not None else DRIVE_ROOT).resolve()
        wfn = write_fn if write_fn is not None else atomic_write_json
        self.ensure_hydrated(work_root=w, drive_root=d)
        now = time.time()
        with self._lock:
            idx_payload = {
                "schema_version": PROGRESS_SCHEMA_VERSION,
                "jobs": {k: dict(v) for k, v in self._jobs.items()},
                "idempotency": dict(self._idempotency),
                "fingerprints": {k: dict(v) for k, v in self._fingerprints.items()},
                "active_job_ids": sorted(self._active_ids),
                "updated_unix": now,
                "updated_at": now_taipei_str(),
                "compacted_at": now_taipei_iso(),
            }
            active_payload = {
                "schema_version": PROGRESS_SCHEMA_VERSION,
                "worker_boot_id": WORKER_BOOT_ID,
                "active_job_ids": sorted(self._active_ids),
                "active_jobs": {aj: dict(self._jobs[aj]) for aj in sorted(self._active_ids) if aj in self._jobs},
                "updated_unix": now,
                "updated_at": now_taipei_str(),
            }
        allow_drive = (
            _verify_boot_ownership_before_shared_write(drive_root=d)
            if (write_drive is None or bool(write_drive))
            else False
        )
        drive_fenced = (write_drive is not False) and not allow_drive
        local_idx_p, drive_idx_p = _jobs_index_paths(w, d)
        local_delta_p, drive_delta_p = _jobs_index_delta_paths(w, d)
        local_active_p, drive_active_p = _active_jobs_index_paths(w, d)

        local_ok = bool(wfn(local_idx_p, idx_payload)) if write_local else False
        if allow_drive and not _verify_boot_ownership_before_shared_write(drive_root=d):
            allow_drive = False
            drive_fenced = True
        drive_ok = bool(wfn(drive_idx_p, idx_payload)) if allow_drive else False
        if local_ok:
            self.full_index_write_count += 1
            _truncate_file_quiet(local_delta_p)
            wfn(local_active_p, active_payload)
        if drive_ok:
            self.full_index_write_count += 1
            if _verify_boot_ownership_before_shared_write(drive_root=d):
                _truncate_file_quiet(drive_delta_p)
                if _verify_boot_ownership_before_shared_write(drive_root=d):
                    wfn(drive_active_p, active_payload)
                else:
                    drive_fenced = True
            else:
                drive_fenced = True
        with self._lock:
            if local_ok or drive_ok:
                self._delta_count = 0
                self._last_compact_unix = now
                self._index_present = True
                self._index_corrupt = False
                self.compaction_count += 1
            self._sig = self._compute_sig(w, d)
        return {"ok": local_ok or drive_ok, "local_ok": local_ok, "drive_ok": drive_ok, "drive_fenced": drive_fenced}

    def replace_from_rebuild(
        self,
        rebuilt_idx: dict[str, Any],
        *,
        work_root: Path,
        drive_root: Path,
        local_ok: bool,
        drive_ok: bool,
    ) -> None:
        w = work_root.resolve()
        d = drive_root.resolve()
        local_delta_p, drive_delta_p = _jobs_index_delta_paths(w, d)
        if local_ok:
            _truncate_file_quiet(local_delta_p)
        if drive_ok:
            _truncate_file_quiet(drive_delta_p)
        with self._lock:
            self._root_key = (str(w), str(d))
            self._jobs = {str(k): dict(v) for k, v in (rebuilt_idx.get("jobs") or {}).items() if isinstance(v, dict)}
            self._idempotency = {str(k): str(v) for k, v in (rebuilt_idx.get("idempotency") or {}).items()}
            self._fingerprints = {
                str(k): dict(v) for k, v in (rebuilt_idx.get("fingerprints") or {}).items() if isinstance(v, dict)
            }
            self._active_ids = {jid for jid, s in self._jobs.items() if str(s.get("status") or "") in ACTIVE_STATUSES}
            self._delta_count = 0
            self._last_compact_unix = _safe_float(rebuilt_idx.get("updated_unix"), time.time())
            self._index_present = True
            self._index_corrupt = False
            self._rebuild_recent_unlocked()
            self._sig = self._compute_sig(w, d)


_INDEX_STORE = _JobIndexStore()


def _flush_deferred_revoked_local_persists(
    *,
    work_root: Path | None = None,
    drive_root: Path | None = None,
    writer_fn: Any | None = None,
) -> None:
    """Flushes queued revoked-ticket local-only persists strictly OUTSIDE _ORDERED_PERSIST_LOCK (P1 deadlock fix)."""
    if getattr(_PERSIST_TLS, "in_ordered_persist", False):
        return
    pending: list[dict[str, Any]] = []
    with _DEFERRED_REVOKED_LOCK:
        while _DEFERRED_REVOKED_LOCAL_PERSISTS:
            pending.append(_DEFERRED_REVOKED_LOCAL_PERSISTS.popleft())
    for copy_rec in pending:
        try:
            _persist_job_record(copy_rec, work_root=work_root, drive_root=drive_root, writer_fn=writer_fn)
        except Exception:
            pass


def compact_jobs_index(*, work_root: Path | None = None, drive_root: Path | None = None) -> dict[str, Any]:
    """Compacts incremental jobs_index.jsonl deltas into atomic jobs_index.json snapshots (A5)."""
    with _ORDERED_PERSIST_LOCK:
        _PERSIST_TLS.in_ordered_persist = True
        try:
            res = _INDEX_STORE.compact(work_root=work_root, drive_root=drive_root)
        finally:
            _PERSIST_TLS.in_ordered_persist = False
    _flush_deferred_revoked_local_persists(work_root=work_root, drive_root=drive_root)
    return res


def _load_jobs_index() -> dict[str, Any]:
    return _INDEX_STORE.get_snapshot_dict()


def _persist_job_record(
    rec: dict[str, Any],
    *,
    work_root: Path | None = None,
    drive_root: Path | None = None,
    writer_fn: Any | None = None,
    allow_stale_overwrite: bool = False,
) -> dict[str, Any]:
    """Persists authoritative single-job files + incremental index delta (compacts on threshold) (Q2/Q4/A5)."""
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

    with _ORDERED_PERSIST_LOCK:
        _PERSIST_TLS.in_ordered_persist = True
        try:
            hw = _PERSIST_HIGH_WATER.get(jid)
            if not allow_stale_overwrite and hw is not None:
                hw_att, hw_seq, hw_term = hw
                # Prevent delayed non-terminal/older-seq write from overwriting newer or terminal state.
                if (
                    (attempt < hw_att)
                    or (attempt == hw_att and hw_term and not is_term)
                    or (attempt == hw_att and seq > 0 and hw_seq > 0 and seq < hw_seq)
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
                        "index_compacted": False,
                        "pending_sync": [],
                        "warnings": [],
                    }

            job_local_ok = bool(write_fn(local_job_path, snap))
            drive_allowed = _verify_boot_ownership_before_shared_write(drive_root=d_root)
            job_drive_ok = bool(write_fn(drive_job_path, snap)) if drive_allowed else False
            # P0-1: Re-check live ownership right after Drive job write returns so mid-write takeover immediately fences index writes!
            if drive_allowed and not _verify_boot_ownership_before_shared_write(drive_root=d_root):
                drive_allowed = False

            local_ok = job_local_ok
            drive_ok = job_drive_ok
            ok = local_ok or drive_ok
            if ok:
                index_local_ok, index_drive_ok, index_compacted = _INDEX_STORE.record_incremental_update(
                    snap,
                    work_root=w_root,
                    drive_root=d_root,
                    write_fn=write_fn,
                    job_local_ok=job_local_ok,
                    job_drive_ok=job_drive_ok,
                    drive_allowed=drive_allowed,
                )
                if drive_allowed and not GUARD.exclusive_boot:
                    drive_allowed = False
                prev_att, prev_seq, prev_term = _PERSIST_HIGH_WATER.get(jid, (0, 0, False))
                if attempt > prev_att or seq >= prev_seq or is_term:
                    _PERSIST_HIGH_WATER[jid] = (max(attempt, prev_att), max(seq, prev_seq), prev_term or is_term)
            else:
                # P1-3: Never publish a double-write-failed job record to _INDEX_STORE!
                index_local_ok = False
                index_drive_ok = False
                index_compacted = False
        finally:
            _PERSIST_TLS.in_ordered_persist = False

    _flush_deferred_revoked_local_persists(work_root=w_root, drive_root=d_root, writer_fn=writer_fn)

    pending_sync: list[str] = []
    warnings: list[str] = []
    if not drive_allowed:
        warnings.append("已丧失实例 boot 独占所有权，已禁止向 Drive 写入共享作业与索引状态。")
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
        "drive_fenced": not drive_allowed,
        "durability": durability,
        "local_ok": local_ok,
        "drive_ok": drive_ok,
        "job_local_ok": job_local_ok,
        "job_drive_ok": job_drive_ok,
        "index_local_ok": index_local_ok,
        "index_drive_ok": index_drive_ok,
        "index_compacted": index_compacted,
        "pending_sync": pending_sync,
        "warnings": warnings,
    }


_BOOT_LEASE_LOCK = threading.RLock()
_BOOT_LEASE_STOP_EV: threading.Event | None = None
_BOOT_LEASE_THREAD: threading.Thread | None = None


def _resolve_registry_path(drive_root: Path | None = None, registry_path: Path | None = None) -> Path:
    if registry_path is not None:
        return registry_path
    if drive_root is not None:
        return drive_root / "runtime" / "endpoint_registry.json"
    return _get_registry_path()


def _mark_boot_ownership_lost(reason: str) -> None:
    """Fences this Worker boot immediately upon losing endpoint_registry ownership & revokes unstarted queue tickets (Q2/P0-1)."""
    with GUARD._state_lock:
        GUARD.exclusive_boot = False
        GUARD.accepting_jobs = False
        if GUARD.shutdown_state == "ONLINE":
            GUARD.shutdown_state = "FENCED_NON_EXCLUSIVE"
    with _BOOT_LEASE_LOCK:
        if _BOOT_LEASE_STOP_EV is not None:
            _BOOT_LEASE_STOP_EV.set()
    try:
        SCHEDULER.revoke_all_on_ownership_lost(reason)
    except Exception:
        pass


def _check_live_boot_ownership_detailed(
    *,
    drive_root: Path | None = None,
    registry_path: Path | None = None,
) -> tuple[str, str | None]:
    """Unified live ownership gate distinguishing ('owned', None), ('unverified', err), and ('fenced', reason) (P0-1)."""
    if not GUARD.exclusive_boot:
        return "fenced", "guard_exclusive_boot_false"
    reg_p = _resolve_registry_path(drive_root=drive_root, registry_path=registry_path)
    res = read_json_detailed(reg_p)
    if res["state"] == "missing":
        return "owned", None
    if res["state"] in ("unreadable", "corrupt"):
        return "unverified", f"registry_{res['state']}:{res.get('error')}"
    if res["state"] == "ok" and isinstance(res["data"], dict):
        is_live, reason = _is_other_boot_registry_live(res["data"])
        if is_live:
            _mark_boot_ownership_lost(f"live_ownership_check_fenced_by:{reason}")
            return "fenced", reason
        reg_status = str(res["data"].get("status") or "").upper()
        reg_boot = str(res["data"].get("worker_boot_id") or "").strip()
        if reg_boot and reg_boot != WORKER_BOOT_ID and reg_status == "ONLINE":
            _mark_boot_ownership_lost(f"live_ownership_other_online_boot:{reg_boot}")
            return "fenced", f"other_online_boot:{reg_boot}"
    return "owned", None


def _require_live_boot_ownership(
    job_id: str | None,
    context: str,
    *,
    drive_root: Path | None = None,
) -> None:
    """Fails closed with BootOwnershipLostError before shared Drive writes or subprocess launches (P0-1)."""
    own_state, own_reason = _check_live_boot_ownership_detailed(drive_root=drive_root)
    if own_state != "owned":
        if job_id:
            _abort_job_on_ownership_lost_local_only(job_id, own_reason or f"{context}_{own_state}")
        raise BootOwnershipLostError(f"{context} 未确认实例独占权 ({own_state}: {own_reason})")


def _abort_job_on_ownership_lost_local_only(job_id: str, reason: str) -> None:
    """Marks a job failed/boot_ownership_lost locally ONLY (never writes Drive) when fencing strikes before execution (P0-1)."""
    now = time.time()
    snap_copy: dict[str, Any] | None = None
    with ASYNC_JOB_LOCK:
        rec = ASYNC_JOBS.get(job_id)
        ASYNC_CANCEL_CTXS.pop(job_id, None)
        if rec is not None and rec.get("status") not in TERMINAL_STATUSES:
            _bump_job_seq(rec)
            rec["status"] = "failed"
            rec["interrupted"] = True
            rec["failure_code"] = "boot_ownership_lost"
            rec["error"] = f"Worker 实例已丧失独占租约 ({reason})，已中止执行并禁止写入共享 Drive。"
            rec["detail"] = "实例失权，任务已本地中止（未执行流水线）"
            rec["eta_str"] = "已失权中止"
            rec.pop("queue_position", None)
            rec.pop("_admitting", None)
            rec["finished_at"] = now_taipei_iso()
            rec["finished_unix"] = now
            rec["updated_at"] = now_taipei_str()
            rec["updated_unix"] = now
            _sync_job_indexes_unlocked(job_id, rec)
            snap_copy = dict(rec)
    if snap_copy is not None:
        _persist_job_record(snap_copy)


def _is_other_boot_registry_live(
    reg: dict[str, Any],
    *,
    now: float | None = None,
) -> tuple[bool, str | None]:
    """Single source of truth determining whether another boot holds an active, unexpired ONLINE lease (Round 3 P0 #3)."""
    reg_status = str(reg.get("status") or "").upper()
    reg_boot = str(reg.get("worker_boot_id") or "").strip()
    if reg_status != "ONLINE" or not reg_boot or reg_boot == WORKER_BOOT_ID:
        return False, None
    cur = time.time() if now is None else float(now)
    lease_exp = _safe_float(reg.get("lease_expires_unix"), 0.0)
    hb_ts = _safe_float(reg.get("last_heartbeat_unix"), _safe_float(reg.get("started_at"), 0.0))
    if lease_exp > cur:
        return True, f"active_other_worker_boot:{reg_boot}:lease_remaining={lease_exp - cur:.1f}s"
    if lease_exp <= 0.0:
        if hb_ts <= 0.0:
            return True, f"active_other_worker_boot:{reg_boot}:missing_lease_timestamp"
        age = cur - hb_ts
        if age < BOOT_LEASE_TTL_SEC:
            return True, f"active_other_worker_boot:{reg_boot}:age={age:.1f}s"
    return False, None


def _verify_boot_ownership_before_shared_write(
    *,
    drive_root: Path | None = None,
    registry_path: Path | None = None,
) -> bool:
    """Verifies current WORKER_BOOT_ID still owns Drive shared state before any Drive write (Q2 P0 #3)."""
    if not GUARD.exclusive_boot:
        return False
    reg_p = _resolve_registry_path(drive_root=drive_root, registry_path=registry_path)
    res = read_json_detailed(reg_p)
    if res["state"] == "missing":
        return True
    if res["state"] == "unreadable":
        return False
    if res["state"] == "ok" and isinstance(res["data"], dict):
        is_live, reason = _is_other_boot_registry_live(res["data"])
        if is_live:
            _mark_boot_ownership_lost(f"shared_write_fenced_by:{reason}")
            return False
    return True


def _renew_boot_lease(
    *,
    drive_root: Path | None = None,
    registry_path: Path | None = None,
) -> bool:
    """Refreshes the renewable boot lease timestamp ONLY when this boot owns exclusivity; fences on loss (Q2 P0 #3).

    Lock-order invariant (Round 3 AB-BA fix): _BOOT_LEASE_LOCK is a strict leaf lock — NEVER acquire
    GUARD._state_lock, ASYNC_JOB_LOCK, SCHEDULER._lock, or _ORDERED_PERSIST_LOCK while holding _BOOT_LEASE_LOCK.
    """
    lost_reason: str | None = None
    renewed = False
    with _BOOT_LEASE_LOCK:
        if not GUARD.exclusive_boot:
            return False
        reg_p = _resolve_registry_path(drive_root=drive_root, registry_path=registry_path)
        res = read_json_detailed(reg_p)
        if res["state"] != "ok" or not isinstance(res["data"], dict):
            return False
        reg = dict(res["data"])
        reg_status = str(reg.get("status") or "").upper()
        reg_boot = str(reg.get("worker_boot_id") or "").strip()
        if reg_boot and reg_boot != WORKER_BOOT_ID:
            is_live, reason = _is_other_boot_registry_live(reg)
            if is_live or reg_status == "ONLINE":
                if _BOOT_LEASE_STOP_EV is not None:
                    _BOOT_LEASE_STOP_EV.set()
                lost_reason = f"lease_renew_saw_other_boot:{reason or reg_boot}"
            else:
                return False
        elif reg_status != "ONLINE" or not GUARD.accepting_jobs:
            return False
        else:
            now = time.time()
            reg["last_heartbeat_unix"] = now
            reg["lease_expires_unix"] = now + BOOT_LEASE_TTL_SEC
            reg["updated_at"] = now_taipei_str()
            renewed = bool(atomic_write_json(reg_p, reg))
    if lost_reason is not None:
        # Execute full fencing, ticket revocation, and local-only terminal persistence strictly OUTSIDE _BOOT_LEASE_LOCK!
        _mark_boot_ownership_lost(lost_reason)
        return False
    return renewed


def stop_boot_lease_renewer() -> None:
    """Cleanly stops and joins the autonomous background boot lease renewer thread."""
    global _BOOT_LEASE_STOP_EV, _BOOT_LEASE_THREAD
    with _BOOT_LEASE_LOCK:
        ev = _BOOT_LEASE_STOP_EV
        th = _BOOT_LEASE_THREAD
        _BOOT_LEASE_STOP_EV = None
        _BOOT_LEASE_THREAD = None
    if ev is not None:
        ev.set()
    if th is not None and th.is_alive() and th is not threading.current_thread():
        th.join(timeout=2.0)


def start_boot_lease_renewer(
    *,
    interval_sec: float | None = None,
    drive_root: Path | None = None,
    registry_path: Path | None = None,
) -> None:
    """Starts the autonomous background boot lease renewal thread decoupled from external heartbeats (Q2 P0 #3)."""
    global _BOOT_LEASE_STOP_EV, _BOOT_LEASE_THREAD
    stop_boot_lease_renewer()
    cap_drive = drive_root if drive_root is not None else DRIVE_ROOT
    cap_reg = registry_path if registry_path is not None else _resolve_registry_path(drive_root=cap_drive)
    eff_interval = (
        max(0.02, float(interval_sec))
        if interval_sec is not None
        else max(0.02, min(float(BOOT_LEASE_TTL_SEC) / 3.0, 60.0))
    )
    stop_ev = threading.Event()

    def _lease_loop() -> None:
        while not stop_ev.wait(timeout=eff_interval):
            if not GUARD.exclusive_boot or not GUARD.accepting_jobs:
                break
            try:
                _renew_boot_lease(drive_root=cap_drive, registry_path=cap_reg)
            except Exception:
                pass

    th = threading.Thread(target=_lease_loop, daemon=True, name=f"boot-lease-{WORKER_BOOT_ID[-6:]}")
    with _BOOT_LEASE_LOCK:
        _BOOT_LEASE_STOP_EV = stop_ev
        _BOOT_LEASE_THREAD = th
    th.start()


def register_boot_lease(
    reg_info: dict[str, Any],
    *,
    drive_root: Path | None = None,
    registry_path: Path | None = None,
    start_renewer: bool = True,
) -> dict[str, Any]:
    """Verifies boot exclusivity, writes endpoint_registry.json with lease fields, and starts autonomous renewer (Q2 P0 #3)."""
    cap_drive = drive_root if drive_root is not None else DRIVE_ROOT
    reg_p = _resolve_registry_path(drive_root=cap_drive, registry_path=registry_path)
    exclusive, reason = _check_boot_exclusivity()
    if not exclusive or not GUARD.exclusive_boot:
        _mark_boot_ownership_lost(reason or "non_exclusive_register")
        raise RuntimeError(f"Refusing to register endpoint_registry.json without exclusive boot ownership: {reason}")
    now_boot = time.time()
    payload = {
        **reg_info,
        "worker_boot_id": WORKER_BOOT_ID,
        "status": "ONLINE",
        "started_at": reg_info.get("started_at", now_boot),
        "last_heartbeat_unix": now_boot,
        "lease_expires_unix": now_boot + BOOT_LEASE_TTL_SEC,
        "updated_at": now_taipei_str(),
    }
    reg_p.parent.mkdir(parents=True, exist_ok=True)
    if not atomic_write_json(reg_p, payload):
        raise RuntimeError(f"Failed to write endpoint_registry.json at {reg_p}")
    if start_renewer:
        start_boot_lease_renewer(drive_root=cap_drive, registry_path=reg_p)
    return payload


def _check_boot_exclusivity(exclusive_boot: bool | None = None) -> tuple[bool, str | None]:
    """Verifies whether the current WORKER_BOOT_ID has exclusive ownership over persisted state (Q2 P0 #3)."""
    if exclusive_boot is not None:
        return bool(exclusive_boot), (None if exclusive_boot else "caller_marked_non_exclusive")
    reg_path = _get_registry_path()
    reg_res = read_json_detailed(reg_path)
    if reg_res["state"] == "unreadable":
        return False, f"registry_unreadable:{reg_res['error']}"
    if reg_res["state"] == "ok" and isinstance(reg_res["data"], dict):
        is_live, reason = _is_other_boot_registry_live(reg_res["data"])
        if is_live:
            return False, reason
    return True, None


def _read_job_copies_detailed(job_id: str) -> dict[str, Any]:
    """Reads BOTH local WORK and Drive job files, distinguishing missing / corrupt / unreadable (Q2 P0 #2 & #11)."""
    local_p, drive_p = _job_file_paths(job_id)
    local_res = read_json_detailed(local_p)
    drive_res = read_json_detailed(drive_p)
    diagnostics: list[str] = []
    corrupt_sides: list[str] = []
    unreadable_sides: list[str] = []
    valid_copies: dict[str, dict[str, Any] | None] = {"local": None, "drive": None}

    for side, res in (("local", local_res), ("drive", drive_res)):
        st = res["state"]
        if st == "missing":
            continue
        if st == "unreadable":
            unreadable_sides.append(side)
            diagnostics.append(f"{side}:unreadable:{res['error']}")
            continue
        if st == "corrupt":
            corrupt_sides.append(side)
            diagnostics.append(f"{side}:corrupt:{res['error']}")
            continue
        data = res["data"]
        norm_rec, v_errs = validate_job_record(data, expected_job_id=job_id)
        if norm_rec is None:
            corrupt_sides.append(side)
            diagnostics.append(f"{side}:invalid_schema:{';'.join(v_errs)}")
            continue
        valid_copies[side] = norm_rec

    return {
        "local": valid_copies["local"],
        "drive": valid_copies["drive"],
        "local_status": local_res["state"],
        "drive_status": drive_res["state"],
        "any_unreadable": bool(unreadable_sides),
        "unreadable_sides": unreadable_sides,
        "corrupt_sides": corrupt_sides,
        "diagnostics": diagnostics,
    }


def _read_job_copies(job_id: str) -> tuple[dict[str, Any] | None, dict[str, Any] | None, list[str]]:
    """Backwards-compatible 3-tuple wrapper reading BOTH local WORK and Drive job files without side effects."""
    det = _read_job_copies_detailed(job_id)
    return det["local"], det["drive"], det["diagnostics"]


def _reconcile_job_if_stale_boot(rec: dict[str, Any], *, exclusive: bool = True) -> bool:
    """Marks active jobs from an older Worker boot as interrupted ONLY after verifying exclusivity & both copies (Q2 P0 #2/#3)."""
    if rec.get("status") not in ACTIVE_STATUSES:
        return False
    if rec.get("worker_boot_id") == WORKER_BOOT_ID:
        return False
    if not exclusive or not GUARD.exclusive_boot:
        return False

    jid = str(rec.get("job_id") or "").strip()
    if jid:
        det = _read_job_copies_detailed(jid)
        if det["any_unreadable"]:
            warns = list(rec.get("warnings") or [])
            warns.append(
                f"写前双副本复核发现暂时不可读副本 ({det['unreadable_sides']})，进入只读隔离并禁止覆写旧作业状态。"
            )
            rec["warnings"] = warns
            rec["read_unverified"] = True
            return False
        sel = select_authoritative_job_record([det["local"], det["drive"], rec], job_id=jid)
        if sel["conflict"]:
            if sel["record"]:
                rec.clear()
                rec.update(sel["record"])
                rec["warnings"] = list(sel["warnings"])
            return False
        latest_auth = sel["record"]
        if latest_auth is not None:
            if latest_auth.get("status") not in ACTIVE_STATUSES or latest_auth.get("worker_boot_id") == WORKER_BOOT_ID:
                rec.clear()
                rec.update(latest_auth)
                return False
            rec.clear()
            rec.update(latest_auth)

    now = time.time()
    _bump_job_seq(rec)
    rec["status"] = "failed"
    rec["interrupted"] = True
    rec["failure_code"] = "worker_restarted"
    rec["cancel_confirmed"] = False
    rec["error"] = (
        "Worker 在任务执行期间重启或断开连接，执行端未能确认完成；请勿视作成功，核实 Drive 产物后再决定是否重新提交。"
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


def _load_persisted_job(job_id: str, *, reconcile_stale: bool = True) -> dict[str, Any] | None:
    det = _read_job_copies_detailed(job_id)
    sel = select_authoritative_job_record([det["local"], det["drive"]], job_id=job_id)
    best = sel["record"]
    if best is None:
        return None
    warns = list(sel["warnings"])
    if det["corrupt_sides"]:
        warns.append(f"忽略损坏的作业副本 ({det['corrupt_sides']}): {det['diagnostics']}")
    if det["any_unreadable"]:
        warns.append(
            f"读取作业副本时遇到暂时不可读故障 ({det['unreadable_sides']})，进入只读隔离模式，禁止修复性写回，待恢复后重试。"
        )
        best = dict(best)
        best["read_unverified"] = True
        best["warnings"] = warns
        return best
    if warns:
        best = dict(best)
        best["warnings"] = warns
    if sel["conflict"]:
        return best
    if reconcile_stale:
        exclusive, _ = _check_boot_exclusivity()
        if exclusive and GUARD.exclusive_boot:
            _reconcile_job_if_stale_boot(best, exclusive=True)
    return best


def _is_summary_newer(candidate: dict[str, Any], baseline: dict[str, Any]) -> bool:
    """Monotonic dominance predicate ensuring concurrent terminal/higher-seq updates never regress during rebuild (P1-4)."""
    b_att = _safe_int(baseline.get("attempt"), 1)
    b_seq = _safe_int(baseline.get("seq"), 0)
    b_term = str(baseline.get("status") or "") in TERMINAL_STATUSES
    b_ts = _safe_float(baseline.get("updated_unix"), 0.0)
    c_att = _safe_int(candidate.get("attempt"), 1)
    c_seq = _safe_int(candidate.get("seq"), 0)
    c_term = str(candidate.get("status") or "") in TERMINAL_STATUSES
    c_ts = _safe_float(candidate.get("updated_unix"), 0.0)
    if c_att != b_att:
        return c_att > b_att
    if c_term != b_term:
        return c_term
    if c_seq != b_seq and c_seq > 0 and b_seq > 0:
        return c_seq > b_seq
    return c_ts > b_ts


def rebuild_jobs_index() -> dict[str, Any]:
    """Rebuilds jobs_index.json from authoritative job files, serialized with incremental persistence (Q2/P1-4).

    Phase 1 scans job files outside `_ORDERED_PERSIST_LOCK`; Phase 2 acquires `_ORDERED_PERSIST_LOCK`,
    replays any concurrent delta JSONL and in-memory updates accumulated during the scan so newer
    terminal transitions can NEVER be overwritten back to running, writes compacted snapshots, and
    truncates delta logs only after the merged snapshot succeeds under the same lock.
    """
    job_ids: set[str] = set()
    corrupt_files: list[str] = []
    unreadable_files: list[str] = []
    for jobs_dir in (WORK_ROOT / "runtime" / "jobs", DRIVE_ROOT / "runtime" / "jobs"):
        if not jobs_dir.is_dir():
            continue
        for jf in jobs_dir.glob("*.json"):
            res = read_json_detailed(jf)
            if (
                res["state"] == "ok"
                and isinstance(res["data"], dict)
                and isinstance(res["data"].get("job_id"), str)
                and res["data"]["job_id"].strip()
            ):
                job_ids.add(res["data"]["job_id"].strip())
            else:
                if res["state"] == "unreadable":
                    unreadable_files.append(str(jf))
                elif res["state"] == "corrupt" or res["state"] == "ok":
                    corrupt_files.append(str(jf))
                if jf.stem.strip():
                    job_ids.add(jf.stem.strip())

    rebuilt_jobs: dict[str, Any] = {}
    rebuilt_idem: dict[str, str] = {}
    rebuilt_fps: dict[str, dict[str, Any]] = {}
    quarantined: list[str] = []
    corrupt_jobs: list[str] = []
    unreadable_jobs: list[str] = []
    for jid in sorted(job_ids):
        try:
            det = _read_job_copies_detailed(jid)
            if det["corrupt_sides"]:
                corrupt_jobs.append(jid)
            if det["any_unreadable"]:
                unreadable_jobs.append(jid)
            sel = select_authoritative_job_record([det["local"], det["drive"]], job_id=jid)
            rec = sel["record"]
            if rec is None:
                continue
            if sel["conflict"]:
                quarantined.append(jid)
            snap = _snapshot_async_job(rec)
            summary = _job_summary_from_snap(snap)
            rebuilt_jobs[jid] = summary
            if snap.get("idempotency_key"):
                comp = _idempotency_composite_key(snap["job_type"], snap["monster_id"], str(snap["idempotency_key"]))
                rebuilt_idem[comp] = jid
                rebuilt_fps[comp] = {
                    "job_id": jid,
                    "input_fingerprint": snap.get("input_fingerprint"),
                    "payload_digest": snap.get("payload_digest"),
                    "protocol_version": snap.get("protocol_version", PROTOCOL_VERSION),
                    "task_version": snap.get("task_version", JOB_TASK_VERSION),
                }
        except Exception as exc:
            corrupt_jobs.append(jid)
            corrupt_files.append(f"{jid}:{type(exc).__name__}:{exc}")

    def _merge_newer(
        jid: str, cand: dict[str, Any], comp_key: str | None = None, fp_meta: dict[str, Any] | None = None
    ) -> None:
        existing = rebuilt_jobs.get(jid)
        if existing is None or _is_summary_newer(cand, existing):
            rebuilt_jobs[jid] = dict(cand)
            c_key = comp_key
            if not c_key and cand.get("idempotency_key"):
                c_key = _idempotency_composite_key(
                    str(cand.get("job_type") or ""),
                    str(cand.get("monster_id") or ""),
                    str(cand.get("idempotency_key") or ""),
                )
            if c_key:
                rebuilt_idem[c_key] = jid
                rebuilt_fps[c_key] = (
                    fp_meta
                    if isinstance(fp_meta, dict)
                    else {
                        "job_id": jid,
                        "input_fingerprint": cand.get("input_fingerprint"),
                        "payload_digest": cand.get("payload_digest"),
                        "protocol_version": cand.get("protocol_version", PROTOCOL_VERSION),
                        "task_version": cand.get("task_version", JOB_TASK_VERSION),
                    }
                )

    # Phase 2: Under _ORDERED_PERSIST_LOCK, replay concurrent deltas + in-memory updates, write, and truncate safely!
    with _ORDERED_PERSIST_LOCK:
        _PERSIST_TLS.in_ordered_persist = True
        try:
            for dpath in dedupe_paths_preserve_order(_jobs_index_delta_paths(WORK_ROOT, DRIVE_ROOT)):
                evts, _, _ = iter_valid_jsonl_records(dpath)
                for evt in evts:
                    e_jid = str(evt.get("job_id") or "").strip()
                    e_sum = evt.get("summary")
                    if e_jid and isinstance(e_sum, dict):
                        _merge_newer(
                            e_jid,
                            e_sum,
                            comp_key=str(evt.get("comp_key") or "").strip() or None,
                            fp_meta=evt.get("fingerprint") if isinstance(evt.get("fingerprint"), dict) else None,
                        )
            with ASYNC_JOB_LOCK:
                for m_jid, m_rec in list(ASYNC_JOBS.items()):
                    if m_rec.get("_admitting"):
                        continue
                    m_snap = _snapshot_async_job(m_rec)
                    _merge_newer(str(m_jid), _job_summary_from_snap(m_snap))

            rebuilt_active = sorted(
                jid for jid, summary in rebuilt_jobs.items() if str(summary.get("status") or "") in ACTIVE_STATUSES
            )
            now = time.time()
            idx = {
                "schema_version": PROGRESS_SCHEMA_VERSION,
                "jobs": rebuilt_jobs,
                "idempotency": rebuilt_idem,
                "fingerprints": rebuilt_fps,
                "active_job_ids": rebuilt_active,
                "updated_unix": now,
                "updated_at": now_taipei_str(),
                "rebuilt_from_job_files": True,
            }
            active_idx = {
                "schema_version": PROGRESS_SCHEMA_VERSION,
                "worker_boot_id": WORKER_BOOT_ID,
                "active_job_ids": rebuilt_active,
                "active_jobs": {aj: rebuilt_jobs[aj] for aj in rebuilt_active if aj in rebuilt_jobs},
                "updated_unix": now,
                "updated_at": now_taipei_str(),
            }
            local_idx_path, drive_idx_path = _jobs_index_paths()
            local_active_path, drive_active_path = _active_jobs_index_paths()
            local_ok = bool(atomic_write_json(local_idx_path, idx))
            drive_allowed = _verify_boot_ownership_before_shared_write()
            drive_ok = bool(atomic_write_json(drive_idx_path, idx)) if drive_allowed else False
            if local_ok:
                atomic_write_json(local_active_path, active_idx)
            if drive_ok and _verify_boot_ownership_before_shared_write():
                atomic_write_json(drive_active_path, active_idx)
            else:
                drive_ok = False
            _INDEX_STORE.replace_from_rebuild(
                idx,
                work_root=WORK_ROOT,
                drive_root=DRIVE_ROOT,
                local_ok=local_ok,
                drive_ok=drive_ok and _verify_boot_ownership_before_shared_write(),
            )
            if not unreadable_files and not unreadable_jobs:
                _INDEX_STORE.clear_unverified_startup()
            else:
                _INDEX_STORE.mark_unverified_startup(unreadable_jobs)
        finally:
            _PERSIST_TLS.in_ordered_persist = False
    _flush_deferred_revoked_local_persists()
    return {
        "ok": local_ok or drive_ok,
        "local_ok": local_ok,
        "drive_ok": drive_ok,
        "job_count": len(rebuilt_jobs),
        "active_job_count": len(rebuilt_active),
        "quarantined_jobs": quarantined,
        "corrupt_jobs": corrupt_jobs,
        "corrupt_files": corrupt_files,
        "unreadable_files": unreadable_files,
        "unreadable_jobs": unreadable_jobs,
        "index": idx,
    }


def _scan_disk_for_idempotency(job_type: str, monster_id: str, idempotency_key: str) -> dict[str, Any] | None:
    """O(1) hydrated index lookup outside ASYNC_JOB_LOCK; NEVER scans historical job dirs on healthy hot path (A5/P1-4)."""
    comp = _idempotency_composite_key(job_type, monster_id, idempotency_key)
    jid = _INDEX_STORE.lookup_idempotency(comp)
    if jid:
        loaded = _load_persisted_job(str(jid))
        if loaded is not None:
            return loaded

    index_present, index_corrupt = _INDEX_STORE.is_healthy_present()
    index_incomplete = _INDEX_STORE.is_incomplete()
    if index_present and not index_corrupt and not index_incomplete:
        return None

    # Only rebuild/verify when index is corrupt or incomplete (e.g. startup EIO blocked rebuild) — NEVER on healthy hot path!
    if index_corrupt or index_incomplete:
        rebuilt = rebuild_jobs_index()
        jid_after = _INDEX_STORE.lookup_idempotency(comp)
        if jid_after:
            loaded_after = _load_persisted_job(str(jid_after))
            if loaded_after is not None:
                return loaded_after
        if rebuilt.get("unreadable_files") or rebuilt.get("unreadable_jobs"):
            raise IdempotencyUnverifiedError(
                f"持久化作业副本存在未恢复的读取故障 (unreadable_jobs={rebuilt.get('unreadable_jobs')})，"
                "无法确认幂等键唯一性，已阻止新的付费任务提交。"
            )
    return None


def _build_idempotency_conflict_response(
    existing_rec: dict[str, Any],
    *,
    job_type: str,
    monster_id: str,
    idempotency_key: str,
    requested_fp: dict[str, Any],
    mismatch_reason: str,
) -> dict[str, Any]:
    return {
        "error": "idempotency_conflict",
        "http_status": 409,
        "status": "conflict",
        "job_status": "conflict",
        "conflict": True,
        "mismatch_reason": mismatch_reason,
        "job_type": job_type,
        "monster_id": monster_id,
        "idempotency_key": idempotency_key,
        "existing_job_id": str(existing_rec.get("job_id") or ""),
        "existing_status": str(existing_rec.get("status") or ""),
        "existing_stage": str(existing_rec.get("stage") or ""),
        "existing_input_fingerprint": existing_rec.get("input_fingerprint"),
        "requested_input_fingerprint": requested_fp.get("input_fingerprint"),
        "existing_payload_digest": existing_rec.get("payload_digest"),
        "requested_payload_digest": requested_fp.get("payload_digest"),
        "existing_protocol_version": existing_rec.get("protocol_version"),
        "requested_protocol_version": requested_fp.get("protocol_version"),
        "existing_task_version": existing_rec.get("task_version"),
        "requested_task_version": requested_fp.get("task_version"),
        "worker_boot_id": WORKER_BOOT_ID,
        "detail": (
            f"幂等键冲突 (409/{mismatch_reason})：相同复合键 ({job_type}, {monster_id}, {idempotency_key}) "
            f"携带了与既有作业 {existing_rec.get('job_id')} 不同的参数或输入指纹，"
            "已拦截以防止误返回错误任务结果；请更换新的 idempotency_key 或只读核实原作业。"
        ),
    }


def _admit_job_record(
    job_type: str,
    monster_id: str,
    *,
    payload: dict[str, Any] | None = None,
    sync_mode: bool = False,
    idempotency_key: str | None = None,
) -> tuple[str, dict[str, Any], JobCancelContext | None]:
    """Unified atomic job admission gate shared by sync & async endpoints (Q2/Q3/Q4/A5).

    Returns (outcome, snapshot_or_error_dict, cancel_ctx_or_None) where outcome is:
      - 'admitted': placeholder persisted, registered in ASYNC_JOBS + ASYNC_CANCEL_CTXS, and queued in SCHEDULER
      - 'deduplicated': existing job matched by idempotency_key AND verified input_fingerprint
      - 'conflict': same composite idempotency_key submitted with different params/input_fingerprint (HTTP 409)
      - 'rejected': worker not accepting jobs, non-exclusive read-only, bounded queue full (429), or double persistence failed
    """
    norm_type = str(job_type).strip()
    norm_mid = str(monster_id).strip()
    norm_payload = dict(payload or {})
    idem_key = str(idempotency_key or "").strip() or None
    comp = _idempotency_composite_key(norm_type, norm_mid, idem_key) if idem_key else None
    fp = compute_job_fingerprint(norm_type, norm_mid, norm_payload)

    def _resolve_duplicate_or_conflict(existing_rec: dict[str, Any]) -> tuple[str, dict[str, Any], None]:
        matched, mismatch_reason = check_idempotency_fingerprint_match(existing_rec, fp)
        if not matched:
            return (
                "conflict",
                _build_idempotency_conflict_response(
                    existing_rec,
                    job_type=norm_type,
                    monster_id=norm_mid,
                    idempotency_key=str(idem_key or ""),
                    requested_fp=fp,
                    mismatch_reason=mismatch_reason or "fingerprint_mismatch",
                ),
                None,
            )
        if existing_rec.get("status") in ACTIVE_STATUSES and existing_rec.get("worker_boot_id") != WORKER_BOOT_ID:
            exclusive, _ = _check_boot_exclusivity()
            _reconcile_job_if_stale_boot(existing_rec, exclusive=exclusive)
        with ASYNC_JOB_LOCK:
            _sync_job_indexes_unlocked(str(existing_rec.get("job_id") or ""), existing_rec)
            snap_dup = _snapshot_async_job(existing_rec, deduplicated=True)
        if mismatch_reason == "legacy_record_without_fingerprint":
            warns = list(snap_dup.get("warnings") or [])
            msg = "旧版作业记录缺少参数指纹，按兼容模式命中既有作业。"
            if msg not in warns:
                warns.append(msg)
            snap_dup["warnings"] = warns
        return "deduplicated", snap_dup, None

    # Step 1: O(1) memory idempotency check under short lock; hydrated index lookup OUTSIDE ASYNC_JOB_LOCK!
    owner_ev: threading.Event | None = None
    try:
        while comp is not None:
            wait_ev: threading.Event | None = None
            mem_hit: dict[str, Any] | None = None
            with ASYNC_JOB_LOCK:
                hit_jid = _MEM_IDEMPOTENCY_INDEX.get(comp)
                if hit_jid:
                    cand = ASYNC_JOBS.get(hit_jid)
                    if (
                        cand is not None
                        and cand.get("job_type") == norm_type
                        and cand.get("monster_id") == norm_mid
                        and cand.get("idempotency_key") == idem_key
                    ):
                        mem_hit = cand
                if mem_hit is None:
                    wait_ev = _INFLIGHT_IDEMPOTENCY.get(comp)
                    if wait_ev is None:
                        owner_ev = threading.Event()
                        _INFLIGHT_IDEMPOTENCY[comp] = owner_ev
            if mem_hit is not None:
                return _resolve_duplicate_or_conflict(mem_hit)
            if wait_ev is not None:
                wait_ev.wait(timeout=5.0)
                continue
            # We own the in-flight slot: perform O(1) index lookup OUTSIDE ASYNC_JOB_LOCK!
            try:
                disk_hit = _scan_disk_for_idempotency(norm_type, norm_mid, idem_key)
            except IdempotencyUnverifiedError as unv_exc:
                return (
                    "rejected",
                    {
                        "error": "idempotency_index_unverified",
                        "status": "rejected",
                        "job_status": "rejected",
                        "job_type": norm_type,
                        "monster_id": norm_mid,
                        "idempotency_key": idem_key,
                        "worker_boot_id": WORKER_BOOT_ID,
                        "detail": str(unv_exc),
                    },
                    None,
                )
            if disk_hit is not None:
                with ASYNC_JOB_LOCK:
                    existing = ASYNC_JOBS.setdefault(str(disk_hit["job_id"]), disk_hit)
                return _resolve_duplicate_or_conflict(existing)
            break

        # Step 2: Verify live boot ownership BEFORE admitting any new job (Q2 P0 #3 / P0-1), then atomic gate + queue reservation.
        own_state, own_reason = _check_live_boot_ownership_detailed()
        if own_state == "unverified":
            return (
                "rejected",
                {
                    "error": "worker_ownership_unverified",
                    "status": "rejected",
                    "detail": f"无法确认当前 Worker 实例独占租约 ({own_reason})，暂停受理新任务。",
                    "worker_boot_id": WORKER_BOOT_ID,
                },
                None,
            )

        now = time.time()
        prefix = "msync" if sync_mode else "mjob"
        job_id = f"{prefix}_{secrets.token_hex(8)}"
        cancel_ctx = JobCancelContext(job_id)
        mode = "sync" if sync_mode else "async"
        reserved_slot = False
        reserved_pos = 1

        with GUARD._state_lock:
            if not GUARD.exclusive_boot:
                return (
                    "rejected",
                    {
                        "error": "worker_non_exclusive_read_only",
                        "status": "rejected",
                        "detail": "Worker 未获得实例独占权（或已丧失租约所有权），处于只读隔离模式，禁止接收新任务。",
                        "worker_boot_id": WORKER_BOOT_ID,
                    },
                    None,
                )
            if not GUARD.accepting_jobs:
                return (
                    "rejected",
                    {
                        "error": "worker_shutting_down",
                        "status": "rejected",
                        "detail": "Worker 已停止接单（正在关机），请勿提交新任务。",
                        "worker_boot_id": WORKER_BOOT_ID,
                    },
                    None,
                )
            with ASYNC_JOB_LOCK:
                if comp is not None:
                    hit_jid = _MEM_IDEMPOTENCY_INDEX.get(comp)
                    if hit_jid and hit_jid in ASYNC_JOBS:
                        existing_in = ASYNC_JOBS[hit_jid]
                        matched, mismatch_reason = check_idempotency_fingerprint_match(existing_in, fp)
                        if not matched:
                            return (
                                "conflict",
                                _build_idempotency_conflict_response(
                                    existing_in,
                                    job_type=norm_type,
                                    monster_id=norm_mid,
                                    idempotency_key=str(idem_key or ""),
                                    requested_fp=fp,
                                    mismatch_reason=mismatch_reason or "fingerprint_mismatch",
                                ),
                                None,
                            )
                        return "deduplicated", _snapshot_async_job(existing_in, deduplicated=True), None

                slot_ok, q_depth, q_cap = SCHEDULER.reserve_slot(job_id, norm_type, cancel_ctx, mode=mode)
                if not slot_ok:
                    q_state = SCHEDULER.queue_state()
                    return (
                        "rejected",
                        {
                            "error": "queue_full",
                            "http_status": 429,
                            "status": "rejected",
                            "job_status": "rejected",
                            "job_type": norm_type,
                            "monster_id": norm_mid,
                            "idempotency_key": idem_key,
                            "queue_depth": q_depth,
                            "max_queue_size": q_cap,
                            "queue_state": q_state,
                            "worker_boot_id": WORKER_BOOT_ID,
                            "detail": (
                                f"作业等待队列已满 ({q_depth}/{q_cap})，已按有界队列上限拒绝新提交；"
                                "请等待当前排队任务完成或取消冗余排队任务后再试。"
                            ),
                        },
                        None,
                    )
                reserved_slot = True
                reserved_pos = q_depth

                rec: dict[str, Any] = {
                    "job_id": job_id,
                    "job_type": norm_type,
                    "monster_id": norm_mid,
                    "attempt": 1,
                    "seq": 1,
                    "protocol_version": fp["protocol_version"],
                    "task_version": fp["task_version"],
                    "payload": norm_payload,
                    "normalized_params": fp["normalized_params"],
                    "payload_digest": fp["payload_digest"],
                    "input_fingerprint": fp["input_fingerprint"],
                    "status": "queued",
                    "stage": "queued",
                    "stage_display": stage_display_for("queued"),
                    "queue_position": reserved_pos,
                    "overall_pct": 0.0,
                    "detail": f"作业 {norm_type} 已入队（队列第 {reserved_pos} 位），等待执行...",
                    "eta_str": "排队中",
                    "cancel_requested": False,
                    "cancel_confirmed": False,
                    "cancel_ack": None,
                    "cancel_phase": None,
                    "cancel_note": None,
                    "interrupted": False,
                    "failure_code": None,
                    "idempotency_key": idem_key,
                    "sync_mode": bool(sync_mode),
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
                    "_admitting": True,
                }
                ASYNC_JOBS[job_id] = rec
                ASYNC_CANCEL_CTXS[job_id] = cancel_ctx
                snap_copy = dict(rec)

        # Step 3: Persist placeholder OUTSIDE locks; roll back atomically if both WORK and Drive fail (P1-3)!
        persist_res = _persist_job_record(snap_copy)
        if not persist_res["ok"] or persist_res.get("drive_fenced"):
            if reserved_slot:
                SCHEDULER.cancel_reservation(job_id)
            with ASYNC_JOB_LOCK:
                ASYNC_JOBS.pop(job_id, None)
                _ADMITTING_JOB_IDS.discard(job_id)
                ASYNC_CANCEL_CTXS.pop(job_id, None)
            if persist_res.get("drive_fenced"):
                return (
                    "rejected",
                    {
                        "error": "worker_non_exclusive_read_only",
                        "status": "rejected",
                        "job_id": job_id,
                        "job_type": norm_type,
                        "monster_id": norm_mid,
                        "idempotency_key": idem_key,
                        "persistence": persist_res,
                        "warnings": persist_res["warnings"],
                        "detail": "作业持久化期间实例已丧失 boot 独占权，已拦截启动以防止双实例并发写共享状态。",
                        "worker_boot_id": WORKER_BOOT_ID,
                    },
                    None,
                )
            return (
                "rejected",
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
                None,
            )

        with ASYNC_JOB_LOCK:
            rec_live = ASYNC_JOBS[job_id]
            rec_live.pop("_admitting", None)
            rec_live["persistence"] = persist_res
            if persist_res["warnings"]:
                rec_live["warnings"] = list(persist_res["warnings"])
            _sync_job_indexes_unlocked(job_id, rec_live)

        _renew_boot_lease()
        if not GUARD.exclusive_boot:
            if reserved_slot:
                SCHEDULER.cancel_reservation(job_id)
            _abort_job_on_ownership_lost_local_only(job_id, "admit_renew_boot_lease_lost")
            return (
                "rejected",
                {
                    "error": "worker_non_exclusive_read_only",
                    "status": "rejected",
                    "job_id": job_id,
                    "job_type": norm_type,
                    "monster_id": norm_mid,
                    "idempotency_key": idem_key,
                    "worker_boot_id": WORKER_BOOT_ID,
                    "detail": "作业激活前续租发现已丧失 boot 独占权，已拦截启动。",
                },
                None,
            )

        # Step 4: Activate reserved scheduler slot so single dispatcher picks it up in strict FIFO order!
        q_pos, q_depth_live = SCHEDULER.activate_reservation(job_id)
        with ASYNC_JOB_LOCK:
            rec_live = ASYNC_JOBS.get(job_id)
            if rec_live is not None:
                if q_pos > 0 and rec_live.get("status") == "queued":
                    rec_live["queue_position"] = q_pos
                snap = _snapshot_async_job(rec_live)
            else:
                snap = _snapshot_async_job(snap_copy)
        snap["queue_depth"] = q_depth_live
        snap["max_queue_size"] = max(1, int(MAX_JOB_QUEUE_SIZE))
        snap["queue_state"] = SCHEDULER.queue_state()
        return "admitted", snap, cancel_ctx
    finally:
        if comp is not None and owner_ev is not None:
            with ASYNC_JOB_LOCK:
                if _INFLIGHT_IDEMPOTENCY.get(comp) is owner_ev:
                    _INFLIGHT_IDEMPOTENCY.pop(comp, None)
            owner_ev.set()


VALID_SOP_RELEASE_GATES = ("stage1_candidates_fetched", "final_batch_approved")


def _extract_sop_release_reason(raw_reason: str | None) -> str | None:
    """Normalizes bare or prefixed SOP shutdown reasons (`sop_safe_shutdown:<gate>[:<monster_id>]`) (Round 3 P0 #5)."""
    text = str(raw_reason or "").strip()
    if text in VALID_SOP_RELEASE_GATES:
        return text
    if text.startswith("sop_safe_shutdown:"):
        parts = text.split(":")
        if len(parts) == 2 and parts[1].strip() in VALID_SOP_RELEASE_GATES:
            return parts[1].strip()
        if len(parts) == 3 and parts[1].strip() in VALID_SOP_RELEASE_GATES and parts[2].strip():
            return parts[1].strip()
    return None


def _is_final_batch_approved_on_drive(
    monster_id: str,
    *,
    required_actions: list[str] | None = None,
) -> tuple[bool, str]:
    """Verifies SOP §7.2 final_batch approval from production `stage_state.json` (`sop_ledger`) or legacy ledgers (Q3 P0 #5)."""
    m_drive = DRIVE_ROOT / "monsters" / monster_id
    fb: dict[str, Any] | None = None

    # 1. Production ledger: `save_ledger()` writes into `stage_state.json["sop_ledger"]`.
    st_res = read_json_detailed(m_drive / "stage_state.json")
    if st_res["state"] == "ok" and isinstance(st_res["data"], dict):
        sop_ledger = st_res["data"].get("sop_ledger")
        if isinstance(sop_ledger, dict):
            gates = sop_ledger.get("gates")
            if isinstance(gates, dict) and isinstance(gates.get("final_batch"), dict):
                fb = gates["final_batch"]

    # 2. Legacy/test fallback ledgers (`audit_ledger.json`, `reviews.json`).
    if fb is None:
        for lp in (m_drive / "audit_ledger.json", m_drive / "reviews.json"):
            res = read_json_detailed(lp)
            if res["state"] != "ok" or not isinstance(res["data"], dict):
                continue
            gates = res["data"].get("gates")
            if isinstance(gates, dict) and isinstance(gates.get("final_batch"), dict):
                fb = gates["final_batch"]
                break

    if fb is None:
        return False, "Drive 缺少已批准的 final_batch 审计门禁记录（动作生成完成后默认保留实例待用户验收）"
    if fb.get("user_decision") != "approved" or fb.get("status") != "approved":
        return False, "final_batch 尚未获得用户明确全部满意 (user_decision/status != approved)"
    clips = fb.get("clips")
    if not isinstance(clips, dict) or not clips:
        return False, "final_batch.clips 为空，缺少逐动作批准证据"
    unapproved = [k for k, v in clips.items() if not isinstance(v, dict) or v.get("decision") != "approved"]
    if unapproved:
        return False, f"final_batch 存在未批准动作: {unapproved}"
    if required_actions is not None:
        req = list(dict.fromkeys(str(a).strip() for a in required_actions if str(a).strip()))
        if not req:
            return False, "当前批次动作列表为空，无法核实逐动作审批"
        missing_or_unapproved = [
            a for a in req if not isinstance(clips.get(a), dict) or clips[a].get("decision") != "approved"
        ]
        if missing_or_unapproved:
            return False, f"当前批次存在未获 final_batch 批准的动作: {missing_or_unapproved}"
    return True, "final_batch_approved_verified"


def _maybe_post_job_safe_shutdown(
    *,
    job_type: str,
    monster_id: str,
    job_id: str,
    archive_paths: list[Path],
    review_status: str,
    completed_cleanly: bool,
    terminal_persist_ok: bool = True,
    required_actions: list[str] | None = None,
    archived_by_action: dict[str, Path] | None = None,
) -> dict[str, Any]:
    """Controlled post-job shutdown gate called ONLY after terminal durability, Drive archive & SOP gate approval (Q3 P0 #5)."""
    if not completed_cleanly:
        return {
            "allowed": False,
            "status": "RETAINED",
            "termination_state": "retained",
            "verified_terminated": False,
            "reason": f"auto_shutdown_after_{job_type}",
            "blockers": ["任务未正常完成（失败/取消/部分完成），禁止任务后自动关机。"],
        }
    if not terminal_persist_ok:
        return {
            "allowed": False,
            "status": "RETAINED",
            "termination_state": "retained",
            "verified_terminated": False,
            "reason": f"auto_shutdown_after_{job_type}",
            "blockers": ["作业终态持久化双端失败（durability=failed），禁止自动关机以免丢失产物与状态。"],
        }
    # Archive proof MUST reside strictly inside DRIVE_ROOT (NEVER accept WORK-only files as Drive archive!).
    drive_resolved = DRIVE_ROOT.resolve()

    def _is_valid_drive_file(p: Path | None) -> bool:
        if p is None:
            return False
        try:
            p_res = Path(p).resolve()
            p_res.relative_to(drive_resolved)
            return p_res.is_file() and p_res.stat().st_size > 0
        except Exception:
            return False

    drive_archive_ok = False
    if job_type == "generate_actions_batch":
        req_acts = list(dict.fromkeys(str(a).strip() for a in (required_actions or []) if str(a).strip()))
        if req_acts and isinstance(archived_by_action, dict):
            drive_archive_ok = all(_is_valid_drive_file(archived_by_action.get(act)) for act in req_acts)
        else:
            drive_archive_ok = False
    elif archive_paths:
        drive_archive_ok = all(_is_valid_drive_file(p) for p in archive_paths)

    # SOP §7.2: Only stage1_candidates_fetched or final_batch_approved may release GPU;
    # generate_actions_batch completion MUST retain GPU until EVERY action in this batch is approved & archived!
    if review_status == "pending":
        stage_gate_verified = False
    elif job_type == "generate_actions_batch":
        req_acts = list(dict.fromkeys(str(a).strip() for a in (required_actions or []) if str(a).strip()))
        stage_gate_verified, _ = _is_final_batch_approved_on_drive(
            monster_id,
            required_actions=req_acts,
        )
    else:
        stage_gate_verified = False

    return GUARD.request_safe_shutdown(
        reason="final_batch_approved"
        if stage_gate_verified
        else f"auto_shutdown_after_{job_type}:{monster_id}:{job_id}",
        check_leases=True,
        stage_gate_verified=stage_gate_verified,
        archive_verified=drive_archive_ok,
        require_evidence=True,
        force=False,
    )


def _list_recent_jobs(monster_id: str | None = None, limit: int = 10) -> list[dict[str, Any]]:
    by_id: dict[str, dict[str, Any]] = {}
    for summary in _INDEX_STORE.get_recent_summaries(monster_id=monster_id, limit=max(limit * 2, 16)):
        jid = str(summary.get("job_id") or "").strip()
        if jid:
            by_id[jid] = dict(summary)
    with ASYNC_JOB_LOCK:
        if len(ASYNC_JOBS) <= 256:
            mem_iter = list(ASYNC_JOBS.items())
        else:
            mem_iter = [(jid, ASYNC_JOBS[jid]) for jid in ACTIVE_JOB_IDS if jid in ASYNC_JOBS]
        for jid, rec in mem_iter:
            if monster_id and rec.get("monster_id") != monster_id:
                continue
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
    reconciled.sort(key=lambda x: _safe_float(x.get("updated_unix"), 0.0), reverse=True)
    return reconciled[:limit]


def reconcile_persisted_state_on_startup(*, exclusive_boot: bool | None = None) -> dict[str, Any]:
    """Reconciles persisted job & progress copies on startup without losing Drive/local terminal records (Q2).

    Phase 1: Read-only scan across WORK & Drive to collect unique job_ids (ZERO writes during scan!).
    Phase 2: Read BOTH copies for every job_id, isolating corrupt/unreadable files and running pure selector.
    Phase 3: Only after confirming new-boot exclusivity, sync authoritative terminal copies and mark
             old-boot non-terminal jobs as interrupted; if non-exclusive, lock worker to read-only (accepting_jobs=False).
    """
    exclusive, excl_reason = _check_boot_exclusivity(exclusive_boot)
    warnings: list[str] = []
    with GUARD._state_lock:
        GUARD.exclusive_boot = bool(exclusive)
        if not exclusive:
            GUARD.accepting_jobs = False
    if exclusive:
        # Round 3 P0 #3: If Drive already holds an EXPIRED foreign ONLINE registry, atomically claim ownership
        # BEFORE any startup recovery writes so the old boot is immediately fenced and recovery writes stay consistent.
        reg_p = _get_registry_path()
        reg_res = read_json_detailed(reg_p)
        if reg_res["state"] == "ok" and isinstance(reg_res["data"], dict):
            reg_boot = str(reg_res["data"].get("worker_boot_id") or "").strip()
            reg_status = str(reg_res["data"].get("status") or "").upper()
            other_live, _ = _is_other_boot_registry_live(reg_res["data"])
            if reg_boot and reg_boot != WORKER_BOOT_ID and reg_status == "ONLINE" and not other_live:
                now_claim = time.time()
                claimed_reg = {
                    **reg_res["data"],
                    "worker_boot_id": WORKER_BOOT_ID,
                    "previous_worker_boot_id": reg_boot,
                    "status": "ONLINE",
                    "last_heartbeat_unix": now_claim,
                    "lease_expires_unix": now_claim + BOOT_LEASE_TTL_SEC,
                    "updated_at": now_taipei_str(),
                }
                if not atomic_write_json(reg_p, claimed_reg):
                    exclusive = False
                    excl_reason = "failed_to_claim_expired_registry"
                    with GUARD._state_lock:
                        GUARD.exclusive_boot = False
                        GUARD.accepting_jobs = False
    if not exclusive:
        warnings.append(
            f"未确认新实例独占权 ({excl_reason})，启动对账进入只读隔离模式（accepting_jobs=False）："
            "禁止覆盖注册表、禁止接单、禁止将旧 boot 活动作业改写为 interrupted，请人工核实是否双实例同时在线。"
        )

    # Phase 1: Pure read-only discovery of all job_ids across both roots (no writes, never crash on bad JSON!).
    discovered_ids: set[str] = set()
    corrupt_files: list[str] = []
    unreadable_files: list[str] = []
    for jobs_dir in (WORK_ROOT / "runtime" / "jobs", DRIVE_ROOT / "runtime" / "jobs"):
        if not jobs_dir.is_dir():
            continue
        for jf in jobs_dir.glob("*.json"):
            res = read_json_detailed(jf)
            if res["state"] == "ok" and isinstance(res["data"], dict):
                raw_jid = res["data"].get("job_id")
                if isinstance(raw_jid, str) and raw_jid.strip():
                    discovered_ids.add(raw_jid.strip())
                else:
                    corrupt_files.append(str(jf))
                    warnings.append(f"忽略缺少有效 job_id 的作业文件（保留原件待查）: {jf}")
                    if jf.stem.strip():
                        discovered_ids.add(jf.stem.strip())
            elif res["state"] == "unreadable":
                unreadable_files.append(str(jf))
                warnings.append(f"发现暂时不可读作业文件（只读隔离）: {jf} ({res.get('error')})")
                if jf.stem.strip():
                    discovered_ids.add(jf.stem.strip())
            elif res["state"] == "corrupt":
                corrupt_files.append(str(jf))
                warnings.append(f"发现结构损坏作业文件（保留原件待查）: {jf} ({res.get('error')})")
                if jf.stem.strip():
                    discovered_ids.add(jf.stem.strip())

    interrupted_jobs: list[str] = []
    preserved_terminal_jobs: list[str] = []
    quarantined_jobs: list[str] = []
    unreconciled_active_jobs: list[str] = []
    unverified_read_jobs: list[str] = []
    corrupt_jobs: list[str] = []

    # Phase 2 & 3: Read BOTH copies completely before any decision or write; isolate any per-record exception (P0 #11).
    for jid in sorted(discovered_ids):
        try:
            det = _read_job_copies_detailed(jid)
            local_rec = det["local"]
            drive_rec = det["drive"]
            if det["corrupt_sides"]:
                corrupt_jobs.append(jid)
                warnings.append(f"作业 {jid} 存在损坏副本 ({det['corrupt_sides']}): {det['diagnostics']}")
            if det["any_unreadable"]:
                unverified_read_jobs.append(jid)
                warnings.append(
                    f"作业 {jid} 存在暂时不可读副本 ({det['unreadable_sides']})，进入只读隔离并禁止覆写状态: {det['diagnostics']}"
                )
                sel_partial = select_authoritative_job_record([local_rec, drive_rec], job_id=jid)
                if sel_partial["record"] is not None:
                    partial_rec = dict(sel_partial["record"])
                    partial_rec["read_unverified"] = True
                    partial_rec["warnings"] = _safe_str_list(sel_partial.get("warnings")) + [
                        f"读取副本失败 ({det['unreadable_sides']})，禁止覆写状态。"
                    ]
                    with ASYNC_JOB_LOCK:
                        ASYNC_JOBS[jid] = partial_rec
                continue

            sel = select_authoritative_job_record([local_rec, drive_rec], job_id=jid)
            auth_rec = sel["record"]
            if auth_rec is None:
                continue
            warnings.extend(_safe_str_list(sel.get("warnings")))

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
        except Exception as exc:
            corrupt_jobs.append(jid)
            warnings.append(f"隔离异常作业记录 {jid}（保留原件待查）: {type(exc).__name__}: {exc}")

    # Rebuild jobs_index.json from authoritative job files when exclusive and no unreadability blocked reads.
    index_rebuild_result: dict[str, Any] | None = None
    if unverified_read_jobs:
        _INDEX_STORE.mark_unverified_startup(unverified_read_jobs)
    elif exclusive and discovered_ids:
        index_rebuild_result = rebuild_jobs_index()

    # Reconcile global current_task_progress.json without wiping terminal results or writing in read-only mode.
    global_candidates: list[dict[str, Any]] = []
    global_any_unreadable = False
    for p in (
        WORK_ROOT / "runtime" / "current_task_progress.json",
        DRIVE_ROOT / "runtime" / "current_task_progress.json",
    ):
        gres = read_json_detailed(p)
        if gres["state"] == "ok" and isinstance(gres["data"], dict):
            global_candidates.append(gres["data"])
        elif gres["state"] == "unreadable":
            global_any_unreadable = True
            warnings.append(f"全局进度文件暂时不可读（跳过覆写）: {p} ({gres.get('error')})")
    latest_global = _select_newest_progress(global_candidates, live_boot_id=WORKER_BOOT_ID)

    if exclusive and not global_any_unreadable:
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
            if jid and jid in unverified_read_jobs:
                pass  # Keep untouched when job mirror had transient read error
            else:
                authoritative_job = _load_persisted_job(jid, reconcile_stale=False) if jid else None
                if authoritative_job is not None and (
                    authoritative_job.get("status") == "conflict_quarantined"
                    or authoritative_job.get("read_unverified")
                ):
                    pass  # Keep quarantined/unverified untouched
                elif authoritative_job is not None and authoritative_job.get("status") in TERMINAL_STATUSES:
                    write_task_progress(
                        monster_id=authoritative_job.get("monster_id") or mid,
                        job_id=jid,
                        job_type=str(authoritative_job.get("job_type") or ""),
                        stage=str(authoritative_job.get("stage") or "idle"),
                        stage_display=str(
                            authoritative_job.get("stage_display")
                            or stage_display_for(str(authoritative_job.get("stage") or "idle"))
                        ),
                        status=str(authoritative_job["status"]),
                        detail=str(authoritative_job.get("detail") or ""),
                        overall_pct=_safe_float(authoritative_job.get("overall_pct"), 0.0),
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
                        seq=_safe_int(authoritative_job.get("seq"), 0) or None,
                        attempt=max(1, _safe_int(authoritative_job.get("attempt"), 1)),
                        force_drive_sync=True,
                    )
                else:
                    write_task_progress(
                        monster_id=mid,
                        job_id=jid,
                        job_type=str(latest_global.get("job_type") or ""),
                        stage=str(latest_global.get("stage") or "idle"),
                        stage_display=str(
                            latest_global.get("stage_display")
                            or stage_display_for(str(latest_global.get("stage") or "idle"))
                        ),
                        status="failed",
                        detail="任务因 Worker 重启而中断（未确认完成），请核实产物后决定是否重提。",
                        overall_pct=_safe_float(latest_global.get("overall_pct"), 0.0),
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
            for target in dedupe_paths_preserve_order(
                [
                    WORK_ROOT / "runtime" / "current_task_progress.json",
                    DRIVE_ROOT / "runtime" / "current_task_progress.json",
                ]
            ):
                _write_progress_target_monotonic(target, preserved, atomic_write_json)

    return {
        "worker_boot_id": WORKER_BOOT_ID,
        "exclusive_boot": exclusive,
        "read_only": not exclusive,
        "accepting_jobs": bool(GUARD.accepting_jobs),
        "interrupted_jobs": interrupted_jobs,
        "preserved_terminal_jobs": preserved_terminal_jobs,
        "quarantined_jobs": quarantined_jobs,
        "unreconciled_active_jobs": unreconciled_active_jobs,
        "unverified_read_jobs": unverified_read_jobs,
        "corrupt_jobs": corrupt_jobs,
        "corrupt_files": corrupt_files,
        "unreadable_files": unreadable_files,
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
        _sync_job_indexes_unlocked(job_id, rec)
        snap_copy = dict(rec)
    persist_res = _persist_job_record(snap_copy)
    with ASYNC_JOB_LOCK:
        if job_id in ASYNC_JOBS:
            ASYNC_JOBS[job_id]["persistence"] = persist_res
    return persist_res


def _create_sync_job_record(job_type: str, monster_id: str) -> str:
    """Admits a synchronous job through the unified atomic gate; raises RuntimeError/BootOwnershipLostError if rejected (Q2/Q3/P0-1)."""
    outcome, info, _ = _admit_job_record(job_type, monster_id, sync_mode=True)
    if outcome == "rejected":
        err_code = str(info.get("error") or "")
        msg = f"Sync job admission rejected ({err_code}): {info.get('detail')}"
        if err_code in ("worker_non_exclusive_read_only", "worker_ownership_unverified"):
            raise BootOwnershipLostError(msg)
        raise RuntimeError(msg)
    return str(info["job_id"])


def _mark_sync_job_running(job_id: str, job_type: str) -> None:
    """Transitions a sync job from queued -> running right after acquiring GUARD.lock, enforcing boot ownership (Q4/P0-1)."""
    own_state, own_reason = _check_live_boot_ownership_detailed()
    if own_state == "fenced":
        _abort_job_on_ownership_lost_local_only(job_id, own_reason or "sync_before_running")
        raise BootOwnershipLostError(f"同步作业在启动前丧失实例独占权: {own_reason}")
    if own_state == "unverified":
        raise BootOwnershipLostError(f"同步作业启动前无法确认实例独占权: {own_reason}")
    now = time.time()
    snap_copy: dict[str, Any] | None = None
    with ASYNC_JOB_LOCK:
        rec = ASYNC_JOBS.get(job_id)
        if rec is None:
            return
        if rec.get("failure_code") == "boot_ownership_lost" or not GUARD.exclusive_boot:
            raise BootOwnershipLostError(str(rec.get("error") or "同步作业因实例失权已中止"))
        if rec.get("status") == "cancelled" or rec.get("cancel_requested"):
            raise JobCancelledError(str(rec.get("cancel_note") or "等待 GPU 锁期间已确认取消"))
        if rec.get("status") == "queued":
            _bump_job_seq(rec)
            rec["status"] = "running"
            rec["stage"] = job_type
            rec["stage_display"] = stage_display_for(job_type)
            rec["queue_position"] = 0
            rec["started_at"] = now_taipei_iso()
            rec["started_unix"] = now
            rec["updated_at"] = now_taipei_str()
            rec["updated_unix"] = now
            _sync_job_indexes_unlocked(job_id, rec)
            snap_copy = dict(rec)
    if snap_copy is not None:
        persist_res = _persist_job_record(snap_copy)
        with ASYNC_JOB_LOCK:
            if job_id in ASYNC_JOBS:
                ASYNC_JOBS[job_id]["persistence"] = persist_res
        if persist_res.get("drive_fenced") or not GUARD.exclusive_boot:
            _abort_job_on_ownership_lost_local_only(job_id, "sync_start_persist_drive_fenced")
            raise BootOwnershipLostError("同步作业启动持久化期间已丧失实例独占权 (drive_fenced)，已中止执行。")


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
    cancel_ack: str | None = None,
    cancel_phase: str | None = None,
    cancel_note: str | None = None,
    review_status: str | None = None,
) -> dict[str, Any] | None:
    now = time.time()
    with ASYNC_JOB_LOCK:
        rec = ASYNC_JOBS.get(job_id)
        if rec is None:
            ASYNC_CANCEL_CTXS.pop(job_id, None)
            return None
        if status == "cancelling" and rec.get("status") in TERMINAL_STATUSES:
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
        if cancel_ack is not None:
            rec["cancel_ack"] = cancel_ack
        if cancel_phase is not None:
            rec["cancel_phase"] = cancel_phase
        if cancel_note is not None:
            rec["cancel_note"] = cancel_note
        if status == "cancelled" and cancel_confirmed:
            rec["cancel_phase"] = cancel_phase or "execution_confirmed"
            rec["cancel_ack"] = cancel_ack or "cancelled_confirmed"
        elif status == "completed" and rec.get("cancel_requested"):
            rec["cancel_phase"] = "completed_before_cancel"
            rec["cancel_ack"] = "completed_before_cancel"
        if review_status is not None:
            rec["review_status"] = review_status
        if status in TERMINAL_STATUSES:
            rec["finished_at"] = now_taipei_iso()
            rec["finished_unix"] = now
            rec.pop("queue_position", None)
        rec["updated_at"] = now_taipei_str()
        rec["updated_unix"] = now
        _sync_job_indexes_unlocked(job_id, rec)
        snap_copy = dict(rec)
        ASYNC_CANCEL_CTXS.pop(job_id, None)
    persist_res = _persist_job_record(snap_copy)
    with ASYNC_JOB_LOCK:
        if job_id in ASYNC_JOBS:
            ASYNC_JOBS[job_id]["persistence"] = persist_res
            if not persist_res["ok"]:
                warns = _safe_str_list(ASYNC_JOBS[job_id].get("warnings"))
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
        for p in dedupe_paths_preserve_order(
            [
                WORK_ROOT / "work" / probe_mid / "task_progress.json",
                DRIVE_ROOT / "monsters" / probe_mid / "task_progress.json",
            ]
        ):
            cand, err = read_json_with_diagnostics(p)
            if err:
                diagnostics.append(err)
            if cand:
                scoped_progress_candidates.append(cand)

    global_progress_candidates: list[dict[str, Any]] = []
    for p in dedupe_paths_preserve_order(
        [
            WORK_ROOT / "runtime" / "current_task_progress.json",
            DRIVE_ROOT / "runtime" / "current_task_progress.json",
        ]
    ):
        cand, err = read_json_with_diagnostics(p)
        if err:
            diagnostics.append(err)
        if cand:
            global_progress_candidates.append(cand)

    if not probe_mid and global_progress_candidates:
        newest_g = _select_newest_progress(global_progress_candidates, live_boot_id=WORKER_BOOT_ID)
        if newest_g:
            probe_mid = str(newest_g.get("monster_id") or "").strip()

    # Pull job_candidates for referenced job_ids across scoped & global files so authoritative job owns terminal status (Q5 P0 #10).
    if not jid:
        ref_jids = {
            str(c.get("job_id") or "").strip()
            for c in (*scoped_progress_candidates, *global_progress_candidates)
            if c.get("job_id") and (not mid or str(c.get("monster_id") or "").strip() == mid)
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
        for p in dedupe_paths_preserve_order(
            [
                WORK_ROOT / "work" / probe_mid / "training_progress.json",
                DRIVE_ROOT / "monsters" / probe_mid / "training_progress.json",
            ]
        ):
            cand, err = read_json_with_diagnostics(p)
            if err:
                diagnostics.append(err)
            if cand:
                train_progress_candidates.append(cand)

    q_state = SCHEDULER.queue_state()
    worker_info = {
        "worker_state": "BUSY" if GUARD.busy else ("TERMINATING" if GUARD.shutdown_state == "TERMINATING" else "READY"),
        "worker_busy": bool(GUARD.busy),
        "worker_boot_id": WORKER_BOOT_ID,
        "worker_capabilities": dict(WORKER_CAPABILITIES),
        "idle_timeout_sec": GUARD.idle_timeout_sec,
        "online": not GUARD.stopped,
        "queue_depth": q_state["queue_depth"],
        "max_queue_size": q_state["max_queue_size"],
        "queue_state": q_state,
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


def _collect_active_jobs_for_heartbeat() -> list[dict[str, Any]]:
    """Reads active jobs directly from independent in-memory & disk active indexes in O(|active|) (A5)."""
    by_id: dict[str, dict[str, Any]] = {}
    for summary in _INDEX_STORE.get_active_summaries():
        jid = str(summary.get("job_id") or "").strip()
        if not jid:
            continue
        if summary.get("worker_boot_id") != WORKER_BOOT_ID:
            loaded = _load_persisted_job(jid, reconcile_stale=bool(GUARD.exclusive_boot))
            if loaded is None or loaded.get("status") not in ACTIVE_STATUSES:
                continue
            by_id[jid] = _snapshot_async_job(loaded)
        else:
            by_id[jid] = dict(summary)
    with ASYNC_JOB_LOCK:
        for jid in list(ACTIVE_JOB_IDS):
            rec = ASYNC_JOBS.get(jid)
            if rec is None or rec.get("status") not in ACTIVE_STATUSES:
                ACTIVE_JOB_IDS.discard(jid)
                by_id.pop(jid, None)
                continue
            by_id[jid] = _snapshot_async_job(rec)
        # Ensure jobs in memory that transitioned to terminal are never stale in disk active cache.
        for jid in list(by_id.keys()):
            mem_rec = ASYNC_JOBS.get(jid)
            if mem_rec is not None and mem_rec.get("status") not in ACTIVE_STATUSES:
                by_id.pop(jid, None)

    def _active_sort_key(item: dict[str, Any]) -> tuple[int, int, float]:
        st = str(item.get("status") or "")
        st_rank = 0 if st in ("running", "cancelling") else 1
        qp = _safe_int(item.get("queue_position"), 999999)
        ts = _safe_float(item.get("updated_unix"), 0.0)
        return (st_rank, qp, -ts)

    return sorted(by_id.values(), key=_active_sort_key)


def api_heartbeat() -> str:
    """Endpoint 0: Returns worker status + GPU telemetry + independent active/queue index + capabilities (A5)."""
    _renew_boot_lease()
    _, _, comp_w, comp_h = studio_resolution()
    active_jobs = _collect_active_jobs_for_heartbeat()
    queued_count = sum(1 for r in active_jobs if r.get("status") == "queued")
    running_count = sum(1 for r in active_jobs if r.get("status") in ("running", "cancelling"))
    q_state = SCHEDULER.queue_state()
    q_state["active_job_count"] = len(active_jobs)
    q_state["queued_job_count"] = queued_count
    q_state["running_job_count"] = running_count
    recent = _list_recent_jobs(limit=10)
    active_job = active_jobs[0] if active_jobs else None
    last_job = recent[0] if recent else None
    payload = {
        **runtime_metadata(),
        "status": "BUSY"
        if (GUARD.busy or running_count > 0)
        else ("TERMINATING" if GUARD.shutdown_state == "TERMINATING" else "READY"),
        "current_job": GUARD.current_job,
        "accepting_jobs": bool(GUARD.accepting_jobs),
        "exclusive_boot": bool(GUARD.exclusive_boot),
        "shutdown_state": GUARD.shutdown_state,
        "active_job_count": len(active_jobs),
        "queued_job_count": queued_count,
        "running_job_count": running_count,
        "max_queue_size": q_state["max_queue_size"],
        "queue_depth": q_state["queue_depth"],
        "queue_state": q_state,
        "worker_boot_id": WORKER_BOOT_ID,
        "worker_capabilities": dict(WORKER_CAPABILITIES),
        "active_job": active_job,
        "active_jobs": active_jobs,
        "last_job": last_job,
        "recent_jobs": recent,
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

    gpu_lock_acquired = False
    try:
        try:
            if own_sync_job:
                SCHEDULER.wait_for_sync_gpu_slot(active_job_id, cancel_ctx=cancel_ctx)
            _acquire_gpu_lock_cancellable(cancel_ctx, job_id=active_job_id)
            gpu_lock_acquired = True
            if own_sync_job:
                _mark_sync_job_running(active_job_id, "rig_candidates")
            own_state, own_reason = _check_live_boot_ownership_detailed()
            if own_state != "owned":
                _abort_job_on_ownership_lost_local_only(active_job_id, own_reason or f"rig_candidates_{own_state}")
                raise BootOwnershipLostError(f"rig_candidates 启动前未确认实例独占权 ({own_state}: {own_reason})")
            GUARD.busy = True
            GUARD.touch(f"Stage1_SkinTokens:{monster_id}")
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
            _require_live_boot_ownership(active_job_id, "rig_candidates_post_free_vram")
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
            rig_sub_env = _build_subprocess_env(monster_id=monster_id, job_id=active_job_id, job_type="rig_candidates")
            cands = run_stage1_skintokens_candidates(
                archived_input,
                cand_dir,
                num_candidates=4,
                run_cmd_fn=lambda cmd, cwd=None: _run_managed_subprocess(
                    cmd,
                    cancel_ctx=cancel_ctx,
                    env=rig_sub_env,
                    cwd=cwd,
                ),
            )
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
        except BootOwnershipLostError:
            raise
        except JobCancelledError as exc:
            reason = str(exc) or "执行端已确认取消候选骨骼生成任务"
            if gpu_lock_acquired:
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
                    stage=last_stage if gpu_lock_acquired else "queued",
                    stage_display=last_stage_display if gpu_lock_acquired else "已取消（排队等锁阶段）",
                    detail=f"任务已在执行端确认取消：{reason}",
                    overall_pct=last_pct if gpu_lock_acquired else 0.0,
                    eta_str="已取消",
                    cancel_confirmed=True,
                    cancel_ack="cancelled_confirmed",
                    cancel_phase="execution_confirmed" if gpu_lock_acquired else "queued_revoked",
                    cancel_note=reason,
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
            if gpu_lock_acquired:
                GUARD.busy = False
                GUARD.touch("IDLE")
    finally:
        if gpu_lock_acquired:
            GUARD.lock.release()
        if own_sync_job:
            SCHEDULER.release_sync_gpu_slot(active_job_id)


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

    gpu_lock_acquired = False
    completed_cleanly = False
    terminal_persist_ok = True
    archive_paths: list[Path] = []
    try:
        try:
            if own_sync_job:
                SCHEDULER.wait_for_sync_gpu_slot(active_job_id, cancel_ctx=cancel_ctx)
            _acquire_gpu_lock_cancellable(cancel_ctx, job_id=active_job_id)
            gpu_lock_acquired = True
            if own_sync_job:
                _mark_sync_job_running(active_job_id, "train_monster_probe")
            own_state, own_reason = _check_live_boot_ownership_detailed()
            if own_state != "owned":
                _abort_job_on_ownership_lost_local_only(active_job_id, own_reason or f"train_monster_probe_{own_state}")
                raise BootOwnershipLostError(f"train_monster_probe 启动前未确认实例独占权 ({own_state}: {own_reason})")
            GUARD.busy = True
            GUARD.touch(f"Stage2_3_4_TrainExam:{monster_id}")
            if cancel_ctx is not None:
                cancel_ctx.check_cancelled()
            free_comfyui_vram()
            # P0-1: Re-verify live boot ownership after blocking /free BEFORE writing character files or spawning Popen!
            _require_live_boot_ownership(active_job_id, "train_monster_probe_post_free_vram")
            m_drive = DRIVE_ROOT / "monsters" / monster_id
            m_drive.mkdir(parents=True, exist_ok=True)
            m_work = WORK_ROOT / "work" / monster_id
            m_work.mkdir(parents=True, exist_ok=True)

            blend_path = m_drive / "rigged_pruned.blend"
            meta_path = m_drive / "studio_rig_meta.json"
            if custom_blend_file and Path(custom_blend_file).exists():
                _require_live_boot_ownership(active_job_id, "train_monster_probe_pre_write_blend")
                shutil.copy2(custom_blend_file, blend_path)
            if custom_meta_json and custom_meta_json.strip():
                _require_live_boot_ownership(active_job_id, "train_monster_probe_pre_write_meta")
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
                _require_live_boot_ownership(active_job_id, "train_monster_probe_pre_render_3000")
                _run_managed_subprocess(render_3000_cmd, cancel_ctx=cancel_ctx, env=sub_env)
                _require_live_boot_ownership(active_job_id, "train_monster_probe_post_render_3000")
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
            train_publisher = _TrainingProgressPublisher(
                monster_id=monster_id,
                job_id=active_job_id,
                epochs=int(epochs),
                progress_file=progress_file,
                started_at=started_at,
                started_unix=started_unix,
                train_stage_started=train_stage_started,
                work_root=WORK_ROOT,
                drive_root=DRIVE_ROOT,
            )
            train_publisher.start()
            try:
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
            finally:
                train_publisher.stop()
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
                    review_status="pending",
                )
            completed_cleanly = True
            archive_paths = [ckpt_path, exam_report_path]
            return report_str
        except BootOwnershipLostError:
            raise
        except JobCancelledError as exc:
            reason = str(exc) or "执行端已确认取消训练/考试任务"
            if gpu_lock_acquired:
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
                    stage=last_stage if gpu_lock_acquired else "queued",
                    stage_display=last_stage_display if gpu_lock_acquired else "已取消（排队等锁阶段）",
                    detail=f"任务已在执行端确认取消：{reason}",
                    overall_pct=last_pct if gpu_lock_acquired else 0.0,
                    eta_str="已取消",
                    cancel_confirmed=True,
                    cancel_ack="cancelled_confirmed",
                    cancel_phase="execution_confirmed" if gpu_lock_acquired else "queued_revoked",
                    cancel_note=reason,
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
            if gpu_lock_acquired:
                GUARD.busy = False
                GUARD.touch("IDLE")
    finally:
        if gpu_lock_acquired:
            GUARD.lock.release()
        if own_sync_job:
            SCHEDULER.release_sync_gpu_slot(active_job_id)
        # Controlled post-job shutdown ONLY after clean terminal commit (sync mode); async runs in _execute_async_job.
        if own_sync_job and auto_shutdown_after and completed_cleanly:
            _maybe_post_job_safe_shutdown(
                job_type="train_monster_probe",
                monster_id=monster_id,
                job_id=active_job_id,
                archive_paths=archive_paths,
                review_status="pending",
                completed_cleanly=True,
                terminal_persist_ok=terminal_persist_ok,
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

    gpu_lock_acquired = False
    completed_cleanly = False
    terminal_persist_ok = True
    reexam_archive_paths: list[Path] = []
    try:
        try:
            if own_sync_job:
                SCHEDULER.wait_for_sync_gpu_slot(active_job_id, cancel_ctx=cancel_ctx)
            _acquire_gpu_lock_cancellable(cancel_ctx, job_id=active_job_id)
            gpu_lock_acquired = True
            if own_sync_job:
                _mark_sync_job_running(active_job_id, "reexam_only")
            own_state, own_reason = _check_live_boot_ownership_detailed()
            if own_state != "owned":
                _abort_job_on_ownership_lost_local_only(active_job_id, own_reason or f"reexam_only_{own_state}")
                raise BootOwnershipLostError(f"reexam_only 启动前未确认实例独占权 ({own_state}: {own_reason})")
            GUARD.busy = True
            GUARD.touch(f"Stage4_FastReExam:{monster_id}")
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
            own_pre_pipe, own_pre_pipe_reason = _check_live_boot_ownership_detailed()
            if own_pre_pipe != "owned":
                _abort_job_on_ownership_lost_local_only(
                    active_job_id, own_pre_pipe_reason or f"reexam_pre_pipeline_{own_pre_pipe}"
                )
                raise BootOwnershipLostError(f"reexam_only 调用流水线前失权 ({own_pre_pipe}: {own_pre_pipe_reason})")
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
            completed_cleanly = True
            m_drive = DRIVE_ROOT / "monsters" / monster_id
            reexam_archive_paths = [
                m_drive / "exam_report.json",
                m_drive / "stage4_reexam_fixed.glb",
                m_drive / "exam_glb_roundtrip_report.json",
            ]
            return report_str
        except BootOwnershipLostError:
            raise
        except JobCancelledError as exc:
            reason = str(exc) or "执行端已确认取消复考任务"
            if gpu_lock_acquired:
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
                    stage=last_stage if gpu_lock_acquired else "queued",
                    stage_display=last_stage_display if gpu_lock_acquired else "已取消（排队等锁阶段）",
                    detail=f"复考任务已在执行端确认取消：{reason}",
                    overall_pct=last_pct if gpu_lock_acquired else 0.0,
                    eta_str="已取消",
                    cancel_confirmed=True,
                    cancel_ack="cancelled_confirmed",
                    cancel_phase="execution_confirmed" if gpu_lock_acquired else "queued_revoked",
                    cancel_note=reason,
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
            if gpu_lock_acquired:
                GUARD.busy = False
                GUARD.touch("IDLE")
    finally:
        if gpu_lock_acquired:
            GUARD.lock.release()
        if own_sync_job:
            SCHEDULER.release_sync_gpu_slot(active_job_id)
        if own_sync_job and auto_shutdown_after and completed_cleanly:
            _maybe_post_job_safe_shutdown(
                job_type="reexam_only",
                monster_id=monster_id,
                job_id=active_job_id,
                archive_paths=reexam_archive_paths,
                review_status="pending",
                completed_cleanly=True,
                terminal_persist_ok=terminal_persist_ok,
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

    gpu_lock_acquired = False
    completed_cleanly = False
    terminal_persist_ok = True
    anim_archive_paths: list[Path] = []
    batch_action_names: list[str] = []
    archived_by_action: dict[str, Path] = {}
    try:
        try:
            if own_sync_job:
                SCHEDULER.wait_for_sync_gpu_slot(active_job_id, cancel_ctx=cancel_ctx)
            _acquire_gpu_lock_cancellable(cancel_ctx, job_id=active_job_id)
            gpu_lock_acquired = True
            if own_sync_job:
                _mark_sync_job_running(active_job_id, "generate_actions_batch")
            own_state, own_reason = _check_live_boot_ownership_detailed()
            if own_state != "owned":
                _abort_job_on_ownership_lost_local_only(
                    active_job_id, own_reason or f"generate_actions_batch_{own_state}"
                )
                raise BootOwnershipLostError(
                    f"generate_actions_batch 启动前未确认实例独占权 ({own_state}: {own_reason})"
                )
            GUARD.busy = True
            GUARD.touch(f"Stage5_6_AnimateBatch:{monster_id}")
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
            archived_drive_files: list[Path] = []
            archived_by_action = {}
            with zipfile.ZipFile(out_zip, "w", zipfile.ZIP_DEFLATED) as zf:
                if bake_glb_on_cloud:
                    for act_name in batch_action_names:
                        glb_p = m_drive / "animations" / f"{act_name}_animated.glb"
                        if not glb_p.exists():
                            glb_p = m_drive / "animations" / f"{act_name}.glb"
                        if glb_p.exists():
                            zf.write(glb_p, f"animations/{glb_p.name}")
                            summary.append(glb_p.name)
                            archived_drive_files.append(glb_p)
                            archived_by_action[act_name] = glb_p
                actions_dir = m_work / "actions"
                if actions_dir.is_dir():
                    for tj_p in actions_dir.rglob("joints_3d_traj.json"):
                        act_name = tj_p.parent.name
                        if act_name in batch_action_set:
                            zf.write(tj_p, f"trajectories/{act_name}_joints_3d.json")
                            # NEVER treat local WORK trajectories as Drive archive proof (Q3 P0 #5)!
                            drive_tj = m_drive / "actions" / act_name / "joints_3d_traj.json"
                            if not bake_glb_on_cloud and drive_tj.is_file():
                                archived_drive_files.append(drive_tj)
                                archived_by_action[act_name] = drive_tj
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
                    "archived_drive_by_action": {k: str(v) for k, v in archived_by_action.items()},
                    "auto_shutdown_requested": bool(auto_shutdown_after),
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
                fin_res = _finalize_sync_job_record(
                    active_job_id,
                    status="completed",
                    stage="animating_completed",
                    stage_display="动作生成与烘焙完成",
                    detail=f"成功完成当前批次 {len(summary)} 个动作生成与打包。",
                    overall_pct=100.0,
                    eta_str="已完成",
                    result=(res_json, str(out_zip)),
                )
                terminal_persist_ok = bool(fin_res and fin_res.get("ok") and fin_res.get("durability") != "failed")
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
            completed_cleanly = True
            # Q3 P0 #5: ONLY Drive-resident deliverables count as Drive archive proof (NEVER local WORK zip!).
            anim_archive_paths = list(archived_drive_files)
            return res_json, str(out_zip)
        except BootOwnershipLostError:
            raise
        except JobCancelledError as exc:
            reason = str(exc) or "执行端已确认取消动作生成任务"
            if not gpu_lock_acquired:
                if own_sync_job:
                    _finalize_sync_job_record(
                        active_job_id,
                        status="cancelled",
                        stage="queued",
                        stage_display="已取消（排队等锁阶段）",
                        detail=f"动作生成任务在等待 GPU 锁期间已确认取消：{reason}",
                        overall_pct=0.0,
                        eta_str="已取消",
                        cancel_confirmed=True,
                        cancel_ack="cancelled_confirmed",
                        cancel_phase="queued_revoked",
                        cancel_note=reason,
                    )
                raise
            comfy_ok, comfy_msg = _cancel_and_verify_comfy_prompts(active_job_id, work_root=WORK_ROOT)
            if not comfy_ok:
                # P0-2: Atomically publish cancel_unverified_external_service AND hold GPU slot BEFORE any blocking I/O!
                with ASYNC_JOB_LOCK:
                    rec_unv = ASYNC_JOBS.get(active_job_id)
                    if rec_unv is not None:
                        rec_unv["status"] = "cancelling"
                        rec_unv["stage"] = last_stage
                        rec_unv["stage_display"] = last_stage_display
                        rec_unv["detail"] = comfy_msg
                        rec_unv["eta_str"] = "取消未确认"
                        rec_unv["error"] = comfy_msg
                        rec_unv["failure_code"] = "cancel_unverified_external_service"
                        rec_unv["cancel_requested"] = True
                        rec_unv["cancel_confirmed"] = False
                        rec_unv["cancel_ack"] = "cancel_unverified_external_service"
                        rec_unv["cancel_phase"] = "signal_sent"
                        rec_unv["cancel_note"] = comfy_msg
                        _sync_job_indexes_unlocked(active_job_id, rec_unv)
                    ASYNC_CANCEL_CTXS.pop(active_job_id, None)
                    SCHEDULER.hold_gpu_for_unverified_external(active_job_id)
                write_task_progress(
                    monster_id=monster_id,
                    job_id=active_job_id,
                    job_type="generate_actions_batch",
                    stage=last_stage,
                    stage_display=last_stage_display,
                    status="cancelling",
                    detail=comfy_msg,
                    overall_pct=last_pct,
                    eta_str="取消未确认",
                    error=comfy_msg,
                    cancel_requested=True,
                    cancel_confirmed=False,
                    cancel_note=comfy_msg,
                    worker_busy=False,
                    started_at=started_at,
                    started_unix=started_unix,
                    force_drive_sync=True,
                )
                if own_sync_job:
                    _finalize_sync_job_record(
                        active_job_id,
                        status="cancelling",
                        stage=last_stage,
                        stage_display=last_stage_display,
                        detail=comfy_msg,
                        overall_pct=last_pct,
                        eta_str="取消未确认",
                        error=comfy_msg,
                        failure_code="cancel_unverified_external_service",
                        cancel_confirmed=False,
                        cancel_ack="cancel_unverified_external_service",
                        cancel_phase="signal_sent",
                        cancel_note=comfy_msg,
                    )
                raise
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
                    cancel_ack="cancelled_confirmed",
                    cancel_phase="execution_confirmed",
                    cancel_note=reason,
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
            if gpu_lock_acquired:
                GUARD.busy = False
                GUARD.touch("IDLE")
    finally:
        if gpu_lock_acquired:
            GUARD.lock.release()
        if own_sync_job:
            SCHEDULER.release_sync_gpu_slot(active_job_id)
        if own_sync_job and auto_shutdown_after and completed_cleanly:
            _maybe_post_job_safe_shutdown(
                job_type="generate_actions_batch",
                monster_id=monster_id,
                job_id=active_job_id,
                archive_paths=anim_archive_paths,
                review_status="not_required",
                completed_cleanly=True,
                terminal_persist_ok=terminal_persist_ok,
                required_actions=batch_action_names,
                archived_by_action=archived_by_action,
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
    """Endpoint 4: Runs unified server-side safe shutdown verification before requesting unassign (Q3 P0 #5).

    External requests CANNOT override server-internal bypass flags (force / exclude_job_id / check_leases)
    and MUST provide verified SOP stage & archive evidence (direct CLI null/null requests are rejected).
    Accepts BOTH bare SOP release gates (`stage1_candidates_fetched`, `final_batch_approved`) and
    standard prefixed SOP reasons (`sop_safe_shutdown:<gate>[:<monster_id>]`).
    """
    parsed_reason = str(reason or "local_scheduler_explicit_shutdown")
    kwargs: dict[str, Any] = {
        "stage_gate_verified": None,
        "archive_verified": None,
    }
    ignored_overrides: list[str] = []
    if parsed_reason.strip().startswith("{"):
        try:
            obj = json.loads(parsed_reason)
            if isinstance(obj, dict):
                parsed_reason = str(obj.get("reason") or "local_scheduler_explicit_shutdown")
                for key in ("expected_boot_id", "session_id"):
                    if key in obj:
                        kwargs[key] = obj[key]
                # Only accept explicit boolean True evidence alongside one of the two valid SOP release gates!
                is_valid_sop = _extract_sop_release_reason(parsed_reason) is not None
                for ev_key in ("stage_gate_verified", "archive_verified"):
                    if ev_key in obj:
                        if obj[ev_key] is False:
                            kwargs[ev_key] = False
                        elif obj[ev_key] is True and is_valid_sop:
                            kwargs[ev_key] = True
                        else:
                            kwargs[ev_key] = None
                for forbidden in ("force", "exclude_job_id", "check_leases"):
                    if forbidden in obj:
                        ignored_overrides.append(forbidden)
        except Exception:
            pass
    report = GUARD.request_safe_shutdown(
        reason=parsed_reason,
        check_leases=True,
        require_evidence=True,
        force=False,
        exclude_job_id=None,
        **kwargs,
    )
    if ignored_overrides:
        report = dict(report)
        report["ignored_external_overrides"] = ignored_overrides
    return json.dumps(report, ensure_ascii=False, indent=2)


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


_GPU_JOB_TYPES = frozenset({"rig_candidates", "train_monster_probe", "reexam_only", "generate_actions_batch"})
_EXTERNAL_CANCEL_REVERIFY_LOCK = threading.Lock()


def _finalize_unverified_external_cancel_confirmed(job_id: str, comfy_msg: str) -> None:
    """Transitions a previously unverified external-cancel job to cancelled and releases the GPU hold (P0-2)."""
    now = time.time()
    finished_at = now_taipei_iso()
    updated_at = now_taipei_str()
    with ASYNC_JOB_LOCK:
        rec = ASYNC_JOBS.get(job_id)
        if rec is None or rec.get("status") != "cancelling":
            SCHEDULER.release_external_gpu_hold(job_id)
            return
        c_seq = _bump_job_seq(rec)
        rec["status"] = "cancelled"
        rec["cancel_confirmed"] = True
        rec["cancel_ack"] = "cancelled_confirmed"
        rec["cancel_phase"] = "execution_confirmed"
        rec["cancel_note"] = f"外部服务已确认停止：{comfy_msg}"
        rec["error"] = None
        rec["eta_str"] = "已取消"
        rec["detail"] = "任务及独立外部服务均已确认取消。"
        rec["finished_at"] = finished_at
        rec["finished_unix"] = now
        rec["updated_at"] = updated_at
        rec["updated_unix"] = now
        rec.pop("queue_position", None)
        _sync_job_indexes_unlocked(job_id, rec)
        snap_copy = dict(rec)
    persist_res = _persist_job_record(snap_copy)
    write_task_progress(
        monster_id=snap_copy.get("monster_id"),
        job_id=job_id,
        job_type=snap_copy.get("job_type"),
        stage=str(snap_copy.get("stage") or snap_copy.get("job_type") or "idle"),
        stage_display=str(snap_copy.get("stage_display") or "已取消"),
        status="cancelled",
        detail="任务及独立外部服务均已确认取消。",
        overall_pct=_safe_float(snap_copy.get("overall_pct"), 0.0),
        eta_str="已取消",
        cancel_requested=True,
        cancel_confirmed=True,
        cancel_note=snap_copy.get("cancel_note"),
        worker_busy=False,
        finished_at=finished_at,
        finished_unix=now,
        seq=c_seq,
        attempt=max(1, _safe_int(snap_copy.get("attempt"), 1)),
        force_drive_sync=True,
    )
    with ASYNC_JOB_LOCK:
        if job_id in ASYNC_JOBS:
            ASYNC_JOBS[job_id]["persistence"] = persist_res
    SCHEDULER.release_external_gpu_hold(job_id)


def _reverify_unverified_external_cancel_passive(job_id: str) -> None:
    """Passive GET /queue re-check used by the scheduler hold loop (0 POST /interrupt) (P0-2)."""
    with _EXTERNAL_CANCEL_REVERIFY_LOCK:
        with ASYNC_JOB_LOCK:
            rec = ASYNC_JOBS.get(job_id)
            if rec is None:
                SCHEDULER.release_external_gpu_hold(job_id)
                return
            if rec.get("status") in TERMINAL_STATUSES:
                SCHEDULER.release_external_gpu_hold(job_id)
                return
            if rec.get("status") != "cancelling" or rec.get("cancel_ack") != "cancel_unverified_external_service":
                return
            if job_id in ASYNC_CANCEL_CTXS:
                return
        comfy_ok, comfy_msg = _check_comfy_prompts_stopped_readonly(job_id, work_root=WORK_ROOT)
        if comfy_ok:
            _finalize_unverified_external_cancel_confirmed(job_id, comfy_msg)


def _reverify_unverified_external_cancel(job_id: str) -> None:
    """Re-checks independent ComfyUI prompts when runner already exited with cancel_unverified_external_service."""
    with _EXTERNAL_CANCEL_REVERIFY_LOCK:
        with ASYNC_JOB_LOCK:
            rec = ASYNC_JOBS.get(job_id)
            if rec is None:
                SCHEDULER.release_external_gpu_hold(job_id)
                return
            if rec.get("status") in TERMINAL_STATUSES:
                SCHEDULER.release_external_gpu_hold(job_id)
                return
            if rec.get("status") != "cancelling" or rec.get("cancel_ack") != "cancel_unverified_external_service":
                return
            if job_id in ASYNC_CANCEL_CTXS:
                return
        comfy_ok, comfy_msg = _cancel_and_verify_comfy_prompts(job_id, work_root=WORK_ROOT)
        if not comfy_ok:
            return
        _finalize_unverified_external_cancel_confirmed(job_id, comfy_msg)


def _execute_async_job(job_id: str, *, from_scheduler: bool = False) -> None:
    with ASYNC_JOB_LOCK:
        rec = ASYNC_JOBS.get(job_id)
        if not rec or rec.get("status") != "queued":
            return
        job_type = str(rec["job_type"])
        monster_id = str(rec["monster_id"])
        payload = dict(rec.get("payload") or {})
        cancel_ctx = ASYNC_CANCEL_CTXS.get(job_id)
        if cancel_ctx is None:
            cancel_ctx = JobCancelContext(job_id)
            ASYNC_CANCEL_CTXS[job_id] = cancel_ctx

    # P0-1: Check live boot ownership BEFORE waiting for GPU lock or starting execution!
    own_pre, own_pre_reason = _check_live_boot_ownership_detailed()
    if own_pre == "fenced":
        _abort_job_on_ownership_lost_local_only(job_id, own_pre_reason or "async_pre_lock_fenced")
        return

    # Q4 P0 #8 & A5: Keep queued GPU jobs in status="queued" while waiting for GUARD.lock so cancel_job
    # can revoke them immediately without blocking on the active GPU job or clobbering global progress!
    gpu_lock_held = False
    if job_type in _GPU_JOB_TYPES:
        try:
            _acquire_gpu_lock_cancellable(cancel_ctx, job_id=job_id)
            gpu_lock_held = True
        except JobCancelledError:
            snap_cancelled: dict[str, Any] | None = None
            with ASYNC_JOB_LOCK:
                rec = ASYNC_JOBS.get(job_id)
                ASYNC_CANCEL_CTXS.pop(job_id, None)
                if rec is not None and rec.get("status") not in TERMINAL_STATUSES:
                    now = time.time()
                    _bump_job_seq(rec)
                    rec["status"] = "cancelled"
                    rec["cancel_requested"] = True
                    rec["cancel_confirmed"] = True
                    rec["cancel_ack"] = "cancelled_before_start"
                    rec["cancel_phase"] = "queued_revoked"
                    rec["cancel_note"] = "任务在等待 GPU 锁期间已确认取消。"
                    rec["eta_str"] = "已取消"
                    rec["detail"] = "任务在排队等待 GPU 期间已确认取消。"
                    rec.pop("queue_position", None)
                    rec["finished_at"] = now_taipei_iso()
                    rec["finished_unix"] = now
                    rec["updated_at"] = now_taipei_str()
                    rec["updated_unix"] = now
                    _sync_job_indexes_unlocked(job_id, rec)
                    snap_cancelled = dict(rec)
            if snap_cancelled is not None:
                persist_res = _persist_job_record(snap_cancelled)
                with ASYNC_JOB_LOCK:
                    if job_id in ASYNC_JOBS:
                        ASYNC_JOBS[job_id]["persistence"] = persist_res
            return

    post_shutdown_ctx: dict[str, Any] | None = None
    try:
        # P0-1: Re-verify live boot ownership right after acquiring GPU lock and BEFORE entering running!
        own_post, own_post_reason = _check_live_boot_ownership_detailed()
        if own_post != "owned":
            _abort_job_on_ownership_lost_local_only(job_id, own_post_reason or f"async_post_lock_{own_post}")
            return

        with ASYNC_JOB_LOCK:
            rec = ASYNC_JOBS.get(job_id)
            if not rec or rec.get("status") != "queued":
                ASYNC_CANCEL_CTXS.pop(job_id, None)
                return
            if not GUARD.exclusive_boot or rec.get("failure_code") == "boot_ownership_lost":
                ASYNC_CANCEL_CTXS.pop(job_id, None)
                return
            if rec.get("cancel_requested") or cancel_ctx.is_cancelled():
                now = time.time()
                _bump_job_seq(rec)
                rec["status"] = "cancelled"
                rec["cancel_requested"] = True
                rec["cancel_confirmed"] = True
                rec["cancel_ack"] = "cancelled_before_start"
                rec["cancel_phase"] = "queued_revoked"
                rec["cancel_note"] = "任务在开始执行前已确认取消。"
                rec.pop("queue_position", None)
                rec["finished_at"] = now_taipei_iso()
                rec["finished_unix"] = now
                rec["updated_at"] = now_taipei_str()
                rec["updated_unix"] = now
                _sync_job_indexes_unlocked(job_id, rec)
                snap_copy = dict(rec)
            else:
                now = time.time()
                _bump_job_seq(rec)
                rec["status"] = "running"
                rec["queue_position"] = 0
                rec["started_at"] = now_taipei_iso()
                rec["started_unix"] = now
                rec["updated_at"] = now_taipei_str()
                rec["updated_unix"] = now
                ASYNC_CANCEL_CTXS[job_id] = cancel_ctx
                _sync_job_indexes_unlocked(job_id, rec)
                snap_copy = dict(rec)

        if snap_copy["status"] == "cancelled":
            persist_res = _persist_job_record(snap_copy)
            with ASYNC_JOB_LOCK:
                ASYNC_CANCEL_CTXS.pop(job_id, None)
                if job_id in ASYNC_JOBS:
                    ASYNC_JOBS[job_id]["persistence"] = persist_res
            return

        start_persist = _persist_job_record(snap_copy)
        with ASYNC_JOB_LOCK:
            if job_id in ASYNC_JOBS:
                ASYNC_JOBS[job_id]["persistence"] = start_persist

        # P0-1: If start persistence detected drive_fenced (ownership taken over mid-persist), ABORT with 0 pipeline calls!
        if start_persist.get("drive_fenced") or not GUARD.exclusive_boot:
            _abort_job_on_ownership_lost_local_only(job_id, "async_start_persist_drive_fenced")
            return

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
                final_attempt = max(1, _safe_int(snap_copy.get("attempt"), 1))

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
                    attempt=final_attempt,
                    force_drive_sync=True,
                )

            with ASYNC_JOB_LOCK:
                if job_id in ASYNC_JOBS:
                    rec = ASYNC_JOBS[job_id]
                    rec.update(snap_copy)
                    rec.pop("queue_position", None)
                    rec["persistence"] = persist_res
                    if not persist_res["ok"]:
                        warns = list(rec.get("warnings") or [])
                        warns.append(
                            "警告：终态持久化在本地 WORK 与 Drive 均失败，结果与幂等键仅保留在内存中；"
                            "存在重启丢失风险，请立即核实产物并切勿盲目重训。"
                        )
                        rec["warnings"] = warns
                    _sync_job_indexes_unlocked(job_id, rec)

            # Prepare controlled post-job shutdown check (runs AFTER GPU lock is released and terminal state committed).
            if bool(payload.get("auto_shutdown_after", False)) and not reexam_incomplete:
                m_drive = DRIVE_ROOT / "monsters" / monster_id
                arch: list[Path] = []
                req_actions_for_shutdown: list[str] | None = None
                archived_by_action_for_shutdown: dict[str, Path] | None = None
                rev_st = str(snap_copy.get("review_status") or "not_required")
                if job_type == "generate_actions_batch":
                    rev_st = "not_required"
                    req_actions_for_shutdown = []
                    archived_by_action_for_shutdown = {}
                    if isinstance(res, tuple) and len(res) >= 2:
                        try:
                            meta_obj = json.loads(res[0]) if isinstance(res[0], str) else {}
                        except Exception:
                            meta_obj = {}
                        req_actions_for_shutdown = [
                            str(a).strip() for a in (meta_obj.get("batch_actions") or []) if str(a).strip()
                        ]
                        if not req_actions_for_shutdown:
                            raw_specs = [
                                s.strip()
                                for s in str(payload.get("actions_csv", "")).replace(",", " ").split()
                                if s.strip()
                            ]
                            req_actions_for_shutdown = [
                                s.split(":")[0].strip() for s in raw_specs if s.split(":")[0].strip()
                            ]
                        raw_arch_map = meta_obj.get("archived_drive_by_action")
                        if isinstance(raw_arch_map, dict):
                            for act_k, p_str in raw_arch_map.items():
                                p_cand = Path(str(p_str))
                                archived_by_action_for_shutdown[str(act_k)] = p_cand
                                arch.append(p_cand)
                        else:
                            for fn in meta_obj.get("completed_actions") or []:
                                p_cand = m_drive / "animations" / str(fn)
                                if p_cand.is_file():
                                    arch.append(p_cand)
                elif job_type in ("train_monster_probe", "reexam_only"):
                    rev_st = "pending"
                    arch = [m_drive / "exam_report.json"]
                post_shutdown_ctx = {
                    "job_type": job_type,
                    "monster_id": monster_id,
                    "job_id": job_id,
                    "archive_paths": arch,
                    "review_status": rev_st,
                    "completed_cleanly": True,
                    "terminal_persist_ok": bool(persist_res.get("ok") and persist_res.get("durability") != "failed"),
                    "required_actions": req_actions_for_shutdown,
                    "archived_by_action": archived_by_action_for_shutdown,
                }
        except BootOwnershipLostError as exc:
            _abort_job_on_ownership_lost_local_only(job_id, str(exc))
        except JobCancelledError as exc:
            reason = str(exc) or "执行端已确认取消任务"
            comfy_ok, comfy_msg = _cancel_and_verify_comfy_prompts(job_id, work_root=WORK_ROOT)
            now = time.time()
            finished_at = now_taipei_iso()
            updated_at = now_taipei_str()
            with ASYNC_JOB_LOCK:
                rec = ASYNC_JOBS[job_id]
                cancel_seq = _bump_job_seq(rec)
                snap_copy = dict(rec)
                if not comfy_ok:
                    snap_copy["status"] = "cancelling"
                    snap_copy["cancel_requested"] = True
                    snap_copy["cancel_confirmed"] = False
                    snap_copy["cancel_ack"] = "cancel_unverified_external_service"
                    snap_copy["cancel_phase"] = "signal_sent"
                    snap_copy["cancel_note"] = comfy_msg
                    snap_copy["error"] = comfy_msg
                    snap_copy["failure_code"] = "cancel_unverified_external_service"
                    snap_copy["eta_str"] = "取消未确认"
                    snap_copy["detail"] = comfy_msg
                else:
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
                if not comfy_ok:
                    # P0-2: Atomically publish cancel_unverified_external_service, pop exited subprocess ctx,
                    # and hold GPU slot BEFORE disk persist!
                    rec.update(snap_copy)
                    _sync_job_indexes_unlocked(job_id, rec)
                    ASYNC_CANCEL_CTXS.pop(job_id, None)
                    SCHEDULER.hold_gpu_for_unverified_external(job_id)
                cancel_stage = str(snap_copy.get("stage") or job_type)
                cancel_stage_display = str(snap_copy.get("stage_display") or stage_display_for(cancel_stage))
                cancel_pct = _safe_float(snap_copy.get("overall_pct"), 0.0)
                cancel_started_at = snap_copy.get("started_at")
                cancel_started_unix = snap_copy.get("started_unix")
                cancel_attempt = max(1, _safe_int(snap_copy.get("attempt"), 1))

            if not comfy_ok:
                with _EXTERNAL_CANCEL_REVERIFY_LOCK:
                    persist_res = _persist_job_record(snap_copy)
                    write_task_progress(
                        monster_id=monster_id,
                        job_id=job_id,
                        job_type=job_type,
                        stage=cancel_stage,
                        stage_display=cancel_stage_display,
                        status=snap_copy["status"],
                        detail=snap_copy["detail"],
                        overall_pct=cancel_pct,
                        eta_str=snap_copy["eta_str"],
                        error=snap_copy.get("error"),
                        cancel_requested=True,
                        cancel_confirmed=bool(snap_copy["cancel_confirmed"]),
                        cancel_note=snap_copy["cancel_note"],
                        worker_busy=False,
                        started_at=cancel_started_at,
                        started_unix=cancel_started_unix,
                        finished_at=None,
                        finished_unix=None,
                        seq=cancel_seq,
                        attempt=cancel_attempt,
                        force_drive_sync=True,
                    )
            else:
                persist_res = _persist_job_record(snap_copy)
                write_task_progress(
                    monster_id=monster_id,
                    job_id=job_id,
                    job_type=job_type,
                    stage=cancel_stage,
                    stage_display=cancel_stage_display,
                    status=snap_copy["status"],
                    detail=snap_copy["detail"],
                    overall_pct=cancel_pct,
                    eta_str=snap_copy["eta_str"],
                    error=snap_copy.get("error"),
                    cancel_requested=True,
                    cancel_confirmed=bool(snap_copy["cancel_confirmed"]),
                    cancel_note=snap_copy["cancel_note"],
                    worker_busy=False,
                    started_at=cancel_started_at,
                    started_unix=cancel_started_unix,
                    finished_at=finished_at,
                    finished_unix=now,
                    seq=cancel_seq,
                    attempt=cancel_attempt,
                    force_drive_sync=True,
                )
            with ASYNC_JOB_LOCK:
                if job_id in ASYNC_JOBS:
                    rec = ASYNC_JOBS[job_id]
                    if comfy_ok or rec.get("status") not in TERMINAL_STATUSES:
                        rec.update(snap_copy)
                        if snap_copy["status"] in TERMINAL_STATUSES:
                            rec.pop("queue_position", None)
                        rec["persistence"] = persist_res
                        if not persist_res["ok"]:
                            warns = list(rec.get("warnings") or [])
                            warns.append("警告：取消终态持久化双端失败，已保留内存状态与幂等键。")
                            rec["warnings"] = warns
                        _sync_job_indexes_unlocked(job_id, rec)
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
                fail_attempt = max(1, _safe_int(snap_copy.get("attempt"), 1))

            persist_res = _persist_job_record(snap_copy)
            if job_type not in _GPU_JOB_TYPES:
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
                    attempt=fail_attempt,
                    force_drive_sync=True,
                )
            with ASYNC_JOB_LOCK:
                if job_id in ASYNC_JOBS:
                    rec = ASYNC_JOBS[job_id]
                    rec.update(snap_copy)
                    rec.pop("queue_position", None)
                    rec["persistence"] = persist_res
                    if not persist_res["ok"]:
                        warns = list(rec.get("warnings") or [])
                        warns.append("警告：失败终态持久化双端失败，错误信息与幂等键保留在内存中。")
                        rec["warnings"] = warns
                    _sync_job_indexes_unlocked(job_id, rec)
        finally:
            with ASYNC_JOB_LOCK:
                ASYNC_CANCEL_CTXS.pop(job_id, None)
    finally:
        if gpu_lock_held:
            GUARD.lock.release()

    if post_shutdown_ctx is not None:
        _maybe_post_job_safe_shutdown(**post_shutdown_ctx)


def api_submit_job(job_type: str, monster_id: str, payload_json: str = "{}") -> str:
    """Endpoint 5a: Submit a non-blocking persistent background job through single-scheduler bounded admission (Q2/Q3/Q4/A5)."""
    try:
        payload = json.loads(payload_json) if payload_json and payload_json.strip() else {}
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid payload_json: {exc}") from exc
    if not isinstance(payload, dict):
        raise ValueError("payload_json must decode to a JSON object")

    norm_type = str(job_type).strip()
    norm_mid = str(monster_id).strip()
    idem_key = str(payload.get("idempotency_key") or payload.get("request_id") or "").strip() or None

    outcome, info, _ = _admit_job_record(
        norm_type,
        norm_mid,
        payload=payload,
        sync_mode=False,
        idempotency_key=idem_key,
    )
    if isinstance(info, dict) and "queue_state" not in info:
        info = {**info, "queue_state": SCHEDULER.queue_state()}
    return json.dumps(info, ensure_ascii=False, indent=2)


def _read_job_readonly_no_side_effects(job_id: str) -> dict[str, Any] | None:
    """Pure side-effect-free authoritative job lookup (ZERO ComfyUI /interrupt, ZERO disk writes) (P0-2/P1-5)."""
    norm_id = str(job_id).strip()
    if not norm_id:
        return None
    candidates: list[dict[str, Any]] = []
    with ASYNC_JOB_LOCK:
        mem_rec = ASYNC_JOBS.get(norm_id)
        if mem_rec is not None and not mem_rec.get("_admitting"):
            candidates.append(_snapshot_async_job(mem_rec))
    det = _read_job_copies_detailed(norm_id)
    if det["local"] is not None:
        candidates.append(det["local"])
    if det["drive"] is not None:
        candidates.append(det["drive"])
    if not candidates:
        return None
    sel = select_authoritative_job_record(candidates, job_id=norm_id)
    rec = sel["record"]
    if rec is None:
        return None
    snap = _snapshot_async_job(rec)
    if det["any_unreadable"]:
        snap["read_unverified"] = True
    snap["queue_state"] = SCHEDULER.queue_state()
    snap["read_only_query"] = True
    return snap


def api_poll_job(job_id: str) -> str:
    """Endpoint 5b: Poll status, timestamps, and result/error of a persisted job.

    Supports both plain job_id strings (retaining Stage 1 re-verification) and side-effect-free
    structured JSON read-only queries (`readonly_poll` / `readonly_lookup_idempotency`) (P0-2/P1-5).
    """
    raw_arg = str(job_id).strip()
    if raw_arg.startswith("{"):
        try:
            q_obj = json.loads(raw_arg)
        except Exception:
            q_obj = None
        if isinstance(q_obj, dict) and q_obj.get("mode") in ("readonly_poll", "readonly_lookup_idempotency"):
            mode = str(q_obj["mode"])
            if mode == "readonly_poll":
                target_jid = str(q_obj.get("job_id") or "").strip()
                snap_ro = _read_job_readonly_no_side_effects(target_jid)
                if snap_ro is None:
                    return json.dumps(
                        {
                            "error": "job_not_found",
                            "job_id": target_jid,
                            "read_only_query": True,
                            "queue_state": SCHEDULER.queue_state(),
                        },
                        ensure_ascii=False,
                        indent=2,
                    )
                return json.dumps(snap_ro, ensure_ascii=False, indent=2)
            # mode == "readonly_lookup_idempotency": O(1) composite-key lookup without recent-window truncation!
            q_type = str(q_obj.get("job_type") or "").strip()
            q_mid = str(q_obj.get("monster_id") or "").strip()
            q_idem = str(q_obj.get("idempotency_key") or "").strip()
            comp = _idempotency_composite_key(q_type, q_mid, q_idem) if (q_type and q_idem) else ""
            matched_jid: str | None = None
            if comp:
                with ASYNC_JOB_LOCK:
                    matched_jid = _MEM_IDEMPOTENCY_INDEX.get(comp)
                if not matched_jid:
                    matched_jid = _INDEX_STORE.lookup_idempotency(comp)
            if matched_jid:
                snap_ro = _read_job_readonly_no_side_effects(matched_jid)
                if snap_ro is not None:
                    return json.dumps(snap_ro, ensure_ascii=False, indent=2)
            return json.dumps(
                {
                    "error": "job_not_found",
                    "job_type": q_type,
                    "monster_id": q_mid,
                    "idempotency_key": q_idem,
                    "read_only_query": True,
                    "queue_state": SCHEDULER.queue_state(),
                },
                ensure_ascii=False,
                indent=2,
            )

    norm_id = raw_arg
    with ASYNC_JOB_LOCK:
        rec = ASYNC_JOBS.get(norm_id)
        if rec is not None and rec.get("_admitting"):
            rec = None
        needs_recheck = rec is not None and (
            bool(rec.get("read_unverified"))
            or (rec.get("status") in ACTIVE_STATUSES and rec.get("worker_boot_id") != WORKER_BOOT_ID)
        )
    if rec is None or needs_recheck:
        loaded = _load_persisted_job(norm_id, reconcile_stale=bool(GUARD.exclusive_boot))
        if loaded is not None:
            with ASYNC_JOB_LOCK:
                if rec is None:
                    rec = ASYNC_JOBS.setdefault(norm_id, loaded)
                else:
                    # Merge authoritative disk copy (e.g. old live boot completed or transient EIO recovered)
                    sel = select_authoritative_job_record([rec, loaded], job_id=norm_id)
                    if sel["record"] is not None:
                        rec.clear()
                        rec.update(sel["record"])
                        if loaded.get("read_unverified"):
                            rec["read_unverified"] = True
                        else:
                            rec.pop("read_unverified", None)
                        if loaded.get("warnings"):
                            rec["warnings"] = list(loaded["warnings"])
                        _sync_job_indexes_unlocked(norm_id, rec)
    if rec is None:
        return json.dumps(
            {"error": "job_not_found", "job_id": str(job_id), "queue_state": SCHEDULER.queue_state()},
            ensure_ascii=False,
            indent=2,
        )
    _reverify_unverified_external_cancel(norm_id)
    with ASYNC_JOB_LOCK:
        out_snap = _snapshot_async_job(ASYNC_JOBS[norm_id])
    out_snap["queue_state"] = SCHEDULER.queue_state()
    return json.dumps(out_snap, ensure_ascii=False, indent=2)


def api_cancel_job(job_id: str) -> str:
    """Endpoint 5c: Fast-path cancellation: short lock -> immediate signal wakeup -> single ordered writer (Q4)."""
    t0 = time.monotonic()
    norm_id = str(job_id).strip()
    cancel_ctx: JobCancelContext | None = None
    queued_cancel_ctx: JobCancelContext | None = None
    queued_cancelled_copy: dict[str, Any] | None = None
    cancelling_copy: dict[str, Any] | None = None
    cancelling_seq: int = 0
    cancelling_attempt: int = 1
    snap: dict[str, Any] | None = None

    with ASYNC_JOB_LOCK:
        rec = ASYNC_JOBS.get(norm_id)
        needs_mirror_recheck = (
            rec is None
            or bool(rec.get("read_unverified"))
            or rec.get("worker_boot_id") != WORKER_BOOT_ID
            or (rec.get("status") == "queued" and norm_id not in ASYNC_CANCEL_CTXS)
        )
    if needs_mirror_recheck:
        det = _read_job_copies_detailed(norm_id)
        if det["any_unreadable"]:
            base_rec = rec or select_authoritative_job_record([det["local"], det["drive"]], job_id=norm_id)["record"]
            if base_rec is None:
                return json.dumps(
                    {
                        "error": "read_unverified",
                        "job_id": norm_id,
                        "cancel_confirmed": False,
                        "cancel_ack": "unverified_read_error",
                        "read_unverified": True,
                        "diagnostics": det["diagnostics"],
                    },
                    ensure_ascii=False,
                    indent=2,
                )
            snap_err = _snapshot_async_job(base_rec)
            snap_err["read_unverified"] = True
            snap_err["cancellable"] = False
            snap_err["cancel_confirmed"] = False
            snap_err["cancel_ack"] = "unverified_read_error"
            snap_err["cancel_note"] = "读取作业双副本时存在暂时不可读故障，拒绝在证据不全时覆写取消状态。"
            return json.dumps(snap_err, ensure_ascii=False, indent=2)

        sel_disk = select_authoritative_job_record([det["local"], det["drive"], rec], job_id=norm_id)
        if sel_disk["conflict"] and sel_disk["record"] is not None:
            snap_conf = _snapshot_async_job(sel_disk["record"])
            snap_conf["cancellable"] = False
            snap_conf["cancel_confirmed"] = False
            snap_conf["cancel_ack"] = "conflict_quarantined"
            snap_conf["cancel_note"] = "作业双副本存在终态冲突已隔离，禁止取消写回。"
            return json.dumps(snap_conf, ensure_ascii=False, indent=2)
        if sel_disk["record"] is not None:
            with ASYNC_JOB_LOCK:
                if norm_id not in ASYNC_JOBS:
                    ASYNC_JOBS[norm_id] = dict(sel_disk["record"])
                else:
                    ASYNC_JOBS[norm_id].clear()
                    ASYNC_JOBS[norm_id].update(sel_disk["record"])
                    ASYNC_JOBS[norm_id].pop("read_unverified", None)

    # If already waiting on external ComfyUI verification after runner exit, re-check now.
    _reverify_unverified_external_cancel(norm_id)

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

        if (
            rec["status"] == "cancelling"
            and rec.get("cancel_ack") == "cancel_unverified_external_service"
            and norm_id not in ASYNC_CANCEL_CTXS
        ):
            snap = _snapshot_async_job(rec)
            snap["cancel_confirmed"] = False
            return json.dumps(snap, ensure_ascii=False, indent=2)

        now = time.time()
        if rec["status"] == "queued":
            # P0 #2: ONLY current boot with local queue ownership & exclusive lease may revoke a queued job directly!
            queued_cancel_ctx = ASYNC_CANCEL_CTXS.get(norm_id)
            if (
                rec.get("worker_boot_id") != WORKER_BOOT_ID
                or queued_cancel_ctx is None
                or bool(rec.get("read_unverified"))
                or not GUARD.exclusive_boot
            ):
                snap = _snapshot_async_job(rec)
                snap["cancellable"] = False
                snap["cancel_confirmed"] = False
                snap["cancel_ack"] = "not_cancellable_no_local_ownership"
                snap["cancel_note"] = "该排队任务不属于当前实例本地队列（或未获独占权），拒绝盲目改写取消状态。"
                return json.dumps(snap, ensure_ascii=False, indent=2)
            _bump_job_seq(rec)
            rec["cancel_requested"] = True
            rec["status"] = "cancelled"
            rec["cancel_confirmed"] = True
            rec["cancel_ack"] = "cancelled_before_start"
            rec["cancel_phase"] = "queued_revoked"
            rec["cancel_note"] = "任务在排队开始前已确认取消。"
            rec["eta_str"] = "已取消"
            rec["detail"] = "任务在排队阶段已确认取消。"
            rec.pop("queue_position", None)
            rec["finished_at"] = now_taipei_iso()
            rec["finished_unix"] = now
            rec["updated_at"] = now_taipei_str()
            rec["updated_unix"] = now
            _sync_job_indexes_unlocked(norm_id, rec)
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
            cancelling_attempt = max(1, _safe_int(rec.get("attempt"), 1))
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
        SCHEDULER.revoke_queued(norm_id)
        if queued_cancel_ctx is not None:
            queued_cancel_ctx.request_cancel("任务在排队开始前已确认取消")
        persist_res = _persist_job_record(queued_cancelled_copy)
        with ASYNC_JOB_LOCK:
            ASYNC_CANCEL_CTXS.pop(norm_id, None)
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

    # Capture current roots/hooks for the single ordered writer so slow Drive I/O never stalls cancel signal
    # and async background persistence NEVER escapes into unpatched global WORK_ROOT/DRIVE_ROOT (Q4 P0 #12).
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
                if (
                    live is not None
                    and live.get("status") not in TERMINAL_STATUSES
                    and int(live.get("seq") or 0) <= cancelling_seq
                ):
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
                overall_pct=_safe_float(snap.get("overall_pct"), 0.0),
                eta_str="取消中",
                cancel_requested=True,
                cancel_confirmed=False,
                cancel_note=snap.get("cancel_note"),
                worker_busy=cap_busy,
                seq=cancelling_seq,
                attempt=cancelling_attempt,
                force_drive_sync=True,
                work_root=cap_work_root,
                drive_root=cap_drive_root,
                writer_fn=cap_writer_fn,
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

    reconcile_res = reconcile_persisted_state_on_startup()
    if not reconcile_res.get("exclusive_boot", False):
        with GUARD._state_lock:
            GUARD.accepting_jobs = False
            GUARD.exclusive_boot = False
        raise RuntimeError(
            "Refusing to start/overwrite endpoint_registry.json without exclusive boot lease: "
            + "; ".join(reconcile_res.get("warnings") or ["non_exclusive_boot"])
        )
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
            aj_submit_btn.click(
                api_submit_job, inputs=[aj_type, aj_mid, aj_payload], outputs=[aj_out], api_name="submit_job"
            )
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
    reg_path = _get_registry_path()
    _, _, comp_w, comp_h = studio_resolution()
    now_boot = time.time()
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
        "started_at": now_boot,
        "telemetry": query_gpu_telemetry(),
    }
    register_boot_lease(reg_info, registry_path=reg_path, start_renewer=True)
    print(f"[Worker Online] Public API URL: {share_url} | Registry saved to {reg_path}", flush=True)


if __name__ == "__main__":
    launch_headless_worker()
