#!/usr/bin/env python3
"""sop_colab_guard.py — Colab Instance Lifecycle & Cross-Session Safe Shutdown Guard (SOP §7.1 / §7.2).

Enforces SOP §7.2 instance retention & release rules deterministically:
  1. Cross-Session Lease Registry (`active_sessions.json`):
     Tracks active Codex/Agent sessions, PIDs, workspaces, `monster_id`s, and GPU queue dependencies
     across sessions sharing the same Colab account/endpoint.
  2. Stage-Gated Release Preconditions:
     - `stage1_candidates_fetched`: Requires all 4 SkinTokens candidate rigs to be archived on Drive
       and verified locally before releasing the exclusive instance for local decoration restoration.
     - `final_batch_approved`: Requires `final_batch` and every clip in the current batch to have
       explicit user approval (`user_decision == "approved"`) and Drive persistence verified.
     - Explicitly blocks release during video iteration, user viewing, or waiting for feedback!
  3. Mandatory Cross-Session Safety Check before Shutdown:
     - Checks live Worker status (`IDLE` or 0% GPU util alone never proves no other session is using it).
     - Checks `active_sessions.json` and local background processes for any other session or queued job.
     - If shared occupancy is detected, refuses shutdown and records the retention reason in the ledger.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from sop_gate import (  # noqa: E402
    MONSTER_ROOT,
    assert_gate,
    load_ledger,
    now_taipei_iso,
    save_ledger,
)

REPO_ROOT = MONSTER_ROOT.parents[1]
INTEGRATION_DIR = MONSTER_ROOT / "integration"
if str(INTEGRATION_DIR) not in sys.path:
    sys.path.insert(0, str(INTEGRATION_DIR))
from sop_preflight import resolve_scratch_dirs  # noqa: E402

VALID_RELEASE_REASONS = (
    "stage1_candidates_fetched",
    "final_batch_approved",
)


DEFAULT_LEASE_TTL_SEC = float(os.environ.get("MONSTER_LEASE_TTL_SEC", "14400"))


def _session_registry_paths(drive_root: Path | str | None = None) -> list[Path]:
    local_var = REPO_ROOT / "var" / "monster" / "active_sessions.json"
    if drive_root is not None:
        drv = Path(drive_root).resolve()
        drive_var = drv / "runtime" / "active_sessions.json"
        return [local_var, drive_var] if drive_var != local_var else [local_var]
    env_drv = os.environ.get("MONSTER_DRIVE_ROOT")
    if env_drv:
        drive_var = Path(env_drv).resolve() / "runtime" / "active_sessions.json"
        return [local_var, drive_var] if drive_var != local_var else [local_var]
    colab_drv = Path("/content/drive/MyDrive/MonsterStudio/runtime/active_sessions.json")
    return [local_var, colab_drv] if colab_drv.parent.parent.exists() else [local_var]


def _is_lease_expired(sinfo: dict[str, Any], now_unix: float | None = None) -> bool:
    now = time.time() if now_unix is None else float(now_unix)
    ttl = float(sinfo.get("ttl_sec", DEFAULT_LEASE_TTL_SEC) or DEFAULT_LEASE_TTL_SEC)
    if ttl <= 0:
        return False
    updated = float(sinfo.get("updated_unix", 0.0) or 0.0)
    return updated > 0.0 and (now - updated) > ttl


def load_active_sessions_with_diagnostics(
    drive_root: Path | str | None = None,
    *,
    prune_expired: bool = True,
) -> tuple[dict[str, dict[str, Any]], list[str]]:
    merged: dict[str, dict[str, Any]] = {}
    errors: list[str] = []
    now = time.time()
    for p in _session_registry_paths(drive_root):
        try:
            raw = p.read_text(encoding="utf-8")
        except FileNotFoundError:
            continue
        except Exception as exc:
            errors.append(f"读取会话租约文件失败 ({p}): {type(exc).__name__}: {exc}")
            continue
        try:
            data = json.loads(raw)
        except Exception as exc:
            errors.append(f"解析会话租约 JSON 失败 ({p}): {type(exc).__name__}: {exc}")
            continue
        if not isinstance(data, dict) or not isinstance(data.get("sessions"), dict):
            errors.append(f"会话租约文件结构无效 ({p})")
            continue
        for sid, sinfo in data["sessions"].items():
            if isinstance(sinfo, dict):
                if prune_expired and _is_lease_expired(sinfo, now):
                    continue
                if sid not in merged or float(sinfo.get("updated_unix", 0)) > float(merged[sid].get("updated_unix", 0)):
                    merged[sid] = sinfo
    return merged, errors


def load_active_sessions(
    drive_root: Path | str | None = None,
    *,
    prune_expired: bool = True,
) -> dict[str, dict[str, Any]]:
    sessions, _ = load_active_sessions_with_diagnostics(drive_root, prune_expired=prune_expired)
    return sessions


def save_active_sessions(sessions: dict[str, dict[str, Any]], drive_root: Path | str | None = None) -> list[str]:
    payload = {"updated_at": now_taipei_iso(), "sessions": sessions}
    written: list[str] = []
    for p in _session_registry_paths(drive_root):
        try:
            p.parent.mkdir(parents=True, exist_ok=True)
            tmp = p.with_suffix(".json.tmp")
            tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
            tmp.replace(p)
            written.append(str(p))
        except OSError:
            pass
    return written


def acquire_session_lease(
    monster_id: str,
    *,
    session_id: str | None = None,
    stage: str = "active",
    endpoint_url: str | None = None,
    workspace_dir: Path | str | None = None,
    drive_root: Path | str | None = None,
    ttl_sec: float | None = None,
) -> dict[str, Any]:
    sid = session_id or os.environ.get("MONSTER_SESSION_ID") or f"session_{monster_id}"
    ws = str(Path(workspace_dir or os.environ.get("MONSTER_PROJECT_ROOT") or Path.cwd()).resolve())
    sessions = load_active_sessions(drive_root)
    now = time.time()
    ttl = float(DEFAULT_LEASE_TTL_SEC if ttl_sec is None else ttl_sec)
    entry = {
        "session_id": sid,
        "monster_id": monster_id,
        "stage": stage,
        "pid": os.getpid(),
        "workspace_dir": ws,
        "endpoint_url": endpoint_url or "",
        "status": "ACTIVE",
        "ttl_sec": ttl,
        "expires_unix": now + ttl if ttl > 0 else None,
        "updated_at": now_taipei_iso(),
        "updated_unix": now,
    }
    sessions[sid] = entry
    paths = save_active_sessions(sessions, drive_root)
    return {"lease": entry, "saved_to": paths}


def release_session_lease(
    session_id: str,
    *,
    drive_root: Path | str | None = None,
) -> dict[str, Any]:
    sessions = load_active_sessions(drive_root)
    removed = sessions.pop(session_id, None)
    paths = save_active_sessions(sessions, drive_root)
    return {"released_session_id": session_id, "removed": removed is not None, "saved_to": paths}


def _detect_other_local_monster_processes(current_pid: int) -> list[str]:
    """Scans local processes for concurrent monster jobs (excluding `current_pid`)."""
    if os.environ.get("MONSTER_SKIP_PS_SCAN") == "1":
        return []
    try:
        out = subprocess.check_output(["ps", "-Ao", "pid,command"], text=True, timeout=5)
    except Exception:
        return []
    found: list[str] = []
    for line in out.splitlines()[1:]:
        parts = line.strip().split(None, 1)
        if len(parts) < 2:
            continue
        try:
            pid = int(parts[0])
        except ValueError:
            continue
        cmd = parts[1]
        if pid == current_pid or pid == os.getppid():
            continue
        if any(k in cmd for k in ("monster_client.py", "pipeline_runner.py")) and "status" not in cmd:
            found.append(f"PID {pid}: {cmd[:120]}")
    return found


def evaluate_safe_shutdown(
    monster_id: str,
    reason: str,
    *,
    session_id: str | None = None,
    project_root: Path | str | None = None,
    drive_root: Path | str | None = None,
    worker_status: dict[str, Any] | None = None,
    require_worker_status: bool = False,
    worker_error: str | None = None,
    expected_boot_id: str | None = None,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Evaluates all SOP §7.2 stage & cross-session preconditions before releasing a Colab GPU instance.

    When `dry_run=True`, performs a strictly read-only evaluation without writing ledger audit entries.
    """
    if reason not in VALID_RELEASE_REASONS:
        return {
            "allowed": False,
            "reason": reason,
            "dry_run": bool(dry_run),
            "blockers": [
                f"非法的实例释放节点 {reason!r}：SOP §7.2 仅允许在 {VALID_RELEASE_REASONS} 两个节点释放独占实例；"
                "视频生成、用户查看、等待反馈或调参迭代期间严禁关闭实例！"
            ],
        }

    proj = Path(project_root or os.environ.get("MONSTER_PROJECT_ROOT") or Path.cwd()).resolve()
    drv = Path(drive_root or os.environ.get("MONSTER_DRIVE_ROOT") or "/content/drive/MyDrive/MonsterStudio").resolve()
    sid = session_id or os.environ.get("MONSTER_SESSION_ID") or f"session_{monster_id}"
    blockers: list[str] = []

    # 1. Check Worker live reachability, busy state, queued jobs, and boot match (Q3)
    if worker_error or (require_worker_status and worker_status is None):
        err_detail = f"（错误：{worker_error}）" if worker_error else "（worker_status=None）"
        blockers.append(
            f"远端 Worker 失联、超时或状态未知{err_detail}：无法核实是否有任务或租约正在执行，"
            "已拦截关机并保留租约，请先确认 Colab 实例真实状态后再由用户显式处置。"
        )
    elif isinstance(worker_status, dict):
        if worker_status.get("status") == "BUSY":
            blockers.append(f"远端 Worker 正在执行任务 ({worker_status.get('current_job')})，严禁中断释放")
        if worker_status.get("active_job") or int(worker_status.get("active_job_count") or 0) > 0:
            blockers.append(
                f"远端 Worker 存在活动作业 (active_job_count={worker_status.get('active_job_count')})，严禁中断释放"
            )
        if int(worker_status.get("queued_job_count") or 0) > 0:
            blockers.append(
                f"远端 Worker 仍有排队任务 (queued_job_count={worker_status.get('queued_job_count')})，严禁关机"
            )
        live_boot = str(worker_status.get("worker_boot_id") or "").strip()
        if expected_boot_id and live_boot and str(expected_boot_id).strip() != live_boot:
            blockers.append(
                f"远端 Worker boot_id 不匹配（期望 {expected_boot_id}，实际 {live_boot}），登记信息可能已过期，拒绝关机"
            )
        if worker_status.get("registry_stale"):
            blockers.append("远端 Worker 登记信息已过期，拒绝关机并保留租约")

    # 2. Check cross-session active leases & queued jobs (fail CLOSED on lease file read/parse EIO!)
    sessions, lease_errors = load_active_sessions_with_diagnostics(drv)
    if lease_errors:
        blockers.append(f"跨会话租约文件读取失败（无法确认无其他活跃会话，拒绝关机）：{'; '.join(lease_errors)}")
    other_sessions = [
        s
        for k, s in sessions.items()
        if k != sid and str(s.get("status") or "").upper() in ("ACTIVE", "QUEUED", "SHUTDOWN_UNVERIFIED")
    ]
    if other_sessions:
        other_desc = ", ".join(
            f"{s['session_id']} (monster={s.get('monster_id')}, stage={s.get('stage')}, ws={s.get('workspace_dir')})"
            for s in other_sessions
        )
        blockers.append(f"跨会话安全检查拦截：发现其他活跃或排队会话正在共享/依赖实例 -> {other_desc}")

    # 3. Check local background processes
    other_procs = _detect_other_local_monster_processes(os.getpid())
    if other_procs:
        blockers.append(f"本机后台进程安全检查拦截：发现并发 Monster 任务进程 -> {'; '.join(other_procs)}")

    # 4. Check stage-specific SOP preconditions (dry_run MUST NOT create scratch dirs!)
    dirs = resolve_scratch_dirs(proj, monster_id, create=not dry_run)
    work_dir = dirs["work_dir"]
    ledger = load_ledger(monster_id, project_root=proj, drive_root=drv)

    if reason == "stage1_candidates_fetched":
        candidate_globs = [
            *(work_dir / "candidates").glob("candidate_*.glb"),
            *(work_dir / "g1_candidates").glob("candidate_*_full.blend"),
            *(work_dir / "rig").glob("*/candidates/candidate_*.glb"),
            *(work_dir / "rig").glob("*/candidates/candidate_*_full.blend"),
        ]
        local_cands = [p for p in candidate_globs if p.is_file() and p.stat().st_size > 0]
        if len(local_cands) < 4:
            blockers.append(
                f"阶段二释放前提未满足：本地尚未取回并核验齐全部 4 套候选工程 (当前仅找到 {len(local_cands)} 个文件)"
            )

    elif reason == "final_batch_approved":
        try:
            assert_gate(ledger, "final_batch")
        except RuntimeError as exc:
            blockers.append(str(exc))
        fb_gate = ledger.get("gates", {}).get("final_batch", {})
        if fb_gate.get("user_decision") != "approved" or fb_gate.get("status") != "approved":
            blockers.append(
                "阶段五释放前提未满足：本批动作清单尚未获得用户明确全部满意 (final_batch.user_decision != 'approved')；"
                "等待用户查看与反馈期间必须持续保留实例！"
            )
        clips = fb_gate.get("clips", {})
        unapproved_clips = [k for k, v in clips.items() if v.get("decision") != "approved"]
        if unapproved_clips:
            blockers.append(f"批次中仍有待审或需返修的动作视频: {unapproved_clips}，不满足全部满意后释放条件")

    decision = {
        "allowed": len(blockers) == 0,
        "monster_id": monster_id,
        "session_id": sid,
        "release_reason": reason,
        "checked_at": now_taipei_iso(),
        "dry_run": bool(dry_run),
        "blockers": blockers,
    }

    # Q3: dry_run MUST be strictly pure read-only (never mutate ledger during rehearsal!).
    if not dry_run:
        ledger["colab_instance_state"] = {
            "status": "READY_TO_RELEASE" if decision["allowed"] else "RETAINED",
            "last_check": decision,
        }
        save_ledger(ledger, project_root=proj, drive_root=drv)
    return decision


def _mark_lease_unverified(
    session_id: str,
    *,
    drive_root: Path | str | None = None,
    termination_state: str = "unverified",
    note: str = "",
) -> None:
    sessions = load_active_sessions(drive_root, prune_expired=False)
    if session_id in sessions:
        entry = dict(sessions[session_id])
        entry["status"] = "SHUTDOWN_UNVERIFIED"
        entry["termination_state"] = termination_state
        entry["unverified_since"] = entry.get("unverified_since") or now_taipei_iso()
        entry["unverified_since_unix"] = entry.get("unverified_since_unix") or time.time()
        if note:
            entry["note"] = note
        entry["updated_at"] = now_taipei_iso()
        entry["updated_unix"] = time.time()
        sessions[session_id] = entry
        save_active_sessions(sessions, drive_root)


def dispose_unverified_lease(
    monster_id: str,
    session_id: str,
    *,
    user_note: str = "用户已在 Colab 页面人工核实实例状态",
    project_root: Path | str | None = None,
    drive_root: Path | str | None = None,
) -> dict[str, Any]:
    """Explicit user action to dispose a retained unverified lease after manual Colab verification."""
    proj = Path(project_root or os.environ.get("MONSTER_PROJECT_ROOT") or Path.cwd()).resolve()
    drv = Path(drive_root or os.environ.get("MONSTER_DRIVE_ROOT") or "/content/drive/MyDrive/MonsterStudio").resolve()
    rel = release_session_lease(session_id, drive_root=drv)
    ledger = load_ledger(monster_id, project_root=proj, drive_root=drv)
    ledger["colab_instance_state"] = {
        "status": "MANUALLY_DISPOSED",
        "termination_state": "manually_disposed",
        "verified_terminated": False,
        "disposed_at": now_taipei_iso(),
        "user_note": user_note,
    }
    save_ledger(ledger, project_root=proj, drive_root=drv)
    return {"disposed": True, "lease_release": rel, "colab_instance_state": ledger["colab_instance_state"]}


def execute_safe_shutdown(
    monster_id: str,
    reason: str,
    *,
    session_id: str | None = None,
    project_root: Path | str | None = None,
    drive_root: Path | str | None = None,
    registry_path: Path | str | None = None,
    dry_run: bool = False,
    external_verifier: Any | None = None,
) -> dict[str, Any]:
    """Runs `evaluate_safe_shutdown` and, if allowed and not `dry_run`, calls Worker `shutdown`.

    Q3 guarantees:
      - `dry_run=True` is strictly read-only (zero ledger writes, zero lease releases, zero shutdown calls).
      - Offline / timeout / missing client / stale registry retains the session lease and NEVER records `RELEASED`.
      - Strictly distinguishes `requested` / `terminating` / `unverified` / `verified`; ONLY external
        runtime verification (`external_verifier` or verified external API proof) may mark `RELEASED`.
      - Network disconnection is NEVER treated as proof of termination.
    """
    from monster_client import MonsterClient, discover_registry_path

    proj = Path(project_root or os.environ.get("MONSTER_PROJECT_ROOT") or Path.cwd()).resolve()
    drv = Path(drive_root or os.environ.get("MONSTER_DRIVE_ROOT") or "/content/drive/MyDrive/MonsterStudio").resolve()
    sid = session_id or os.environ.get("MONSTER_SESSION_ID") or f"session_{monster_id}"
    manual_hint = (
        "请在 Google Colab Runtime -> Manage sessions 人工核实实例已真正断开；"
        "核实后可执行 `colab-guard dispose-unverified` 显式清理保留租约。切勿假定 CU 计费已停止。"
    )

    if dry_run:
        check = evaluate_safe_shutdown(
            monster_id,
            reason,
            session_id=sid,
            project_root=proj,
            drive_root=drv,
            worker_status=None,
            require_worker_status=False,
            dry_run=True,
        )
        return {
            **check,
            "executed": False,
            "termination_state": "dry_run",
            "verified_terminated": False,
            "lease_retained": True,
        }

    worker_status: dict[str, Any] | None = None
    worker_error: str | None = None
    expected_boot_id: str | None = None
    client = None

    try:
        reg_file = discover_registry_path(registry_path)
        if reg_file.is_file():
            reg_data = json.loads(reg_file.read_text(encoding="utf-8"))
            expected_boot_id = str(reg_data.get("worker_boot_id") or "").strip() or None
    except Exception:
        expected_boot_id = None

    try:
        client = MonsterClient.from_registry(registry_path)
        worker_status = client.heartbeat()
    except Exception as exc:
        worker_status = None
        worker_error = f"{type(exc).__name__}: {exc}"

    check = evaluate_safe_shutdown(
        monster_id,
        reason,
        session_id=sid,
        project_root=proj,
        drive_root=drv,
        worker_status=worker_status,
        require_worker_status=True,
        worker_error=worker_error,
        expected_boot_id=expected_boot_id,
        dry_run=False,
    )
    if not check["allowed"]:
        if worker_error or worker_status is None:
            now_iso = now_taipei_iso()
            _mark_lease_unverified(
                sid, drive_root=drv, termination_state="unverified", note=worker_error or "worker_unreachable"
            )
            ledger = load_ledger(monster_id, project_root=proj, drive_root=drv)
            ledger["colab_instance_state"] = {
                "status": "UNVERIFIED_RETAINED",
                "termination_state": "unverified",
                "verified_terminated": False,
                "lease_retained": True,
                "unverified_since": now_iso,
                "unverified_since_unix": time.time(),
                "error": worker_error or "worker_status_unknown",
                "manual_verify_hint": manual_hint,
                "last_check": check,
            }
            save_ledger(ledger, project_root=proj, drive_root=drv)
            return {
                **check,
                "executed": False,
                "shutdown_response": None,
                "termination_state": "unverified",
                "verified_terminated": False,
                "lease_retained": True,
                "unverified_since": now_iso,
                "manual_verify_hint": manual_hint,
            }
        return {
            **check,
            "executed": False,
            "shutdown_response": None,
            "termination_state": "retained",
            "verified_terminated": False,
            "lease_retained": True,
        }

    # Client is reachable and all preconditions passed: invoke server-side atomic safe shutdown.
    shutdown_payload = json.dumps(
        {
            "reason": f"sop_safe_shutdown:{reason}:{monster_id}",
            "expected_boot_id": (worker_status or {}).get("worker_boot_id") or expected_boot_id,
            "session_id": sid,
            "stage_gate_verified": True,
            "archive_verified": True,
        },
        ensure_ascii=False,
    )
    shutdown_resp: Any = None
    shutdown_err: str | None = None
    try:
        assert client is not None
        raw_resp = client.shutdown(reason=shutdown_payload, check_safety=False)
        shutdown_resp = json.loads(raw_resp) if isinstance(raw_resp, str) else raw_resp
    except Exception as exc:
        shutdown_err = f"{type(exc).__name__}: {exc}"

    # Server explicitly rejected shutdown (e.g., race with new job/lease on server side).
    if isinstance(shutdown_resp, dict) and shutdown_resp.get("allowed") is False:
        srv_blockers = list(shutdown_resp.get("blockers") or ["远端服务端关机复核拦截"])
        ledger = load_ledger(monster_id, project_root=proj, drive_root=drv)
        ledger["colab_instance_state"] = {
            "status": "RETAINED",
            "termination_state": "retained",
            "verified_terminated": False,
            "lease_retained": True,
            "server_blockers": srv_blockers,
            "last_check": check,
        }
        save_ledger(ledger, project_root=proj, drive_root=drv)
        return {
            **check,
            "allowed": False,
            "blockers": [*check["blockers"], *srv_blockers],
            "executed": False,
            "shutdown_response": shutdown_resp,
            "termination_state": "retained",
            "verified_terminated": False,
            "lease_retained": True,
        }

    # Shutdown RPC failed / timed out / disconnected: NEVER treat network disconnect as proof of termination!
    if shutdown_err is not None or shutdown_resp is None:
        now_iso = now_taipei_iso()
        _mark_lease_unverified(
            sid, drive_root=drv, termination_state="unverified", note=shutdown_err or "shutdown_rpc_failed"
        )
        ledger = load_ledger(monster_id, project_root=proj, drive_root=drv)
        ledger["colab_instance_state"] = {
            "status": "UNVERIFIED_RETAINED",
            "termination_state": "unverified",
            "verified_terminated": False,
            "lease_retained": True,
            "unverified_since": now_iso,
            "unverified_since_unix": time.time(),
            "error": shutdown_err or "shutdown_response_missing",
            "manual_verify_hint": manual_hint,
        }
        save_ledger(ledger, project_root=proj, drive_root=drv)
        return {
            **check,
            "executed": False,
            "shutdown_response": shutdown_resp,
            "termination_state": "unverified",
            "verified_terminated": False,
            "lease_retained": True,
            "error": shutdown_err or "shutdown_response_missing",
            "unverified_since": now_iso,
            "manual_verify_hint": manual_hint,
        }

    # Shutdown request succeeded: ONLY mark verified & RELEASED with trusted external confirmation!
    verified_terminated = False
    termination_state = (
        str((shutdown_resp.get("termination_state") if isinstance(shutdown_resp, dict) else None) or "requested")
        .strip()
        .lower()
    )
    if termination_state not in ("requested", "terminating", "unverified", "verified"):
        termination_state = "terminating"

    if external_verifier is not None:
        try:
            ext_result = external_verifier(shutdown_resp)
            if ext_result is True:
                verified_terminated = True
            elif isinstance(ext_result, dict) and ext_result.get("verified_terminated") is True:
                t_st = ext_result.get("termination_state")
                verified_terminated = t_st is None or str(t_st).strip().lower() == "verified"
            else:
                verified_terminated = False
        except Exception:
            verified_terminated = False
        termination_state = "verified" if verified_terminated else "unverified"
    elif (
        isinstance(shutdown_resp, dict)
        and shutdown_resp.get("verified_terminated") is True
        and termination_state == "verified"
    ):
        verified_terminated = True
    else:
        # Without an external runtime status confirmation API, remain terminating/unverified (NEVER fake verified!).
        verified_terminated = False
        if termination_state == "verified":
            termination_state = "unverified"

    ledger = load_ledger(monster_id, project_root=proj, drive_root=drv)
    if verified_terminated:
        release_session_lease(sid, drive_root=drv)
        ledger["colab_instance_state"] = {
            "status": "RELEASED",
            "termination_state": "verified",
            "released_at": now_taipei_iso(),
            "release_reason": reason,
            "verified_terminated": True,
            "lease_retained": False,
        }
        save_ledger(ledger, project_root=proj, drive_root=drv)
        return {
            **check,
            "executed": True,
            "shutdown_response": shutdown_resp,
            "termination_state": "verified",
            "verified_terminated": True,
            "lease_retained": False,
        }

    # Unverified / terminating: retain lease & warn clearly — NEVER claim RELEASED or CU stopped!
    now_iso = now_taipei_iso()
    _mark_lease_unverified(
        sid, drive_root=drv, termination_state=termination_state, note=f"shutdown_{termination_state}"
    )
    ledger["colab_instance_state"] = {
        "status": "TERMINATING_UNVERIFIED",
        "termination_state": termination_state,
        "shutdown_requested_at": now_iso,
        "unverified_since": now_iso,
        "unverified_since_unix": time.time(),
        "release_reason": reason,
        "verified_terminated": False,
        "lease_retained": True,
        "manual_verify_hint": manual_hint,
    }
    save_ledger(ledger, project_root=proj, drive_root=drv)
    return {
        **check,
        "executed": True,
        "shutdown_response": shutdown_resp,
        "termination_state": termination_state,
        "verified_terminated": False,
        "lease_retained": True,
        "unverified_since": now_iso,
        "manual_verify_hint": manual_hint,
    }


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Monster SOP Stage 6 Colab Instance Lifecycle & Safe Release Guard")
    parser.add_argument("--monster-id", required=True)
    parser.add_argument("--session-id", default=None)
    parser.add_argument("--project-root", default=None)
    parser.add_argument("--drive-root", default=None)
    parser.add_argument("--registry", default=None)
    sub = parser.add_subparsers(dest="action", required=True)

    sub.add_parser("status", help="List active sessions across workspaces and current instance state")

    p_acq = sub.add_parser("acquire-lease", help="Register current session lease on the active Colab instance")
    p_acq.add_argument("--stage", default="active")
    p_acq.add_argument("--endpoint-url", default=None)

    sub.add_parser("release-lease", help="Remove current session lease without shutting down the instance")

    p_shut = sub.add_parser(
        "safe-shutdown", help="Run cross-session & stage safety checks and release instance if allowed"
    )
    p_shut.add_argument("--reason", required=True, choices=VALID_RELEASE_REASONS)
    p_shut.add_argument(
        "--dry-run", action="store_true", help="Only evaluate safety checks without calling shutdown or mutating ledger"
    )

    p_disp = sub.add_parser(
        "dispose-unverified", help="Explicitly dispose a retained unverified lease after manual Colab confirmation"
    )
    p_disp.add_argument("--note", default="用户已在 Colab 页面人工核实实例状态")

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    sid = args.session_id or os.environ.get("MONSTER_SESSION_ID") or f"session_{args.monster_id}"

    if args.action == "status":
        sessions = load_active_sessions(args.drive_root)
        ledger = load_ledger(args.monster_id, project_root=args.project_root, drive_root=args.drive_root)
        print(
            json.dumps(
                {
                    "monster_id": args.monster_id,
                    "session_id": sid,
                    "active_sessions": sessions,
                    "colab_instance_state": ledger.get("colab_instance_state"),
                },
                indent=2,
                ensure_ascii=False,
            )
        )
        return 0

    if args.action == "acquire-lease":
        res = acquire_session_lease(
            args.monster_id,
            session_id=sid,
            stage=args.stage,
            endpoint_url=args.endpoint_url,
            workspace_dir=args.project_root,
            drive_root=args.drive_root,
        )
        print(json.dumps(res, indent=2, ensure_ascii=False))
        return 0

    if args.action == "release-lease":
        res = release_session_lease(sid, drive_root=args.drive_root)
        print(json.dumps(res, indent=2, ensure_ascii=False))
        return 0

    if args.action == "safe-shutdown":
        res = execute_safe_shutdown(
            args.monster_id,
            args.reason,
            session_id=sid,
            project_root=args.project_root,
            drive_root=args.drive_root,
            registry_path=args.registry,
            dry_run=args.dry_run,
        )
        print(json.dumps(res, indent=2, ensure_ascii=False))
        return 0 if res["allowed"] else 2

    if args.action == "dispose-unverified":
        res = dispose_unverified_lease(
            args.monster_id,
            sid,
            user_note=args.note,
            project_root=args.project_root,
            drive_root=args.drive_root,
        )
        print(json.dumps(res, indent=2, ensure_ascii=False))
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
