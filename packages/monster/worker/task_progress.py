"""Task and training progress helpers using only the Python standard library.

Provides shared, side-effect-free selection/merging logic for Worker, Notebook,
and CLI monitors (Q2 / Q5 / Q10), canonical path deduplication, durable atomic
writes, structured missing/corrupt/unreadable diagnostics, schema validation,
and a single-instance background-refreshing timestamped GPU telemetry sampler.
"""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import threading
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Iterable
from zoneinfo import ZoneInfo

PROGRESS_SCHEMA_VERSION = 2
PROTOCOL_VERSION = 1
JOB_TASK_VERSION = "monster-job-v2"

TRANSIENT_PAYLOAD_KEYS = frozenset(
    {
        "idempotency_key",
        "request_id",
        "client_intent_id",
        "trace_id",
        "submitted_at",
        "client_timestamp",
    }
)
SENSITIVE_KEY_MARKERS = (
    "token",
    "password",
    "passwd",
    "secret",
    "authorization",
    "cookie",
    "credential",
    "api_key",
    "apikey",
)

TERMINAL_STATUSES = frozenset({"completed", "failed", "cancelled"})
ACTIVE_STATUSES = frozenset({"queued", "running", "cancelling"})
VALID_JOB_STATUSES = frozenset(TERMINAL_STATUSES | ACTIVE_STATUSES | {"conflict_quarantined"})
TRAINING_STAGES = frozenset({"training", "stage3_dinov2_done"})
REVIEW_PENDING_STAGES = frozenset(
    {
        "stage1_completed",
        "awaiting_exam_review",
        "awaiting_reexam_review",
        "reexam_verification_incomplete",
    }
)
REVIEW_JOB_TYPES = frozenset(
    {
        "rig_candidates",
        "train_monster_probe",
        "reexam_only",
    }
)

STAGE_ORDER_MAP: dict[str, tuple[str, ...]] = {
    "rig_candidates": ("rigging", "rigging_audit", "stage1_completed"),
    "train_monster_probe": (
        "synthesizing",
        "training",
        "exam_rendering",
        "exam_inference",
        "awaiting_exam_review",
    ),
    "reexam_only": (
        "reexam_rendering",
        "reexam_inference",
        "reexam_baking",
        "reexam_verifying",
        "awaiting_reexam_review",
    ),
    "generate_actions_batch": ("animating", "animating_packaging", "animating_completed"),
    "noop": ("noop",),
}

STAGE_DISPLAY_MAP: dict[str, str] = {
    "queued": "已入队（等待执行）",
    "synthesizing": "合成训练图",
    "training": "训练 DINOv2 姿态头",
    "stage3_dinov2_done": "DINOv2 姿态头训练完成（待进入考试）",
    "exam_rendering": "视频考试渲染",
    "exam_inference": "已有视频考试推理",
    "reexam_rendering": "复考视频重新渲染",
    "reexam_inference": "快速复考推理",
    "reexam_baking": "复考 IK 烘焙",
    "reexam_verifying": "复考 GLB 回读校验",
    "reexam_verification_incomplete": "复考产物未完整验证",
    "awaiting_exam_review": "考试完成，等待 G3 审阅",
    "awaiting_reexam_review": "复考完成，等待 G3 审阅",
    "rigging": "候选骨骼生成",
    "rigging_audit": "候选骨骼几何审计",
    "stage1_completed": "候选骨骼生成完成",
    "animating": "MiniMax H3 动作生成",
    "animating_packaging": "动作产物打包",
    "animating_completed": "动作生成与烘焙完成",
    "noop": "连通性测试 (noop)",
    "scope_mismatch": "查询作用域不匹配",
    "conflict_quarantined": "作业副本终态冲突（已隔离待查）",
    "idle": "就绪（等待任务）",
}


def now_taipei_str() -> str:
    return datetime.now(ZoneInfo("Asia/Taipei")).strftime("%Y-%m-%d %H:%M:%S")


def now_taipei_iso() -> str:
    return datetime.now(ZoneInfo("Asia/Taipei")).isoformat()


def stage_display_for(stage: str) -> str:
    return STAGE_DISPLAY_MAP.get(stage, stage or "就绪（等待任务）")


def stage_position_for(job_type: str, stage: str) -> tuple[int | None, int | None]:
    """Returns (1-based stage_index, stage_total) for known pipelines."""
    order = STAGE_ORDER_MAP.get(str(job_type or "").strip())
    if not order:
        return None, None
    norm_stage = "training" if stage == "stage3_dinov2_done" else str(stage or "").strip()
    if norm_stage in order:
        return order.index(norm_stage) + 1, len(order)
    return None, len(order)


def format_eta(seconds: float) -> str:
    if seconds <= 0:
        return "即将完成"
    sec = int(round(seconds))
    if sec < 60:
        return f"约 {sec} 秒"
    mins = round(sec / 60)
    if mins < 60:
        return f"约 {mins} 分钟"
    hours = mins // 60
    rem_mins = mins % 60
    return f"约 {hours} 小时 {rem_mins} 分钟"


def dedupe_paths_preserve_order(paths: Iterable[Path | str]) -> list[Path]:
    """Deduplicates target paths by canonical normalized path while preserving order."""
    seen: set[str] = set()
    result: list[Path] = []
    for item in paths:
        p = item if isinstance(item, Path) else Path(item)
        try:
            key = str(p.resolve(strict=False))
        except Exception:
            key = os.path.normpath(os.path.abspath(str(p)))
        if key not in seen:
            seen.add(key)
            result.append(p)
    return result


def atomic_write_json_detailed(target: Path, data: dict[str, Any]) -> dict[str, Any]:
    """Atomically writes JSON with fsync and returns structured durability status."""
    tmp: Path | None = None
    try:
        target.parent.mkdir(parents=True, exist_ok=True)
        tmp = target.with_name(f".{target.name}.{os.getpid()}.{threading.get_ident()}.tmp")
        payload = json.dumps(data, indent=2, ensure_ascii=False)
        with open(tmp, "w", encoding="utf-8") as fh:
            fh.write(payload)
            fh.flush()
            try:
                os.fsync(fh.fileno())
            except OSError:
                pass
        tmp.replace(target)
        return {"path": str(target), "ok": True, "error": None}
    except Exception as exc:
        if tmp is not None:
            try:
                if tmp.exists():
                    tmp.unlink()
            except OSError:
                pass
        return {"path": str(target), "ok": False, "error": f"{type(exc).__name__}: {exc}"}


def atomic_write_json(target: Path, data: dict[str, Any]) -> bool:
    return bool(atomic_write_json_detailed(target, data)["ok"])


def write_progress_files(targets: list[Path], data: dict[str, Any]) -> dict[str, Any]:
    """Writes progress payload to canonically deduplicated targets and reports per-target status."""
    deduped = dedupe_paths_preserve_order(targets)
    results = [atomic_write_json_detailed(target, data) for target in deduped]
    return {
        "ok": any(r["ok"] for r in results) if results else True,
        "all_ok": all(r["ok"] for r in results) if results else True,
        "written_count": sum(1 for r in results if r["ok"]),
        "total_targets": len(results),
        "deduped_removed": max(0, len(targets) - len(deduped)),
        "results": results,
    }


def read_json_detailed(path: Path) -> dict[str, Any]:
    """Reads a JSON object file distinguishing `ok`, `missing`, `corrupt`, and `unreadable` (EIO)."""
    try:
        raw = path.read_text(encoding="utf-8")
    except FileNotFoundError:
        return {"path": str(path), "state": "missing", "data": None, "error": None}
    except Exception as exc:
        return {
            "path": str(path),
            "state": "unreadable",
            "data": None,
            "error": f"读取 {path.name} 失败: {type(exc).__name__}: {exc}",
        }
    try:
        data = json.loads(raw)
    except Exception as exc:
        return {
            "path": str(path),
            "state": "corrupt",
            "data": None,
            "error": f"解析 {path.name} JSON 失败: {type(exc).__name__}: {exc}",
        }
    if not isinstance(data, dict):
        return {
            "path": str(path),
            "state": "corrupt",
            "data": None,
            "error": f"{path.name} 内容格式异常: 期望 JSON 对象",
        }
    return {"path": str(path), "state": "ok", "data": data, "error": None}


def read_json_with_diagnostics(path: Path) -> tuple[dict[str, Any] | None, str | None]:
    res = read_json_detailed(path)
    return res["data"], res["error"]


def _safe_int(val: Any, default: int = 0) -> int:
    try:
        if val is None or isinstance(val, bool):
            return default
        return int(val)
    except Exception:
        return default


def _safe_float(val: Any, default: float = 0.0) -> float:
    try:
        if val is None or isinstance(val, bool):
            return default
        return float(val)
    except Exception:
        return default


def _strict_optional_int(val: Any) -> tuple[bool, int]:
    if val is None:
        return True, 0
    if isinstance(val, bool):
        return False, 0
    if isinstance(val, int):
        return True, val
    if isinstance(val, float) and val.is_integer():
        return True, int(val)
    if isinstance(val, str) and val.strip().lstrip("-").isdigit():
        return True, int(val.strip())
    return False, 0


def _strict_optional_float(val: Any) -> tuple[bool, float]:
    if val is None:
        return True, 0.0
    if isinstance(val, bool):
        return False, 0.0
    if isinstance(val, (int, float)):
        return True, float(val)
    try:
        return True, float(str(val).strip())
    except Exception:
        return False, 0.0


def validate_job_record(
    rec: Any,
    *,
    expected_job_id: str | None = None,
) -> tuple[dict[str, Any] | None, list[str]]:
    """Validates job record schema and field types (compatible with legacy records; isolates corrupt JSON)."""
    errors: list[str] = []
    if not isinstance(rec, dict):
        return None, ["job_record_not_object"]

    jid = rec.get("job_id")
    if not isinstance(jid, str) or not jid.strip():
        errors.append("missing_or_invalid:job_id")
    else:
        jid = jid.strip()
        if expected_job_id and jid != str(expected_job_id).strip():
            errors.append(f"mismatched_job_id:{jid}")

    jtype = rec.get("job_type")
    if not isinstance(jtype, str) or not jtype.strip():
        errors.append("missing_or_invalid:job_type")

    status = rec.get("status")
    if not isinstance(status, str) or status.strip() not in VALID_JOB_STATUSES:
        errors.append(f"missing_or_invalid:status:{status!r}")

    mid = rec.get("monster_id")
    if mid is not None and not isinstance(mid, str):
        errors.append("invalid_type:monster_id")

    seq_ok, seq_val = _strict_optional_int(rec.get("seq"))
    if not seq_ok or seq_val < 0:
        errors.append(f"invalid_field:seq:{rec.get('seq')!r}")

    att_raw = rec.get("attempt")
    if att_raw is not None:
        att_ok, att_val = _strict_optional_int(att_raw)
        if not att_ok or att_val < 1:
            errors.append(f"invalid_field:attempt:{att_raw!r}")
    else:
        att_val = 1

    upd_ok, upd_val = _strict_optional_float(rec.get("updated_unix"))
    if not upd_ok:
        errors.append(f"invalid_field:updated_unix:{rec.get('updated_unix')!r}")

    pct_raw = rec.get("overall_pct")
    if pct_raw is not None:
        pct_ok, _ = _strict_optional_float(pct_raw)
        if not pct_ok:
            errors.append(f"invalid_field:overall_pct:{pct_raw!r}")

    warns_raw = rec.get("warnings")
    if warns_raw is not None and not isinstance(warns_raw, list):
        errors.append(f"invalid_field:warnings:expected_list_got_{type(warns_raw).__name__}")

    persist_raw = rec.get("persistence")
    if persist_raw is not None and not isinstance(persist_raw, dict):
        errors.append(f"invalid_field:persistence:expected_dict_got_{type(persist_raw).__name__}")

    payload_raw = rec.get("payload")
    if payload_raw is not None and not isinstance(payload_raw, dict):
        errors.append(f"invalid_field:payload:expected_dict_got_{type(payload_raw).__name__}")

    norm_params_raw = rec.get("normalized_params")
    if norm_params_raw is not None and not isinstance(norm_params_raw, dict):
        errors.append(f"invalid_field:normalized_params:expected_dict_got_{type(norm_params_raw).__name__}")

    for str_field in (
        "stage",
        "stage_display",
        "detail",
        "eta_str",
        "worker_boot_id",
        "input_fingerprint",
        "payload_digest",
        "task_version",
    ):
        sv = rec.get(str_field)
        if sv is not None and not isinstance(sv, str):
            errors.append(f"invalid_field:{str_field}:expected_str_got_{type(sv).__name__}")

    if errors:
        return None, errors

    normalized = dict(rec)
    normalized["job_id"] = str(jid).strip()
    normalized["job_type"] = str(jtype).strip()
    normalized["monster_id"] = str(mid or "").strip()
    normalized["status"] = str(status).strip()
    normalized["attempt"] = att_val
    normalized["seq"] = seq_val
    if isinstance(warns_raw, list):
        normalized["warnings"] = [str(w) for w in warns_raw]
    if rec.get("updated_unix") is not None:
        normalized["updated_unix"] = upd_val
    if not isinstance(normalized.get("created_at"), str) or not normalized.get("created_at"):
        normalized["created_at"] = str(normalized.get("updated_at") or now_taipei_iso())
    return normalized, []


def _terminal_signature(rec: dict[str, Any]) -> tuple[Any, ...]:
    """Signature for detecting materially conflicting terminal copies of the same attempt."""
    status = str(rec.get("status") or "").strip()
    boot = str(rec.get("worker_boot_id") or "").strip()
    fcode = str(rec.get("failure_code") or "").strip()
    interrupted = bool(rec.get("interrupted", False))
    cancel_confirmed = bool(rec.get("cancel_confirmed", False))
    return (status, boot, fcode, interrupted, cancel_confirmed)


def _is_verifiable_terminal(rec: dict[str, Any]) -> bool:
    status = str(rec.get("status") or "").strip()
    if status not in TERMINAL_STATUSES:
        return False
    return bool(str(rec.get("job_id") or "").strip() and str(rec.get("job_type") or "").strip())


def select_authoritative_job_record(
    candidates: Iterable[dict[str, Any] | None],
    job_id: str | None = None,
) -> dict[str, Any]:
    """Side-effect-free authoritative selector across multiple job copies (local WORK / Drive / memory).

    Rules (Q2):
      1. Validates every candidate's required identity and field types (isolating corrupt copies
         and preferring valid mirrors rather than crashing startup).
      2. Inspects job_id, worker_boot_id, attempt, and monotonic seq first; updated_unix is only
         a compatibility tie-breaker.
      3. Within the highest attempt, a verifiable terminal record wins over non-terminal copies.
      4. Two materially conflicting terminal records for the same attempt are quarantined rather
         than silently overwritten.
    """
    norm_jid = str(job_id or "").strip() or None
    diagnostics: list[str] = []
    warnings: list[str] = []
    valid: list[dict[str, Any]] = []
    corrupt_count = 0

    for item in candidates:
        if item is None:
            continue
        norm_rec, errs = validate_job_record(item, expected_job_id=norm_jid)
        if errs:
            corrupt_count += 1
            diagnostics.append(f"corrupt_job_record:{','.join(errs)}")
            warnings.append(f"检测到结构损坏或字段非法的作业副本（已隔离忽略）：{', '.join(errs)}")
            continue
        assert norm_rec is not None
        valid.append(norm_rec)

    if not valid:
        return {
            "record": None,
            "conflict": False,
            "corrupt": corrupt_count > 0,
            "conflict_records": [],
            "diagnostics": diagnostics,
            "warnings": warnings,
            "selection_reason": "all_candidates_corrupt" if corrupt_count > 0 else "no_candidates",
        }

    max_attempt = max(max(1, _safe_int(c.get("attempt"), 1)) for c in valid)
    top_attempt = [c for c in valid if max(1, _safe_int(c.get("attempt"), 1)) == max_attempt]
    if len(top_attempt) < len(valid):
        diagnostics.append(f"selected_higher_attempt:{max_attempt}")

    terminals = [c for c in top_attempt if _is_verifiable_terminal(c)]
    if terminals:
        distinct_statuses = {str(c.get("status") or "").strip() for c in terminals}
        if len(distinct_statuses) > 1:
            warnings.append(
                f"检测到作业 {norm_jid or terminals[0].get('job_id')} 在同一次尝试(attempt={max_attempt})"
                f"存在冲突终态 {sorted(distinct_statuses)}，已隔离待人工核查（拒绝盲目覆盖）。"
            )
            diagnostics.append(f"conflicting_terminal_statuses:{','.join(sorted(distinct_statuses))}")
            anchor = max(
                terminals,
                key=lambda c: (_safe_int(c.get("seq"), 0), _safe_float(c.get("updated_unix"), 0.0)),
            )
            quarantined = {
                **anchor,
                "status": "conflict_quarantined",
                "job_status": "conflict_quarantined",
                "stage": "conflict_quarantined",
                "stage_display": stage_display_for("conflict_quarantined"),
                "failure_code": "conflicting_terminal_records",
                "conflict_detected": True,
                "conflict_statuses": sorted(distinct_statuses),
                "error": (
                    f"检测到本地与 Drive 存在冲突终态 {sorted(distinct_statuses)}，"
                    "已隔离保留双副本，请人工核实产物后再处置。"
                ),
            }
            return {
                "record": quarantined,
                "conflict": True,
                "corrupt": corrupt_count > 0,
                "conflict_records": terminals,
                "diagnostics": diagnostics,
                "warnings": warnings,
                "selection_reason": "conflicting_terminals_quarantined",
            }

        distinct_sigs = {_terminal_signature(c) for c in terminals}
        if len(distinct_sigs) > 1:
            boots = {str(c.get("worker_boot_id") or "").strip() for c in terminals if c.get("worker_boot_id")}
            if len(boots) > 1:
                f_codes = {str(c.get("failure_code") or "") for c in terminals}
                if len(f_codes) > 1 or any(bool(c.get("interrupted")) for c in terminals) != all(
                    bool(c.get("interrupted")) for c in terminals
                ):
                    warnings.append(
                        f"检测到作业 {norm_jid or terminals[0].get('job_id')} 在同一次尝试存在跨 boot 冲突终态，已隔离待查。"
                    )
                    diagnostics.append("conflicting_terminal_boots")
                    anchor = max(
                        terminals,
                        key=lambda c: (_safe_int(c.get("seq"), 0), _safe_float(c.get("updated_unix"), 0.0)),
                    )
                    quarantined = {
                        **anchor,
                        "status": "conflict_quarantined",
                        "job_status": "conflict_quarantined",
                        "stage": "conflict_quarantined",
                        "stage_display": stage_display_for("conflict_quarantined"),
                        "failure_code": "conflicting_terminal_records",
                        "conflict_detected": True,
                        "error": "检测到不同实例对同一次尝试写入了冲突终态，已隔离待查。",
                    }
                    return {
                        "record": quarantined,
                        "conflict": True,
                        "corrupt": corrupt_count > 0,
                        "conflict_records": terminals,
                        "diagnostics": diagnostics,
                        "warnings": warnings,
                        "selection_reason": "conflicting_terminal_boots_quarantined",
                    }

        best_terminal = max(
            terminals,
            key=lambda c: (
                _safe_int(c.get("seq"), 0),
                1 if c.get("result") is not None else 0,
                _safe_float(c.get("finished_unix"), 0.0),
                _safe_float(c.get("updated_unix"), 0.0),
            ),
        )
        if len(terminals) < len(top_attempt):
            diagnostics.append("terminal_preferred_over_non_terminal")
        return {
            "record": best_terminal,
            "conflict": False,
            "corrupt": corrupt_count > 0,
            "conflict_records": [],
            "diagnostics": diagnostics,
            "warnings": warnings,
            "selection_reason": "verifiable_terminal",
        }

    status_rank = {"queued": 1, "running": 2, "cancelling": 3}
    best_active = max(
        top_attempt,
        key=lambda c: (
            _safe_int(c.get("seq"), 0),
            status_rank.get(str(c.get("status") or "").strip(), 0),
            _safe_float(c.get("updated_unix"), 0.0),
        ),
    )
    has_seq = any(_safe_int(c.get("seq"), 0) > 0 for c in top_attempt)
    return {
        "record": best_active,
        "conflict": False,
        "corrupt": corrupt_count > 0,
        "conflict_records": [],
        "diagnostics": diagnostics,
        "warnings": warnings,
        "selection_reason": "monotonic_seq" if has_seq else "legacy_timestamp_fallback",
    }


def training_progress_matches_task(
    task_data: dict[str, Any] | None,
    train_data: dict[str, Any] | None,
    monster_id: str | None = None,
) -> tuple[bool, str | None]:
    """Validates whether `training_progress.json` belongs to the active task & stage."""
    if not train_data:
        return False, None

    train_mid = str(train_data.get("monster_id") or "").strip()
    if monster_id and train_mid and train_mid != monster_id:
        return False, "training_monster_id_mismatch"

    if not task_data:
        return True, "legacy_training_only"

    task_mid = str(task_data.get("monster_id") or "").strip()
    if task_mid and train_mid and train_mid != task_mid:
        return False, "training_monster_id_mismatch"

    task_stage = str(task_data.get("stage") or "").strip()
    if task_stage not in TRAINING_STAGES:
        return False, f"training_stage_mismatch:{task_stage or 'unknown'}"

    task_status = str(task_data.get("status") or "").strip()
    if task_status in ("failed", "cancelled", "cancelling", "conflict_quarantined"):
        return False, f"task_status_precedence:{task_status}"

    task_job_id = str(task_data.get("job_id") or "").strip()
    train_job_id = str(train_data.get("job_id") or "").strip()
    if task_job_id:
        if train_job_id:
            if train_job_id != task_job_id:
                return False, "training_job_id_mismatch"
            return True, None
        task_started = _safe_float(
            task_data.get("stage_started_unix") or task_data.get("started_unix") or task_data.get("updated_unix"),
            0.0,
        )
        train_updated = _safe_float(train_data.get("updated_unix"), 0.0)
        if task_started > 0.0 and train_updated + 1.0 < task_started:
            return False, "stale_legacy_training_progress"
        return True, "legacy_training_without_job_id"

    if task_status == "running" and bool(train_data.get("training_completed")):
        task_updated = _safe_float(task_data.get("updated_unix"), 0.0)
        train_updated = _safe_float(train_data.get("updated_unix"), 0.0)
        if train_updated <= task_updated:
            return False, "stale_completed_training_progress"
    return True, None


class GpuTelemetrySampler:
    """Single-instance timestamped GPU telemetry sampler with non-blocking background refresh (Q10 / P1 #3).

    Queries read the cache immediately and trigger at most one in-flight background `nvidia-smi`
    probe when expired, preventing 1.5s blocking stalls or duplicate concurrent probes.
    """

    def __init__(
        self,
        *,
        min_interval_sec: float = 2.0,
        stale_threshold_sec: float = 15.0,
        probe_timeout_sec: float = 1.5,
    ) -> None:
        self.min_interval_sec = max(0.1, float(min_interval_sec))
        self.stale_threshold_sec = max(self.min_interval_sec, float(stale_threshold_sec))
        self.probe_timeout_sec = max(0.2, float(probe_timeout_sec))
        self._lock = threading.Lock()
        self._last_sample: dict[str, Any] | None = None
        self._last_sampled_unix: float = 0.0
        self._inflight: bool = False
        self.probe_count: int = 0

    def _probe_live(self, *, allow_subprocess: bool = True) -> dict[str, Any]:
        name = "unknown"
        used = 0.0
        total = 0.0
        util = 0.0
        ok = False
        try:
            import torch  # type: ignore

            if torch.cuda.is_available():
                name = str(torch.cuda.get_device_name(0))
                used = round(float(torch.cuda.memory_allocated(0)) / (1024**2), 1)
                total = round(float(torch.cuda.get_device_properties(0).total_memory) / (1024**2), 1)
                ok = True
        except Exception:
            pass
        if allow_subprocess:
            try:
                raw = subprocess.check_output(
                    [
                        "nvidia-smi",
                        "--query-gpu=name,utilization.gpu,memory.used,memory.total",
                        "--format=csv,noheader,nounits",
                    ],
                    text=True,
                    timeout=self.probe_timeout_sec,
                ).strip()
                first_line = raw.splitlines()[0] if raw else ""
                parts = [p.strip() for p in first_line.split(",")]
                if len(parts) >= 4:
                    name = parts[0]
                    util = float(parts[1])
                    used = float(parts[2])
                    total = float(parts[3])
                    ok = True
            except Exception:
                pass
        display = (
            f"{name} · 显存: {used:.0f} / {total:.0f} MiB · 利用率: {util:.0f}%"
            if total > 0
            else (f"{name} (CPU)" if name != "unknown" else "CPU 模式")
        )
        return {
            "gpu": name,
            "name": name,
            "vram_used_mib": used,
            "vram_total_mib": total,
            "gpu_util_pct": util,
            "display": display,
            "telemetry_status": "ok" if ok else "unknown",
        }

    def _trigger_background_probe(self) -> None:
        with self._lock:
            if self._inflight:
                return
            self._inflight = True

        def _bg() -> None:
            try:
                fresh = self._probe_live(allow_subprocess=True)
                now = time.time()
                with self._lock:
                    self.probe_count += 1
                    self._last_sample = dict(fresh)
                    self._last_sampled_unix = now
            finally:
                with self._lock:
                    self._inflight = False

        threading.Thread(target=_bg, daemon=True, name="monster-gpu-telemetry").start()

    def snapshot(
        self,
        *,
        allow_subprocess: bool = True,
        force: bool = False,
        now_unix: float | None = None,
    ) -> dict[str, Any]:
        now = time.time() if now_unix is None else float(now_unix)
        with self._lock:
            cached = dict(self._last_sample) if self._last_sample is not None else None
            cached_ts = self._last_sampled_unix

        if cached is not None and not force:
            age = round(max(0.0, now - cached_ts), 2)
            is_stale = age > self.stale_threshold_sec
            if allow_subprocess and (now - cached_ts) >= self.min_interval_sec:
                self._trigger_background_probe()
            return self._decorate(cached, sampled_unix=cached_ts, age_sec=age, is_stale=is_stale)

        if force and allow_subprocess:
            # Single-flight blocking refresh only when explicitly forced.
            with self._lock:
                already_running = self._inflight
                if not already_running:
                    self._inflight = True
            if not already_running:
                try:
                    fresh = self._probe_live(allow_subprocess=True)
                    with self._lock:
                        self.probe_count += 1
                        self._last_sample = dict(fresh)
                        self._last_sampled_unix = now
                    return self._decorate(fresh, sampled_unix=now, age_sec=0.0, is_stale=False)
                finally:
                    with self._lock:
                        self._inflight = False
            if cached is not None:
                age = round(max(0.0, now - cached_ts), 2)
                return self._decorate(
                    cached, sampled_unix=cached_ts, age_sec=age, is_stale=age > self.stale_threshold_sec
                )

        # First-ever sample or allow_subprocess=False: return lightweight non-blocking sample & schedule background refresh.
        light = self._probe_live(allow_subprocess=False)
        with self._lock:
            if self._last_sample is None:
                self._last_sample = dict(light)
                self._last_sampled_unix = now
                out_sample = dict(light)
                out_ts = now
            else:
                out_sample = dict(self._last_sample)
                out_ts = self._last_sampled_unix
        if allow_subprocess:
            self._trigger_background_probe()
        age = round(max(0.0, now - out_ts), 2)
        return self._decorate(out_sample, sampled_unix=out_ts, age_sec=age, is_stale=age > self.stale_threshold_sec)

    def seed(self, sample: dict[str, Any], sampled_unix: float | None = None) -> None:
        ts = time.time() if sampled_unix is None else float(sampled_unix)
        with self._lock:
            self._last_sample = dict(sample)
            self._last_sampled_unix = ts

    def reset(self) -> None:
        with self._lock:
            self._last_sample = None
            self._last_sampled_unix = 0.0
            self._inflight = False
            self.probe_count = 0

    @staticmethod
    def _decorate(sample: dict[str, Any], *, sampled_unix: float, age_sec: float, is_stale: bool) -> dict[str, Any]:
        out = dict(sample)
        out["sampled_unix"] = sampled_unix
        out["telemetry_age_sec"] = age_sec
        out["stale"] = bool(is_stale)
        if is_stale:
            out["telemetry_status"] = "unknown"
            out["gpu"] = "unknown"
            out["name"] = "unknown"
            out["display"] = f"GPU 遥测已过期（{age_sec:.0f}s 前，标记未知）"
        return out


_GPU_SAMPLER = GpuTelemetrySampler()


def get_gpu_telemetry_sampler() -> GpuTelemetrySampler:
    return _GPU_SAMPLER


def sample_gpu_telemetry(*, allow_subprocess: bool = True, force: bool = False) -> dict[str, Any]:
    return _GPU_SAMPLER.snapshot(allow_subprocess=allow_subprocess, force=force)


def interpret_external_verifier_result(raw: Any) -> bool:
    """Strictly validates external shutdown verifier results (Observation #1).

    ONLY accepts strict `True` or an explicit dict proving `verified_terminated is True`
    (and `termination_state` absent or `"verified"`). Never treats non-empty dicts like
    `{"verified_terminated": False}` as truthy!
    """
    if raw is True:
        return True
    if isinstance(raw, dict):
        if raw.get("verified_terminated") is True:
            tstate = raw.get("termination_state")
            if tstate is None or str(tstate).strip().lower() == "verified":
                return True
    return False


def _derive_review_status(
    job_type: str,
    stage: str,
    job_status: str,
    raw_review: Any = None,
) -> str:
    """Separates human review status from training/algorithm execution completion.

    NEVER maps training completion or algorithm exam_passed to human 'approved'.
    """
    if isinstance(raw_review, str) and raw_review.strip() in ("pending", "not_required"):
        return raw_review.strip()
    if stage in REVIEW_PENDING_STAGES:
        return "pending"
    if job_type in REVIEW_JOB_TYPES and job_status not in ("idle", "not_found", "scope_mismatch"):
        return "pending"
    return "not_required"


def _select_newest_progress(
    candidates: Iterable[dict[str, Any] | None],
    predicate: Any | None = None,
    *,
    live_boot_id: str = "",
) -> dict[str, Any]:
    """Selects newest progress record WITHOUT comparing local `seq` across different jobs (P0 #10).

    1. Groups candidates by `(job_id, attempt)` (or anonymous key when legacy lacks `job_id`).
    2. Within the SAME `(job_id, attempt)`, compares `(terminal_rank, seq, updated_unix)` so
       higher seq / terminal wins for the same job.
    3. Across DIFFERENT jobs, selects by `(updated_unix, active_on_live_boot)` — never letting an
       old cancelled job with seq=11 at t=10 beat a newer running job with no seq at t=20!
    """
    per_group: dict[tuple[str, int], dict[str, Any]] = {}
    for item in candidates:
        if not isinstance(item, dict) or not item:
            continue
        if predicate is not None and not predicate(item):
            continue
        jid = str(item.get("job_id") or "").strip()
        att = max(1, _safe_int(item.get("attempt"), 1))
        if jid:
            group_key = (f"job:{jid}", att)
        else:
            mid = str(item.get("monster_id") or "").strip()
            stage = str(item.get("stage") or "").strip()
            group_key = (f"legacy:{mid}:{stage}", 1)

        cand_term = 1 if str(item.get("status") or "").strip() in TERMINAL_STATUSES else 0
        cand_seq = _safe_int(item.get("seq"), 0)
        cand_ts = _safe_float(item.get("updated_unix"), 0.0)
        existing = per_group.get(group_key)
        if existing is None:
            per_group[group_key] = dict(item)
        else:
            ex_term = 1 if str(existing.get("status") or "").strip() in TERMINAL_STATUSES else 0
            ex_seq = _safe_int(existing.get("seq"), 0)
            ex_ts = _safe_float(existing.get("updated_unix"), 0.0)
            if (cand_term, cand_seq, cand_ts) >= (ex_term, ex_seq, ex_ts):
                per_group[group_key] = dict(item)

    if not per_group:
        return {}

    def _cross_job_key(rec: dict[str, Any]) -> tuple[float, int, int]:
        ts = _safe_float(rec.get("updated_unix"), 0.0)
        is_live_active = (
            1
            if (
                live_boot_id
                and str(rec.get("worker_boot_id") or "").strip() == live_boot_id
                and str(rec.get("status") or "").strip() in ACTIVE_STATUSES
            )
            else 0
        )
        att = max(1, _safe_int(rec.get("attempt"), 1))
        return (ts, is_live_active, att)

    return max(per_group.values(), key=_cross_job_key)


def _merge_authoritative_job_into_task(
    task_data: dict[str, Any],
    authoritative_job: dict[str, Any],
    *,
    conflict_detected: bool,
    diags: list[str],
) -> dict[str, Any]:
    """Reconciles a progress snapshot against its authoritative job record (validating monster/boot/stage)."""
    if conflict_detected:
        return dict(authoritative_job)

    auth_mid = str(authoritative_job.get("monster_id") or "").strip()
    td_mid = str(task_data.get("monster_id") or "").strip()
    if auth_mid and td_mid and auth_mid != td_mid:
        diags.append(f"progress_monster_mismatch_ignored:progress={td_mid}:job={auth_mid}")
        return dict(authoritative_job)

    auth_status = str(authoritative_job.get("status") or "").strip()
    td_status = str(task_data.get("status") or "").strip()
    if auth_status in TERMINAL_STATUSES:
        # Authoritative job terminal status ALWAYS wins over lagging running/cancelling progress!
        if td_status in ACTIVE_STATUSES:
            diags.append(f"authoritative_job_terminal_precedence:{auth_status}")
        return {**task_data, **authoritative_job}

    if auth_status in ACTIVE_STATUSES:
        merged = {**authoritative_job, **task_data}
        # Never let non-authoritative progress file promote an active job to completed.
        if td_status in TERMINAL_STATUSES:
            merged["status"] = auth_status
            diags.append("job_record_owns_terminal_status")
        if auth_status == "cancelling" and merged.get("status") == "running":
            merged["status"] = "cancelling"
        # Preserve authoritative boot_id if progress omitted it.
        if authoritative_job.get("worker_boot_id") and not merged.get("worker_boot_id"):
            merged["worker_boot_id"] = authoritative_job["worker_boot_id"]
        return merged

    return {**authoritative_job, **task_data}


def resolve_progress_snapshot(
    *,
    monster_id: str | None = None,
    job_id: str | None = None,
    job_candidates: Iterable[dict[str, Any] | None] = (),
    scoped_progress_candidates: Iterable[dict[str, Any] | None] = (),
    global_progress_candidates: Iterable[dict[str, Any] | None] = (),
    train_progress_candidates: Iterable[dict[str, Any] | None] = (),
    worker_info: dict[str, Any] | None = None,
    gpu_telemetry: dict[str, Any] | None = None,
    drive_root: Path | str | None = None,
    recent_jobs: list[dict[str, Any]] | None = None,
    diagnostics: list[str] | None = None,
    warnings: list[str] | None = None,
    now_unix: float | None = None,
    stale_threshold_sec: float = 180.0,
    allow_legacy_job_precedence: bool = False,
) -> dict[str, Any]:
    """Unified, side-effect-free progress resolver shared by Worker, Notebook, and CLI (Q5)."""
    now = time.time() if now_unix is None else float(now_unix)
    refreshed_at = now_taipei_str()
    requested_mid = str(monster_id or "").strip() or None
    requested_jid = str(job_id or "").strip() or None
    diags = list(diagnostics or [])
    warns = list(warnings or [])
    winfo = dict(worker_info or {})
    gpu = dict(gpu_telemetry) if isinstance(gpu_telemetry, dict) else {"gpu": "unknown", "display": "CPU 模式"}
    drive_base = Path(drive_root) if drive_root else Path("/content/drive/MyDrive/MonsterStudio")
    all_job_candidates = list(job_candidates)

    legacy_source = False
    if winfo.get("registry_found") and not winfo.get("worker_capabilities"):
        legacy_source = True
        msg = "检测到旧版 Worker 登记信息（缺少能力声明）：不支持作业持久化与执行端确认取消，建议空闲时重跑 Cell 1 + Cell 4 升级。"
        if msg not in warns:
            warns.append(msg)

    worker_online = winfo.get("online")
    worker_state_hint = str(winfo.get("worker_state") or "").strip().upper() or None
    worker_busy_hint = winfo.get("worker_busy")
    live_boot_id = str(winfo.get("worker_boot_id") or "").strip()
    idle_timeout_sec = _safe_int(winfo.get("idle_timeout_sec"), 0)

    authoritative_job: dict[str, Any] | None = None
    task_data: dict[str, Any] = {}
    active_id: str | None = requested_mid
    conflict_detected = False

    if requested_jid:
        sel = select_authoritative_job_record(all_job_candidates, job_id=requested_jid)
        diags.extend(sel["diagnostics"])
        warns.extend(sel["warnings"])
        authoritative_job = sel["record"]
        conflict_detected = bool(sel["conflict"])

        if authoritative_job is None:
            return {
                "schema_version": PROGRESS_SCHEMA_VERSION,
                "monster_id": requested_mid or "",
                "job_id": requested_jid,
                "job_type": "",
                "stage": "unknown",
                "stage_display": "未找到对应任务",
                "stage_index": None,
                "stage_total": None,
                "stage_pct": 0.0,
                "overall_pct": 0.0,
                "status": "not_found",
                "job_status": "not_found",
                "review_status": "not_required",
                "state_classification": "no_record",
                "worker_state": worker_state_hint or ("OFFLINE" if worker_online is False else "READY"),
                "worker_busy": bool(worker_busy_hint or False),
                "worker_boot_id": live_boot_id,
                "worker_capabilities": dict(winfo.get("worker_capabilities") or {}),
                "idle_timeout_sec": idle_timeout_sec,
                "epoch": 0,
                "epochs": 0,
                "completed_batches": 0,
                "batches_per_epoch": 0,
                "eta_str": "—",
                "losses": {},
                "history": [],
                "detail": f"未在本地或 Drive 找到 job_id={requested_jid} 的持久化记录（已阻止串读其他任务）。",
                "error": None,
                "failure_code": "job_not_found",
                "interrupted": False,
                "cancel_requested": False,
                "cancel_confirmed": False,
                "cancel_note": None,
                "started_at": None,
                "finished_at": None,
                "gpu": gpu,
                "telemetry_age_sec": gpu.get("telemetry_age_sec"),
                "sync_lag_sec": None,
                "record_age_sec": None,
                "is_stale": False,
                "updated_unix": now,
                "updated_at": refreshed_at,
                "last_refreshed_unix": now,
                "last_refreshed_at": refreshed_at,
                "drive_path": str(drive_base / "monsters" / requested_mid) if requested_mid else str(drive_base),
                "recent_jobs": list(recent_jobs or []),
                "legacy_source": legacy_source,
                "warnings": [
                    *warns,
                    f"未找到 job_id={requested_jid}；若远端为旧版 Worker，重启后内存作业记录不会持久化。",
                ],
                "diagnostics": diags,
            }

        job_mid = str(authoritative_job.get("monster_id") or "").strip() or None
        if requested_mid and job_mid and job_mid != requested_mid:
            if not allow_legacy_job_precedence:
                warn_msg = (
                    f"作用域错配 (scope_mismatch)：传入角色 monster_id={requested_mid!r}，"
                    f"但 job_id={requested_jid!r} 实际归属角色 {job_mid!r}；已拒绝静默切换角色。"
                )
                warns.append(warn_msg)
                diags.append(f"scope_mismatch:requested={requested_mid}:actual={job_mid}")
                return {
                    "schema_version": PROGRESS_SCHEMA_VERSION,
                    "monster_id": requested_mid,
                    "actual_monster_id": job_mid,
                    "job_id": requested_jid,
                    "job_type": str(authoritative_job.get("job_type") or ""),
                    "stage": "scope_mismatch",
                    "stage_display": stage_display_for("scope_mismatch"),
                    "stage_index": None,
                    "stage_total": None,
                    "stage_pct": 0.0,
                    "overall_pct": 0.0,
                    "status": "scope_mismatch",
                    "job_status": "scope_mismatch",
                    "review_status": "not_required",
                    "state_classification": "scope_mismatch",
                    "worker_state": worker_state_hint or ("BUSY" if worker_busy_hint else "READY"),
                    "worker_busy": bool(worker_busy_hint or False),
                    "worker_boot_id": live_boot_id,
                    "worker_capabilities": dict(winfo.get("worker_capabilities") or {}),
                    "idle_timeout_sec": idle_timeout_sec,
                    "epoch": 0,
                    "epochs": 0,
                    "completed_batches": 0,
                    "batches_per_epoch": 0,
                    "eta_str": "—",
                    "losses": {},
                    "history": [],
                    "detail": warn_msg,
                    "error": warn_msg,
                    "failure_code": "scope_mismatch",
                    "interrupted": False,
                    "cancel_requested": False,
                    "cancel_confirmed": False,
                    "cancel_note": None,
                    "started_at": None,
                    "finished_at": None,
                    "gpu": gpu,
                    "telemetry_age_sec": gpu.get("telemetry_age_sec"),
                    "sync_lag_sec": None,
                    "record_age_sec": None,
                    "is_stale": False,
                    "updated_unix": now,
                    "updated_at": refreshed_at,
                    "last_refreshed_unix": now,
                    "last_refreshed_at": refreshed_at,
                    "drive_path": str(drive_base / "monsters" / requested_mid),
                    "recent_jobs": list(recent_jobs or []),
                    "legacy_source": legacy_source,
                    "warnings": warns,
                    "diagnostics": diags,
                }
            warns.append(
                f"兼容降级警告：job_id={requested_jid} 归属角色 {job_mid} 与传入 {requested_mid} 不同（按旧协议优先 job）。"
            )
            legacy_source = True

        active_id = job_mid or requested_mid
        task_data = dict(authoritative_job)

        if not conflict_detected and task_data.get("status") not in TERMINAL_STATUSES:
            all_prog = [*scoped_progress_candidates, *global_progress_candidates]
            scoped_prog = _select_newest_progress(
                all_prog,
                predicate=lambda d: str(d.get("job_id") or "").strip() == requested_jid,
                live_boot_id=live_boot_id,
            )
            if scoped_prog and _safe_float(scoped_prog.get("updated_unix"), 0.0) >= _safe_float(
                task_data.get("updated_unix"), 0.0
            ):
                merged_prog = dict(scoped_prog)
                prog_stage = str(merged_prog.get("stage") or "").strip()
                prog_status = str(merged_prog.get("status") or "").strip()
                if prog_status == "completed" and (
                    prog_stage == "stage3_dinov2_done"
                    or bool(merged_prog.get("training_completed"))
                    or (task_data.get("job_type") == "train_monster_probe" and prog_stage in TRAINING_STAGES)
                ):
                    merged_prog["status"] = task_data.get("status") or "running"
                    diags.append("blocked_trainer_premature_job_completed")
                task_data = _merge_authoritative_job_into_task(
                    merged_prog,
                    authoritative_job,
                    conflict_detected=False,
                    diags=diags,
                )
    elif requested_mid:
        combined_mid = [
            *(
                c
                for c in scoped_progress_candidates
                if isinstance(c, dict)
                and (not c.get("monster_id") or str(c.get("monster_id")).strip() == requested_mid)
            ),
            *(
                c
                for c in global_progress_candidates
                if isinstance(c, dict) and str(c.get("monster_id") or "").strip() == requested_mid
            ),
        ]
        task_data = _select_newest_progress(combined_mid, live_boot_id=live_boot_id)
        inferred_jid = str(task_data.get("job_id") or "").strip()
        if inferred_jid:
            sel = select_authoritative_job_record(all_job_candidates, job_id=inferred_jid)
            if sel["record"] is not None:
                authoritative_job = sel["record"]
                conflict_detected = bool(sel["conflict"])
                diags.extend(sel["diagnostics"])
                warns.extend(sel["warnings"])
                task_data = _merge_authoritative_job_into_task(
                    task_data,
                    authoritative_job,
                    conflict_detected=conflict_detected,
                    diags=diags,
                )
    else:
        task_data = _select_newest_progress(global_progress_candidates, live_boot_id=live_boot_id)
        if not task_data:
            task_data = _select_newest_progress(scoped_progress_candidates, live_boot_id=live_boot_id)
        active_id = str(task_data.get("monster_id") or "").strip() or None
        # P0 #10: Global query MUST also reconcile against authoritative job record if present!
        inferred_jid = str(task_data.get("job_id") or "").strip()
        if inferred_jid:
            sel = select_authoritative_job_record(all_job_candidates, job_id=inferred_jid)
            if sel["record"] is not None:
                authoritative_job = sel["record"]
                conflict_detected = bool(sel["conflict"])
                diags.extend(sel["diagnostics"])
                warns.extend(sel["warnings"])
                task_data = _merge_authoritative_job_into_task(
                    task_data,
                    authoritative_job,
                    conflict_detected=conflict_detected,
                    diags=diags,
                )
                if authoritative_job.get("monster_id"):
                    active_id = str(authoritative_job["monster_id"]).strip() or active_id

    if task_data and not conflict_detected:
        td_stage = str(task_data.get("stage") or "").strip()
        td_status = str(task_data.get("status") or "").strip()
        td_jtype = str(task_data.get("job_type") or "").strip()
        if (
            td_stage == "stage3_dinov2_done"
            and td_status == "completed"
            and (
                td_jtype == "train_monster_probe"
                or (authoritative_job is not None and authoritative_job.get("status") in ACTIVE_STATUSES)
            )
        ):
            task_data = {**task_data, "status": "running"}
            diags.append("blocked_trainer_premature_job_completed")

    if task_data and not conflict_detected and task_data.get("status") in ACTIVE_STATUSES:
        rec_boot_id = str(task_data.get("worker_boot_id") or "").strip()
        if live_boot_id and rec_boot_id and rec_boot_id != live_boot_id:
            task_data = {
                **task_data,
                "status": "failed",
                "interrupted": True,
                "failure_code": "worker_restarted",
                "error": "Worker 在任务执行期间重启或断连，任务未确认完成；请勿视作成功，请核实产物后决定是否重新提交。",
                "eta_str": "运行中断",
                "worker_busy": False,
                "worker_state": "READY",
            }
            diags.append("reconciled_stale_boot_active_progress")

    train_data = _select_newest_progress(
        train_progress_candidates,
        predicate=lambda d: not active_id or not d.get("monster_id") or str(d.get("monster_id")).strip() == active_id,
        live_boot_id=live_boot_id,
    )
    use_train, match_reason = training_progress_matches_task(task_data or None, train_data or None, active_id)
    if match_reason and not use_train:
        diags.append(match_reason)
    if match_reason in ("legacy_training_only", "legacy_training_without_job_id"):
        legacy_source = True
        warns.append("检测到旧版训练进度文件（缺少 job_id/schema_version），已按兼容模式安全校验。")

    if (
        task_data
        and _safe_int(task_data.get("schema_version"), 1) < PROGRESS_SCHEMA_VERSION
        and task_data.get("stage") != "idle"
    ):
        legacy_source = True
        warns.append(
            "检测到旧版任务进度格式（缺少 schema_version v2/job_id），建议在空闲时重跑 Cell 1 + Cell 4 升级 Worker。"
        )

    if task_data:
        stage = str(task_data.get("stage") or "idle")
        job_type = str(task_data.get("job_type") or "")
        status = str(
            task_data.get("status")
            or (
                "running"
                if stage
                in (
                    "training",
                    "synthesizing",
                    "exam_rendering",
                    "exam_inference",
                    "reexam_rendering",
                    "reexam_inference",
                    "reexam_baking",
                    "reexam_verifying",
                    "rigging",
                    "rigging_audit",
                    "animating",
                    "animating_packaging",
                )
                else "idle"
            )
        )
        stage_display = str(task_data.get("stage_display") or stage_display_for(stage))
        detail = str(task_data.get("detail") or "")
        stage_pct = _safe_float(
            task_data.get("stage_pct") if task_data.get("stage_pct") is not None else task_data.get("overall_pct"), 0.0
        )
        eta_str = str(task_data.get("eta_str") or "")
        epoch = _safe_int(task_data.get("epoch"), 0)
        epochs = _safe_int(task_data.get("epochs"), 0)
        completed_batches = _safe_int(task_data.get("completed_batches"), 0)
        batches_per_epoch = _safe_int(task_data.get("batches_per_epoch"), 0)
        losses = dict(task_data.get("losses") or task_data.get("batch_loss") or {})
        history = list(task_data.get("history") or [])
        updated_unix = _safe_float(task_data.get("updated_unix"), now)
        updated_at = str(task_data.get("updated_at") or refreshed_at)

        if use_train and train_data:
            epoch = _safe_int(train_data.get("epoch"), epoch)
            epochs = _safe_int(train_data.get("epochs"), epochs or 15)
            completed_batches = _safe_int(train_data.get("completed_batches"), completed_batches)
            batches_per_epoch = _safe_int(train_data.get("batches_per_epoch"), batches_per_epoch)
            losses = dict(train_data.get("losses") or train_data.get("batch_loss") or losses)
            history = list(train_data.get("history") or history)
            tr_updated = _safe_float(train_data.get("updated_unix"), 0.0)
            tr_pct = (
                train_data.get("stage_pct")
                if train_data.get("stage_pct") is not None
                else train_data.get("overall_pct")
            )
            if tr_updated >= updated_unix or _safe_float(tr_pct, 0.0) > stage_pct:
                if tr_pct is not None:
                    stage_pct = _safe_float(tr_pct, stage_pct)
                if train_data.get("stage_display"):
                    stage_display = str(train_data["stage_display"])
                if train_data.get("eta_str"):
                    eta_str = str(train_data["eta_str"])
                if tr_updated > updated_unix:
                    updated_unix = tr_updated
                    updated_at = str(train_data.get("updated_at") or updated_at)
    elif use_train and train_data:
        stage = str(train_data.get("stage") or "training")
        job_type = str(train_data.get("job_type") or "train_monster_probe")
        status = "running"
        stage_display = str(train_data.get("stage_display") or stage_display_for(stage))
        detail = str(train_data.get("detail") or "")
        stage_pct = _safe_float(
            train_data.get("stage_pct") if train_data.get("stage_pct") is not None else train_data.get("overall_pct"),
            0.0,
        )
        eta_str = str(train_data.get("eta_str") or "")
        epoch = _safe_int(train_data.get("epoch"), 0)
        epochs = _safe_int(train_data.get("epochs"), 15)
        completed_batches = _safe_int(train_data.get("completed_batches"), 0)
        batches_per_epoch = _safe_int(train_data.get("batches_per_epoch"), 0)
        losses = dict(train_data.get("losses") or train_data.get("batch_loss") or {})
        history = list(train_data.get("history") or [])
        updated_unix = _safe_float(train_data.get("updated_unix"), now)
        updated_at = str(train_data.get("updated_at") or refreshed_at)
    else:
        stage = "idle"
        job_type = ""
        status = "idle"
        stage_display = stage_display_for("idle")
        detail = (
            f"角色 {requested_mid} 暂无任务记录（已隔离其他角色进度）。"
            if requested_mid
            else "Worker 就绪，等待提交任务。"
        )
        stage_pct = 0.0
        eta_str = "等待任务"
        epoch = 0
        epochs = 0
        completed_batches = 0
        batches_per_epoch = 0
        losses = {}
        history = []
        updated_unix = now
        updated_at = refreshed_at

    if stage == "training" and not stage_pct and epochs > 0 and epoch > 0:
        stage_pct = min(
            100.0, 100.0 * (max(0, epoch - 1) + completed_batches / max(1, batches_per_epoch or 1)) / epochs
        )
    if status == "completed" and stage_pct <= 0.0:
        stage_pct = 100.0

    if not eta_str:
        if stage == "training" and completed_batches > 0:
            elapsed = _safe_float(train_data.get("epoch_elapsed_s") if train_data else 0.0, 0.0)
            if elapsed > 0:
                avg = elapsed / completed_batches
                rem = (max(1, batches_per_epoch) - completed_batches) + max(0, epochs - epoch) * max(
                    1, batches_per_epoch
                )
                eta_str = format_eta(rem * avg)
            else:
                eta_str = "计算中"
        elif status == "completed":
            eta_str = "已完成"
        elif status == "failed":
            eta_str = "运行中断" if task_data.get("interrupted") else "运行失败"
        elif status == "cancelled":
            eta_str = "已取消"
        elif status == "cancelling":
            eta_str = "取消中"
        elif status == "queued":
            eta_str = "排队中"
        elif status == "conflict_quarantined":
            eta_str = "待人工核查"
        else:
            eta_str = "等待任务"

    if not detail and stage == "training" and epochs > 0:
        detail = f"第 {epoch} / {epochs} 轮 · 本轮 {completed_batches} / {max(1, batches_per_epoch)} 批次 · 预计剩余：{eta_str}"

    worker_busy = (
        bool(worker_busy_hint)
        if worker_busy_hint is not None
        else bool(task_data.get("worker_busy", status in ACTIVE_STATUSES))
    )
    worker_state = worker_state_hint or (
        "OFFLINE"
        if worker_online is False
        else str(task_data.get("worker_state") or ("BUSY" if worker_busy else "READY"))
    )

    stage_index, stage_total = stage_position_for(job_type, stage)
    review_status = _derive_review_status(
        job_type, stage, status, task_data.get("review_status") if task_data else None
    )

    record_age_sec = round(max(0.0, now - updated_unix), 2) if (task_data or (use_train and train_data)) else None
    is_stale = bool(status in ACTIVE_STATUSES and record_age_sec is not None and record_age_sec > stale_threshold_sec)
    if conflict_detected or status == "conflict_quarantined":
        state_classification = "conflict"
    elif task_data.get("interrupted"):
        state_classification = "interrupted"
    elif worker_online is False or worker_state in ("OFFLINE", "TERMINATED"):
        state_classification = "offline" if status in ACTIVE_STATUSES or status == "idle" else "terminal"
    elif not task_data and not (use_train and train_data):
        state_classification = "no_record"
    elif is_stale:
        state_classification = "stale"
    elif status in ACTIVE_STATUSES:
        state_classification = "active"
    elif status in TERMINAL_STATUSES:
        state_classification = "terminal"
    else:
        state_classification = "idle"

    drive_synced_unix = task_data.get("drive_synced_unix") if task_data else None
    sync_lag_sec = (
        round(max(0.0, updated_unix - _safe_float(drive_synced_unix, updated_unix)), 2)
        if drive_synced_unix is not None
        else None
    )

    rounded_pct = round(stage_pct, 1)
    return {
        "schema_version": _safe_int(task_data.get("schema_version"), 1 if legacy_source else PROGRESS_SCHEMA_VERSION)
        if task_data
        else PROGRESS_SCHEMA_VERSION,
        "monster_id": active_id or "",
        "job_id": str(task_data.get("job_id") or requested_jid or ""),
        "job_type": job_type,
        "stage": stage,
        "stage_display": stage_display,
        "stage_index": stage_index,
        "stage_total": stage_total,
        "stage_pct": rounded_pct,
        "overall_pct": rounded_pct,
        "status": status,
        "job_status": status,
        "review_status": review_status,
        "state_classification": state_classification,
        "worker_state": worker_state,
        "worker_busy": bool(worker_busy),
        "worker_boot_id": live_boot_id or str(task_data.get("worker_boot_id") or ""),
        "worker_capabilities": dict(winfo.get("worker_capabilities") or {}),
        "idle_timeout_sec": idle_timeout_sec,
        "epoch": epoch,
        "epochs": epochs,
        "completed_batches": completed_batches,
        "batches_per_epoch": batches_per_epoch,
        "eta_str": eta_str,
        "losses": losses,
        "history": history,
        "detail": detail,
        "error": task_data.get("error"),
        "failure_code": task_data.get("failure_code"),
        "interrupted": bool(task_data.get("interrupted", False)),
        "cancel_requested": bool(task_data.get("cancel_requested", False)),
        "cancel_confirmed": bool(task_data.get("cancel_confirmed", False)),
        "cancel_note": task_data.get("cancel_note"),
        "started_at": task_data.get("started_at"),
        "finished_at": task_data.get("finished_at"),
        "queue_position": task_data.get("queue_position"),
        "queue_depth": task_data.get("queue_depth")
        if task_data.get("queue_depth") is not None
        else winfo.get("queue_depth"),
        "max_queue_size": task_data.get("max_queue_size")
        if task_data.get("max_queue_size") is not None
        else winfo.get("max_queue_size"),
        "queue_state": dict(winfo["queue_state"]) if isinstance(winfo.get("queue_state"), dict) else None,
        "input_fingerprint": task_data.get("input_fingerprint"),
        "payload_digest": task_data.get("payload_digest"),
        "protocol_version": task_data.get("protocol_version") or PROTOCOL_VERSION,
        "task_version": task_data.get("task_version"),
        "gpu": gpu,
        "telemetry_age_sec": gpu.get("telemetry_age_sec"),
        "sync_lag_sec": sync_lag_sec,
        "record_age_sec": record_age_sec,
        "is_stale": is_stale,
        "updated_unix": updated_unix,
        "updated_at": updated_at,
        "last_refreshed_unix": now,
        "last_refreshed_at": refreshed_at,
        "drive_path": str(drive_base / "monsters" / active_id) if active_id else str(drive_base),
        "recent_jobs": list(recent_jobs or []),
        "legacy_source": legacy_source,
        "warnings": warns,
        "diagnostics": diags,
    }


JOB_TYPE_EXECUTION_DEFAULTS: dict[str, dict[str, Any]] = {
    "rig_candidates": {
        "run_auto_audit": True,
    },
    "train_monster_probe": {
        "num_samples": 5000,
        "epochs": 15,
        "auto_shutdown_after": False,
    },
    "reexam_only": {
        "rerender_exam": False,
        "auto_shutdown_after": False,
    },
    "generate_actions_batch": {
        "actions_csv": "",
        "bake_glb_on_cloud": True,
        "auto_shutdown_after": False,
    },
    "noop": {},
}

FILE_INPUT_PAYLOAD_KEYS = frozenset(
    {
        "input_glb_file",
        "custom_blend_file",
        "rig_meta_file",
        "checkpoint_file",
        "video_file",
    }
)


def iter_valid_jsonl_records(path: Path) -> tuple[list[dict[str, Any]], bool, bool]:
    """Reads a JSONL file in binary mode line-by-line, tolerating trailing truncated JSON or UTF-8 (P1-4).

    Returns (valid_records, had_corrupt_or_truncated_line, file_existed).
    """
    try:
        raw_bytes = path.read_bytes()
    except FileNotFoundError:
        return [], False, False
    except OSError:
        return [], True, True

    records: list[dict[str, Any]] = []
    had_corrupt = False
    for raw_line in raw_bytes.splitlines():
        stripped = raw_line.strip()
        if not stripped:
            continue
        try:
            text = stripped.decode("utf-8")
            obj = json.loads(text)
        except (UnicodeDecodeError, json.JSONDecodeError, ValueError):
            had_corrupt = True
            continue
        if not isinstance(obj, dict):
            had_corrupt = True
            continue
        records.append(obj)
    return records, had_corrupt, True


def _is_sensitive_key(key: str) -> bool:
    low = str(key or "").strip().lower()
    return any(marker in low for marker in SENSITIVE_KEY_MARKERS)


def _hash_file_sha256(path: Path) -> dict[str, Any] | None:
    try:
        resolved = path.expanduser().resolve()
        if not resolved.is_file():
            return None
        st = resolved.stat()
        h = hashlib.sha256()
        with open(resolved, "rb") as fh:
            while True:
                chunk = fh.read(65536)
                if not chunk:
                    break
                h.update(chunk)
        return {
            "path": str(resolved),
            "size": int(st.st_size),
            "content_sha256": f"sha256:{h.hexdigest()}",
        }
    except OSError:
        return None


def _canonicalize_full_for_hash(value: Any) -> Any:
    """Lossless canonical representation for cryptographic fingerprinting — NEVER truncates strings or depth (P1-2)."""
    if value is None or isinstance(value, (bool, int, float)):
        return value
    if isinstance(value, str):
        return value
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {str(k): _canonicalize_full_for_hash(value[k]) for k in sorted(value.keys(), key=lambda item: str(item))}
    if isinstance(value, (list, tuple)):
        return [_canonicalize_full_for_hash(v) for v in value]
    if isinstance(value, (set, frozenset)):
        items = [_canonicalize_full_for_hash(v) for v in value]
        return sorted(items, key=lambda x: json.dumps(x, sort_keys=True, ensure_ascii=False))
    return str(value)


def sanitize_for_summary(value: Any, *, max_str: int = 512, depth: int = 0) -> Any:
    """Recursively produces a deterministic, credential-free, JSON-serializable display summary (NEVER used for hashing)."""
    if depth > 8:
        return "<max_depth>"
    if value is None or isinstance(value, (bool, int, float)):
        return value
    if isinstance(value, str):
        return value if len(value) <= max_str else (value[:max_str] + f"...[len={len(value)}]")
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        cleaned: dict[str, Any] = {}
        for k in sorted(value.keys(), key=lambda item: str(item)):
            ks = str(k)
            if _is_sensitive_key(ks):
                cleaned[ks] = "<redacted>"
            else:
                cleaned[ks] = sanitize_for_summary(value[k], max_str=max_str, depth=depth + 1)
        return cleaned
    if isinstance(value, (list, tuple)):
        return [sanitize_for_summary(v, max_str=max_str, depth=depth + 1) for v in value]
    if isinstance(value, (set, frozenset)):
        items = [sanitize_for_summary(v, max_str=max_str, depth=depth + 1) for v in value]
        return sorted(items, key=lambda x: json.dumps(x, sort_keys=True, ensure_ascii=False))
    return str(value)[:max_str]


def _normalize_job_payload_full(
    job_type: str,
    monster_id: str,
    payload: dict[str, Any] | None,
) -> tuple[dict[str, Any], dict[str, dict[str, Any]]]:
    """Lossless canonicalization applying real execution defaults and binding local file content digests (P1-2)."""
    norm_type = str(job_type or "").strip()
    raw = dict(payload or {})
    defaults = JOB_TYPE_EXECUTION_DEFAULTS.get(norm_type, {})
    semantic: dict[str, Any] = dict(defaults)

    for k, v in raw.items():
        ks = str(k).strip()
        if not ks or ks in TRANSIENT_PAYLOAD_KEYS:
            continue
        if v is None:
            continue
        semantic[ks] = v

    # Apply canonical type coercion matching real Worker execution semantics.
    if norm_type == "rig_candidates":
        semantic["run_auto_audit"] = bool(semantic.get("run_auto_audit", True))
        if "input_glb_file" in semantic:
            semantic["input_glb_file"] = str(semantic["input_glb_file"]).strip()
    elif norm_type == "train_monster_probe":
        semantic["num_samples"] = _safe_int(semantic.get("num_samples", 5000), 5000)
        semantic["epochs"] = _safe_int(semantic.get("epochs", 15), 15)
        semantic["auto_shutdown_after"] = bool(semantic.get("auto_shutdown_after", False))
        if "custom_blend_file" in semantic:
            semantic["custom_blend_file"] = str(semantic["custom_blend_file"]).strip()
        if "custom_meta_json" in semantic and isinstance(semantic["custom_meta_json"], str):
            raw_meta = semantic["custom_meta_json"].strip()
            try:
                parsed_meta = json.loads(raw_meta)
                semantic["custom_meta_json"] = _canonicalize_full_for_hash(parsed_meta)
            except Exception:
                semantic["custom_meta_json"] = raw_meta
    elif norm_type == "reexam_only":
        semantic["rerender_exam"] = bool(semantic.get("rerender_exam", False))
        semantic["auto_shutdown_after"] = bool(semantic.get("auto_shutdown_after", False))
    elif norm_type == "generate_actions_batch":
        parts = [p.strip() for p in str(semantic.get("actions_csv", "")).split(",") if p.strip()]
        semantic["actions_csv"] = ",".join(parts)
        semantic["bake_glb_on_cloud"] = bool(semantic.get("bake_glb_on_cloud", True))
        semantic["auto_shutdown_after"] = bool(semantic.get("auto_shutdown_after", False))

    # Bind content SHA-256 for any existing local file inputs so same-path content edits produce a new fingerprint.
    file_digests: dict[str, dict[str, Any]] = {}
    for ks, val in list(semantic.items()):
        if isinstance(val, (str, Path)) and (
            ks in FILE_INPUT_PAYLOAD_KEYS or ks.endswith("_file") or ks.endswith("_path")
        ):
            val_str = str(val).strip()
            if val_str:
                p_cand = Path(val_str)
                finfo = _hash_file_sha256(p_cand)
                if finfo is not None:
                    semantic[ks] = finfo["path"]
                    file_digests[ks] = finfo
                else:
                    semantic[ks] = val_str

    return _canonicalize_full_for_hash(semantic), file_digests


def normalize_job_payload(
    job_type: str,
    monster_id: str,
    payload: dict[str, Any] | None,
) -> dict[str, Any]:
    """Returns a sanitized, display-safe normalized parameter summary (NEVER hashed directly for fingerprints)."""
    full_norm, _ = _normalize_job_payload_full(job_type, monster_id, payload)
    return sanitize_for_summary(full_norm)


def compute_job_fingerprint(
    job_type: str,
    monster_id: str,
    payload: dict[str, Any] | None,
    *,
    protocol_version: int = PROTOCOL_VERSION,
    task_version: str = JOB_TASK_VERSION,
    explicit_input_fingerprint: str | None = None,
) -> dict[str, Any]:
    """Computes lossless deterministic payload_digest & input_fingerprint with execution defaults & file digests (P1-2)."""
    norm_type = str(job_type or "").strip()
    norm_mid = str(monster_id or "").strip()
    full_params, file_digests = _normalize_job_payload_full(norm_type, norm_mid, payload)
    display_summary = sanitize_for_summary(full_params)

    canonical_payload_json = json.dumps(
        {
            "job_type": norm_type,
            "monster_id": norm_mid,
            "params": full_params,
            "file_digests": file_digests,
        },
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
    )
    payload_digest = "sha256:" + hashlib.sha256(canonical_payload_json.encode("utf-8")).hexdigest()

    explicit_fp = str(
        explicit_input_fingerprint or (payload.get("input_fingerprint") if isinstance(payload, dict) else "") or ""
    ).strip()
    fp_envelope = json.dumps(
        {
            "protocol_version": int(protocol_version),
            "task_version": str(task_version),
            "job_type": norm_type,
            "monster_id": norm_mid,
            "payload_digest": payload_digest,
            "file_digests": file_digests,
            "explicit_input_fingerprint": explicit_fp or None,
        },
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
    )
    input_fingerprint = "sha256:" + hashlib.sha256(fp_envelope.encode("utf-8")).hexdigest()
    return {
        "normalized_params": display_summary,
        "payload_digest": payload_digest,
        "input_fingerprint": input_fingerprint,
        "file_digests": file_digests,
        "protocol_version": int(protocol_version),
        "task_version": str(task_version),
    }


def check_idempotency_fingerprint_match(
    existing_rec: dict[str, Any],
    requested_fp: dict[str, Any],
) -> tuple[bool, str | None]:
    """Verifies whether a duplicate idempotency submission carries identical normalized parameters & fingerprint."""
    ex_fp = str(existing_rec.get("input_fingerprint") or "").strip()
    ex_digest = str(existing_rec.get("payload_digest") or "").strip()
    req_fp = str(requested_fp.get("input_fingerprint") or "").strip()
    req_digest = str(requested_fp.get("payload_digest") or "").strip()

    if ex_fp:
        if ex_fp != req_fp:
            return False, "input_fingerprint_mismatch"
        if ex_digest and req_digest and ex_digest != req_digest:
            return False, "payload_digest_mismatch"
        ex_proto = existing_rec.get("protocol_version")
        req_proto = requested_fp.get("protocol_version")
        if ex_proto is not None and req_proto is not None and int(ex_proto) != int(req_proto):
            return False, "protocol_version_mismatch"
        ex_tv = str(existing_rec.get("task_version") or "").strip()
        req_tv = str(requested_fp.get("task_version") or "").strip()
        if ex_tv and req_tv and ex_tv != req_tv:
            return False, "task_version_mismatch"
        return True, None

    if isinstance(existing_rec.get("payload"), dict):
        derived = compute_job_fingerprint(
            str(existing_rec.get("job_type") or ""),
            str(existing_rec.get("monster_id") or ""),
            existing_rec["payload"],
            protocol_version=_safe_int(existing_rec.get("protocol_version"), PROTOCOL_VERSION),
            task_version=str(existing_rec.get("task_version") or JOB_TASK_VERSION),
        )
        if derived["input_fingerprint"] != req_fp or derived["payload_digest"] != req_digest:
            return False, "derived_payload_fingerprint_mismatch"
        return True, None

    # Truly legacy pre-A5 record missing both input_fingerprint and payload:
    # allow backward-compatible dedupe ONLY when requested params equal default params for that job_type.
    jtype = str(existing_rec.get("job_type") or "").strip()
    mid = str(existing_rec.get("monster_id") or "").strip()
    default_fp = compute_job_fingerprint(jtype, mid, {})
    if req_fp == default_fp["input_fingerprint"]:
        return True, "legacy_record_without_fingerprint"
    return False, "legacy_record_missing_fingerprint"
