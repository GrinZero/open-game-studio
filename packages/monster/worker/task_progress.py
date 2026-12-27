"""Task and training progress helpers using only the Python standard library."""
from __future__ import annotations

import json
import os
import threading
from datetime import datetime
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

PROGRESS_SCHEMA_VERSION = 2

TERMINAL_STATUSES = frozenset({"completed", "failed", "cancelled"})
ACTIVE_STATUSES = frozenset({"queued", "running", "cancelling"})
TRAINING_STAGES = frozenset({"training", "stage3_dinov2_done"})

STAGE_DISPLAY_MAP: dict[str, str] = {
    "queued": "已入队（等待执行）",
    "synthesizing": "合成训练图",
    "training": "训练 DINOv2 姿态头",
    "stage3_dinov2_done": "DINOv2 姿态头训练完成",
    "exam_rendering": "视频考试渲染",
    "exam_inference": "已有视频考试推理",
    "reexam_rendering": "复考视频重新渲染",
    "reexam_inference": "快速复考推理",
    "reexam_baking": "复考 IK 烘焙",
    "reexam_verifying": "复考 GLB 回读校验",
    "awaiting_exam_review": "考试完成，等待 G3 审阅",
    "awaiting_reexam_review": "复考完成，等待 G3 审阅",
    "rigging": "候选骨骼生成",
    "rigging_audit": "候选骨骼几何审计",
    "stage1_completed": "候选骨骼生成完成",
    "animating": "MiniMax H3 动作生成",
    "animating_packaging": "动作产物打包",
    "animating_completed": "动作生成与烘焙完成",
    "noop": "连通性测试 (noop)",
    "idle": "就绪（等待任务）",
}


def now_taipei_str() -> str:
    return datetime.now(ZoneInfo("Asia/Taipei")).strftime("%Y-%m-%d %H:%M:%S")


def now_taipei_iso() -> str:
    return datetime.now(ZoneInfo("Asia/Taipei")).isoformat()


def stage_display_for(stage: str) -> str:
    return STAGE_DISPLAY_MAP.get(stage, stage or "就绪（等待任务）")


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


def atomic_write_json(target: Path, data: dict[str, Any]) -> bool:
    try:
        target.parent.mkdir(parents=True, exist_ok=True)
        tmp = target.with_name(f".{target.name}.{os.getpid()}.{threading.get_ident()}.tmp")
        tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
        tmp.replace(target)
        return True
    except Exception:
        return False


def write_progress_files(targets: list[Path], data: dict[str, Any]) -> None:
    for target in targets:
        atomic_write_json(target, data)


def read_json_with_diagnostics(path: Path) -> tuple[dict[str, Any] | None, str | None]:
    if not path.is_file():
        return None, None
    try:
        raw = path.read_text(encoding="utf-8")
    except Exception as exc:
        return None, f"读取 {path.name} 失败: {type(exc).__name__}: {exc}"
    try:
        data = json.loads(raw)
    except Exception as exc:
        return None, f"解析 {path.name} JSON 失败: {type(exc).__name__}: {exc}"
    if not isinstance(data, dict):
        return None, f"{path.name} 内容格式异常: 期望 JSON 对象"
    return data, None


def training_progress_matches_task(
    task_data: dict[str, Any] | None,
    train_data: dict[str, Any] | None,
    monster_id: str | None = None,
) -> tuple[bool, str | None]:
    """Validates whether `training_progress.json` belongs to the active task & stage.

    Prevents stale 100% completed training telemetry from hijacking exam, re-exam,
    rigging, animation, failed, cancelled, or another character's task progress.
    """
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
    if task_status in ("failed", "cancelled", "cancelling"):
        return False, f"task_status_precedence:{task_status}"

    task_job_id = str(task_data.get("job_id") or "").strip()
    train_job_id = str(train_data.get("job_id") or "").strip()
    if task_job_id:
        if train_job_id:
            if train_job_id != task_job_id:
                return False, "training_job_id_mismatch"
            return True, None
        # Legacy trainer output without job_id: only accept if written at/after task start.
        task_started = float(task_data.get("stage_started_unix") or task_data.get("started_unix") or task_data.get("updated_unix") or 0.0)
        train_updated = float(train_data.get("updated_unix") or 0.0)
        if task_started > 0.0 and train_updated + 1.0 < task_started:
            return False, "stale_legacy_training_progress"
        return True, "legacy_training_without_job_id"

    # Both are legacy without job_id: guard against stale completed training when task is newly running.
    if task_status == "running" and bool(train_data.get("training_completed")):
        task_updated = float(task_data.get("updated_unix") or 0.0)
        train_updated = float(train_data.get("updated_unix") or 0.0)
        if train_updated <= task_updated:
            return False, "stale_completed_training_progress"
    return True, None
