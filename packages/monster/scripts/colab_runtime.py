"""Colab lifecycle entry points. Heavy dependencies are imported only by setup/launch."""
from __future__ import annotations

import html
import importlib
import importlib.util
import json
import os
import subprocess
import sys
import threading
import time
from datetime import datetime
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parents[1]
WORKER_MODULES = (
    "studio_camera", "skeleton_postprocess", "reprojection_solver", "reading_pipeline", "reader_v3", "video2rig_pipeline", "video2rig_blender", "v3_verification", "rig_pose", "pose_sampling_v3", "video_timing", "strip_renderer", "blender_runtime", "bone_taxonomy",
    "pose_finetuning", "pose_features", "pose_visibility", "dinov2_pose_trainer", "pipeline_runner",
    "studio_bpy_worker", "runtime_metadata", "task_progress", "colab_g4_worker_server",
)


def _load_task_progress_module() -> Any:
    mod = sys.modules.get("task_progress")
    if mod is not None and hasattr(mod, "training_progress_matches_task"):
        return mod
    tp_path = ROOT / "worker" / "task_progress.py"
    spec = importlib.util.spec_from_file_location("monster_task_progress_shared", tp_path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Unable to load {tp_path}")
    loaded = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(loaded)
    return loaded


def stop_previous_worker():
    old = sys.modules.get("colab_g4_worker_server")
    if old is None:
        return
    if old.GUARD.busy:
        raise RuntimeError("Worker 正在执行任务，请任务完成后再切换版本或重载。")
    if getattr(old, "APP", None) is None:
        raise RuntimeError("旧 Worker 未提供可关闭的 APP；请先停止旧服务再切换版本。")
    old.GUARD.stopped = True
    old.APP.close()


def configure(*, depth_visibility=True, dense_surface=False, mocap_priors=False, enable_2k=False, enable_3view=False, profile="full", cache_models=True,
              training_mode="partial", unfreeze_last_blocks=8, backbone_lr=1e-4,
              idle_timeout=0,
              drive_root="/content/drive/MyDrive/MonsterStudio",
              work_root="/content/monster-studio"):
    if profile not in {"int8", "full"}:
        raise ValueError("H3 profile must be int8 or full")
    sys.path.insert(0, str(ROOT / "worker"))
    from pose_finetuning import TrainingConfig
    training = TrainingConfig(mode=training_mode, unfreeze_last_blocks=unfreeze_last_blocks, backbone_lr=backbone_lr)
    stop_previous_worker()
    for name in WORKER_MODULES:
        sys.modules.pop(name, None)
    importlib.invalidate_caches()
    for name, value in {
        "MONSTER_TRAIN_MODE": training.mode,
        "MONSTER_TRAIN_UNFREEZE_LAST_BLOCKS": str(training.unfreeze_last_blocks),
        "MONSTER_TRAIN_BACKBONE_LR": str(training.backbone_lr),
        "MONSTER_DRIVE_ROOT": drive_root,
        "MONSTER_WORK_ROOT": work_root,
        "MONSTER_ENABLE_DEPTH_VISIBILITY": "1" if depth_visibility else "0",
        "MONSTER_ENABLE_DENSE_SURFACE": "1" if dense_surface else "0",
        "MONSTER_ENABLE_2K": "1" if enable_2k else "0",
        "MONSTER_ENABLE_3VIEW": "1" if enable_3view else "0",
        "MONSTER_CACHE_MODELS_ON_DRIVE": "1" if cache_models else "0",
        "H3_PROFILE": profile,
        "MONSTER_IDLE_TIMEOUT": str(int(idle_timeout)),
        "SKINTOKENS_ROOT": "/content/skintokens-service",
        "SKINTOKENS_CACHE": "/content/drive/MyDrive/SkinTokens/cache",
        "SKINTOKENS_ARCHIVE": "/content/drive/MyDrive/SkinTokens/results",
    }.items():
        os.environ[name] = str(value)
    for directory in (drive_root, work_root, os.environ["SKINTOKENS_CACHE"],
                      os.environ["SKINTOKENS_ARCHIVE"]):
        Path(directory).mkdir(parents=True, exist_ok=True)
    sys.path.insert(0, str(ROOT / "worker"))
    from runtime_metadata import runtime_metadata
    print(json.dumps(runtime_metadata(), ensure_ascii=False))
    print("代码从版本目录加载；Drive 中原有模型、训练结果及 src 备份均保留。")


def setup_skintokens():
    stop_previous_worker()
    spec = json.loads((ROOT / "contracts/blender-runtime.json").read_text())
    runtime = Path(os.environ["SKINTOKENS_ROOT"])
    ready = runtime / "ready.json"
    saved = json.loads(ready.read_text()) if ready.is_file() else {}
    if saved.get("bpy") != spec["skintokens_bpy_version"]:
        subprocess.run(["bash", str(ROOT / "scripts/bootstrap-skintokens.sh")], env=os.environ.copy(), check=True)
    else:
        print("SkinTokens 环境版本匹配，复用已有模型与依赖。")
    # Rendering uses the current Python 3.13 bpy, independent of SkinTokens.
    subprocess.run(["bash", str(ROOT / "scripts/bootstrap-blender.sh")], env=os.environ.copy(), check=True)


def setup_comfy():
    subprocess.run([sys.executable, str(ROOT / "scripts/setup-comfy.py")],
                   env=os.environ.copy(), check=True)


def launch_worker(port=7865):
    stop_previous_worker()
    for name in WORKER_MODULES:
        sys.modules.pop(name, None)
    importlib.invalidate_caches()
    from colab_g4_worker_server import REGISTRY_PATH, launch_headless_worker
    launch_headless_worker(port=port)
    registry_file = Path(REGISTRY_PATH)
    if registry_file.is_file():
        info = json.loads(registry_file.read_text(encoding="utf-8"))
        pairing = json.dumps({
            "url": info["url"],
            "username": info["username"],
            "token": info["token"],
            "protocol_version": info.get("protocol_version"),
        }, ensure_ascii=False, separators=(",", ":"))
        print(
            "[本机配对] 若本机已挂载 Google Drive 桌面版可直接使用；否则可在本机执行：\n"
            f"npm run monster:call -- connect '{pairing}'",
            flush=True,
        )


def shutdown():
    from colab_g4_worker_server import GUARD
    return GUARD.hard_unassign_colab(reason="notebook_manual_stop_button")


_monster_progress_stop: threading.Event | None = None


def _read_json_safe(path: Path) -> dict[str, Any]:
    tp = _load_task_progress_module()
    data, _ = tp.read_json_with_diagnostics(path)
    return data or {}


def _read_newest_json(
    paths: list[Path],
    diagnostics: list[str],
    *,
    predicate: Any | None = None,
) -> dict[str, Any]:
    tp = _load_task_progress_module()
    best: dict[str, Any] = {}
    best_ts = -1.0
    for p in paths:
        data, err = tp.read_json_with_diagnostics(p)
        if err:
            diagnostics.append(err)
            continue
        if not data:
            continue
        if predicate is not None and not predicate(data):
            continue
        ts = float(data.get("updated_unix") or p.stat().st_mtime)
        if ts >= best_ts:
            best = data
            best_ts = ts
    return best


def _query_live_gpu_telemetry() -> dict[str, Any]:
    name = "unknown"
    used = 0.0
    total = 0.0
    util = 0.0
    try:
        import torch
        if torch.cuda.is_available():
            name = torch.cuda.get_device_name(0)
            used = round(torch.cuda.memory_allocated(0) / (1024 ** 2), 1)
            total = round(torch.cuda.get_device_properties(0).total_memory / (1024 ** 2), 1)
    except Exception:
        pass
    try:
        raw = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name,utilization.gpu,memory.used,memory.total", "--format=csv,noheader,nounits"],
            text=True,
            timeout=1,
        ).strip()
        parts = [p.strip() for p in raw.split(",")]
        if len(parts) >= 4:
            name = parts[0]
            util = float(parts[1])
            used = float(parts[2])
            total = float(parts[3])
    except Exception:
        pass
    display = (
        f"{name} · 显存: {used:.0f} / {total:.0f} MiB · 利用率: {util:.0f}%"
        if total > 0
        else (f"{name} (CPU)" if name != "unknown" else "CPU 模式")
    )
    return {
        "name": name,
        "vram_used_mib": used,
        "vram_total_mib": total,
        "gpu_util_pct": util,
        "display": display,
    }


def _inspect_worker_runtime(drive_root: Path) -> dict[str, Any]:
    info: dict[str, Any] = {
        "worker_state": None,
        "worker_busy": None,
        "worker_boot_id": "",
        "worker_capabilities": {},
        "idle_timeout_sec": int(os.environ.get("MONSTER_IDLE_TIMEOUT", "0") or 0),
        "registry_found": False,
    }
    live_server = sys.modules.get("colab_g4_worker_server")
    if live_server is not None and hasattr(live_server, "GUARD"):
        guard = live_server.GUARD
        info["worker_busy"] = bool(getattr(guard, "busy", False))
        info["worker_state"] = "BUSY" if info["worker_busy"] else "READY"
        info["worker_boot_id"] = str(getattr(live_server, "WORKER_BOOT_ID", "") or "")
        info["worker_capabilities"] = dict(getattr(live_server, "WORKER_CAPABILITIES", {}) or {})
        info["idle_timeout_sec"] = int(getattr(guard, "idle_timeout_sec", info["idle_timeout_sec"]))
        return info

    reg_path = drive_root / "runtime" / "endpoint_registry.json"
    reg = _read_json_safe(reg_path)
    if reg:
        info["registry_found"] = True
        info["worker_boot_id"] = str(reg.get("worker_boot_id") or "")
        info["worker_capabilities"] = dict(reg.get("worker_capabilities") or {})
        if "idle_timeout_sec" in reg:
            try:
                info["idle_timeout_sec"] = int(reg["idle_timeout_sec"])
            except Exception:
                pass
        reg_status = str(reg.get("status") or "").upper()
        if reg_status == "TERMINATED":
            info["worker_state"] = "TERMINATED"
            info["worker_busy"] = False
    return info


def get_progress_data(monster_id: str | None = None, job_id: str | None = None) -> dict[str, Any]:
    tp = _load_task_progress_module()
    drive_root = Path(os.environ.get("MONSTER_DRIVE_ROOT", "/content/drive/MyDrive/MonsterStudio"))
    work_root = Path(os.environ.get("MONSTER_WORK_ROOT", "/content/monster-studio"))

    requested_mid = str(monster_id or "").strip() or None
    requested_jid = str(job_id or "").strip() or None
    diagnostics: list[str] = []
    warnings: list[str] = []
    legacy_source = False

    worker_info = _inspect_worker_runtime(drive_root)
    if worker_info.get("registry_found") and not worker_info.get("worker_capabilities"):
        legacy_source = True
        warnings.append(
            "检测到旧版 Worker 登记信息（缺少能力声明）：不支持作业持久化与执行端确认取消，建议空闲时重跑 Cell 1 + Cell 4 升级。"
        )

    task_data: dict[str, Any] = {}
    train_data: dict[str, Any] = {}
    active_id: str | None = requested_mid

    if requested_jid:
        safe_jid = Path(requested_jid).name
        job_data = _read_newest_json(
            [
                work_root / "runtime" / "jobs" / f"{safe_jid}.json",
                drive_root / "runtime" / "jobs" / f"{safe_jid}.json",
            ],
            diagnostics,
            predicate=lambda d: str(d.get("job_id") or "").strip() == requested_jid,
        )
        if not job_data:
            gpu_telemetry = _query_live_gpu_telemetry()
            return {
                "schema_version": tp.PROGRESS_SCHEMA_VERSION,
                "monster_id": requested_mid or "",
                "job_id": requested_jid,
                "job_type": "",
                "stage": "unknown",
                "stage_display": "未找到对应任务",
                "status": "not_found",
                "worker_state": worker_info.get("worker_state") or "READY",
                "worker_busy": bool(worker_info.get("worker_busy") or False),
                "idle_timeout_sec": worker_info["idle_timeout_sec"],
                "epoch": 0,
                "epochs": 0,
                "completed_batches": 0,
                "batches_per_epoch": 0,
                "overall_pct": 0.0,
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
                "gpu": gpu_telemetry,
                "updated_unix": time.time(),
                "updated_at": tp.now_taipei_str(),
                "drive_path": str(drive_root / "monsters" / requested_mid) if requested_mid else str(drive_root),
                "legacy_source": legacy_source,
                "warnings": [*warnings, f"未找到 job_id={requested_jid}；若远端为旧版 Worker，重启后内存作业记录不会持久化。"],
                "diagnostics": diagnostics,
            }
        task_data = dict(job_data)
        active_id = str(job_data.get("monster_id") or requested_mid or "").strip() or None
        if requested_mid and active_id and active_id != requested_mid:
            warnings.append(f"注意：job_id={requested_jid} 归属角色为 {active_id}，与传入的 {requested_mid} 不同。")
        # Merge fresher task_progress.json ONLY when the authoritative job is NOT already terminal.
        if task_data.get("status") not in tp.TERMINAL_STATUSES:
            scoped_paths = [
                work_root / "runtime" / "current_task_progress.json",
                drive_root / "runtime" / "current_task_progress.json",
            ]
            if active_id:
                scoped_paths.extend([
                    work_root / "work" / active_id / "task_progress.json",
                    drive_root / "monsters" / active_id / "task_progress.json",
                ])
            scoped_prog = _read_newest_json(
                scoped_paths,
                diagnostics,
                predicate=lambda d: str(d.get("job_id") or "").strip() == requested_jid,
            )
            if scoped_prog and float(scoped_prog.get("updated_unix") or 0.0) >= float(task_data.get("updated_unix") or 0.0):
                task_data = {**task_data, **scoped_prog}
    elif requested_mid:
        # Strict character scoping: NEVER read another character's global current_task_progress.json!
        per_monster_task = _read_newest_json(
            [
                work_root / "work" / requested_mid / "task_progress.json",
                drive_root / "monsters" / requested_mid / "task_progress.json",
            ],
            diagnostics,
            predicate=lambda d: not d.get("monster_id") or str(d.get("monster_id")).strip() == requested_mid,
        )
        matching_global = _read_newest_json(
            [
                work_root / "runtime" / "current_task_progress.json",
                drive_root / "runtime" / "current_task_progress.json",
            ],
            diagnostics,
            predicate=lambda d: str(d.get("monster_id") or "").strip() == requested_mid,
        )
        if per_monster_task and matching_global:
            task_data = (
                matching_global
                if float(matching_global.get("updated_unix") or 0.0) >= float(per_monster_task.get("updated_unix") or 0.0)
                else per_monster_task
            )
        else:
            task_data = matching_global or per_monster_task
    else:
        task_data = _read_newest_json(
            [
                work_root / "runtime" / "current_task_progress.json",
                drive_root / "runtime" / "current_task_progress.json",
            ],
            diagnostics,
        )
        active_id = str(task_data.get("monster_id") or "").strip() or None
        if not task_data:
            # Fallback only when no global progress file exists at all: pick newest progress file by content timestamp.
            candidate_files: list[Path] = []
            for parent in (work_root / "work", drive_root / "monsters"):
                if parent.is_dir():
                    for sub in parent.iterdir():
                        if not sub.is_dir():
                            continue
                        for fname in ("task_progress.json", "training_progress.json"):
                            fp = sub / fname
                            if fp.is_file():
                                candidate_files.append(fp)
            best_file_ts = -1.0
            best_mid: str | None = None
            best_task: dict[str, Any] = {}
            for fp in candidate_files:
                cand, err = tp.read_json_with_diagnostics(fp)
                if err:
                    diagnostics.append(err)
                    continue
                if not cand:
                    continue
                ts = float(cand.get("updated_unix") or fp.stat().st_mtime)
                if ts >= best_file_ts:
                    best_file_ts = ts
                    best_mid = str(cand.get("monster_id") or fp.parent.name).strip()
                    if fp.name == "task_progress.json":
                        best_task = cand
                    else:
                        best_task = {}
            if best_mid:
                active_id = best_mid
                task_data = best_task

    # If a live/registered worker has a newer boot ID than an active task record, mark interrupted.
    live_boot_id = worker_info.get("worker_boot_id") or ""
    if task_data and task_data.get("status") in tp.ACTIVE_STATUSES:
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
            diagnostics.append("reconciled_stale_boot_active_progress")

    if active_id:
        train_data = _read_newest_json(
            [
                work_root / "work" / active_id / "training_progress.json",
                drive_root / "monsters" / active_id / "training_progress.json",
            ],
            diagnostics,
            predicate=lambda d: not d.get("monster_id") or str(d.get("monster_id")).strip() == active_id,
        )

    use_train, match_reason = tp.training_progress_matches_task(task_data or None, train_data or None, active_id)
    if match_reason and not use_train:
        diagnostics.append(match_reason)
    if match_reason in ("legacy_training_only", "legacy_training_without_job_id"):
        legacy_source = True
        warnings.append("检测到旧版训练进度文件（缺少 job_id/schema_version），已按兼容模式安全校验。")

    if task_data and int(task_data.get("schema_version") or 1) < tp.PROGRESS_SCHEMA_VERSION and task_data.get("stage") != "idle":
        legacy_source = True
        warnings.append("检测到旧版任务进度格式（缺少 schema_version v2/job_id），建议在空闲时重跑 Cell 1 + Cell 4 升级 Worker。")

    # Build normalized view strictly from validated sources (never letting stale train_data hijack non-training stages).
    if task_data:
        stage = str(task_data.get("stage") or "idle")
        status = str(task_data.get("status") or (
            "running" if stage in ("training", "synthesizing", "exam_rendering", "exam_inference", "reexam_rendering", "reexam_inference", "reexam_baking", "reexam_verifying", "rigging", "rigging_audit", "animating", "animating_packaging") else "idle"
        ))
        stage_display = str(task_data.get("stage_display") or tp.stage_display_for(stage))
        detail = str(task_data.get("detail") or "")
        overall_pct = float(task_data.get("overall_pct") or 0.0)
        eta_str = str(task_data.get("eta_str") or "")
        epoch = int(task_data.get("epoch") or 0)
        epochs = int(task_data.get("epochs") or 0)
        completed_batches = int(task_data.get("completed_batches") or 0)
        batches_per_epoch = int(task_data.get("batches_per_epoch") or 0)
        losses = dict(task_data.get("losses") or task_data.get("batch_loss") or {})
        history = list(task_data.get("history") or [])
        updated_unix = float(task_data.get("updated_unix") or time.time())
        updated_at = str(task_data.get("updated_at") or tp.now_taipei_str())

        if use_train and train_data:
            epoch = int(train_data.get("epoch") or epoch)
            epochs = int(train_data.get("epochs") or epochs or 15)
            completed_batches = int(train_data.get("completed_batches") or completed_batches)
            batches_per_epoch = int(train_data.get("batches_per_epoch") or batches_per_epoch)
            losses = dict(train_data.get("losses") or train_data.get("batch_loss") or losses)
            history = list(train_data.get("history") or history)
            tr_updated = float(train_data.get("updated_unix") or 0.0)
            if tr_updated >= updated_unix or float(train_data.get("overall_pct") or 0.0) > overall_pct:
                if train_data.get("overall_pct") is not None:
                    overall_pct = float(train_data.get("overall_pct"))
                if train_data.get("stage_display"):
                    stage_display = str(train_data["stage_display"])
                if train_data.get("eta_str"):
                    eta_str = str(train_data["eta_str"])
                if tr_updated > updated_unix:
                    updated_unix = tr_updated
                    updated_at = str(train_data.get("updated_at") or updated_at)
    elif use_train and train_data:
        stage = str(train_data.get("stage") or "training")
        status = str(train_data.get("status") or ("completed" if train_data.get("training_completed") else "running"))
        stage_display = str(train_data.get("stage_display") or tp.stage_display_for(stage))
        detail = str(train_data.get("detail") or "")
        overall_pct = float(train_data.get("overall_pct") or 0.0)
        eta_str = str(train_data.get("eta_str") or "")
        epoch = int(train_data.get("epoch") or 0)
        epochs = int(train_data.get("epochs") or 15)
        completed_batches = int(train_data.get("completed_batches") or 0)
        batches_per_epoch = int(train_data.get("batches_per_epoch") or 0)
        losses = dict(train_data.get("losses") or train_data.get("batch_loss") or {})
        history = list(train_data.get("history") or [])
        updated_unix = float(train_data.get("updated_unix") or time.time())
        updated_at = str(train_data.get("updated_at") or tp.now_taipei_str())
    else:
        stage = "idle"
        status = "idle"
        stage_display = tp.stage_display_for("idle")
        detail = (
            f"角色 {requested_mid} 暂无任务记录（已隔离其他角色进度）。"
            if requested_mid
            else "Worker 就绪，等待提交任务。"
        )
        overall_pct = 0.0
        eta_str = "等待任务"
        epoch = 0
        epochs = 0
        completed_batches = 0
        batches_per_epoch = 0
        losses = {}
        history = []
        updated_unix = time.time()
        updated_at = tp.now_taipei_str()

    if stage == "training" and not overall_pct and epochs > 0 and epoch > 0:
        overall_pct = min(100.0, 100.0 * (max(0, epoch - 1) + completed_batches / max(1, batches_per_epoch or 1)) / epochs)
    if status == "completed" and overall_pct <= 0.0:
        overall_pct = 100.0

    if not eta_str:
        if stage == "training" and completed_batches > 0:
            elapsed = float(train_data.get("epoch_elapsed_s") or 0)
            if elapsed > 0:
                avg = elapsed / completed_batches
                rem = (max(1, batches_per_epoch) - completed_batches) + max(0, epochs - epoch) * max(1, batches_per_epoch)
                eta_str = tp.format_eta(rem * avg)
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
        else:
            eta_str = "等待任务"

    if not detail and stage == "training" and epochs > 0:
        detail = f"第 {epoch} / {epochs} 轮 · 本轮 {completed_batches} / {max(1, batches_per_epoch)} 批次 · 预计剩余：{eta_str}"

    worker_busy = (
        worker_info["worker_busy"]
        if worker_info["worker_busy"] is not None
        else bool(task_data.get("worker_busy", status in tp.ACTIVE_STATUSES))
    )
    worker_state = (
        worker_info["worker_state"]
        or str(task_data.get("worker_state") or ("BUSY" if worker_busy else "READY"))
    )

    gpu_telemetry = _query_live_gpu_telemetry()
    return {
        "schema_version": int(task_data.get("schema_version") or (1 if legacy_source else tp.PROGRESS_SCHEMA_VERSION)),
        "monster_id": active_id or "",
        "job_id": str(task_data.get("job_id") or requested_jid or ""),
        "job_type": str(task_data.get("job_type") or ""),
        "stage": stage,
        "stage_display": stage_display,
        "status": status,
        "worker_state": worker_state,
        "worker_busy": bool(worker_busy),
        "idle_timeout_sec": worker_info["idle_timeout_sec"],
        "epoch": epoch,
        "epochs": epochs,
        "completed_batches": completed_batches,
        "batches_per_epoch": batches_per_epoch,
        "overall_pct": round(overall_pct, 1),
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
        "gpu": gpu_telemetry,
        "updated_unix": updated_unix,
        "updated_at": updated_at,
        "drive_path": str(drive_root / "monsters" / active_id) if active_id else str(drive_root),
        "legacy_source": legacy_source,
        "warnings": warnings,
        "diagnostics": diagnostics,
    }


def render_progress_html(
    data: dict[str, Any] | None = None,
    monster_id: str | None = None,
    job_id: str | None = None,
    *,
    refresh_state: dict[str, Any] | None = None,
    mock_banner: str | None = None,
) -> str:
    if data is None:
        data = get_progress_data(monster_id=monster_id, job_id=job_id)

    stage = str(data.get("stage", "idle"))
    stage_display = str(data.get("stage_display", "就绪"))
    status = str(data.get("status", "idle"))
    interrupted = bool(data.get("interrupted", False))
    worker_state = str(data.get("worker_state") or ("BUSY" if status in ("running", "cancelling") else "READY"))
    idle_timeout_sec = int(data.get("idle_timeout_sec", 0) or 0)
    detail = str(data.get("detail", ""))
    pct = float(data.get("overall_pct", 0.0) or 0.0)
    eta_str = str(data.get("eta_str", "—"))
    losses = data.get("losses") or {}
    history = data.get("history") or []
    gpu_info = data.get("gpu", {})
    gpu_display = gpu_info.get("display") if isinstance(gpu_info, dict) else str(gpu_info)
    if not gpu_display and isinstance(gpu_info, dict) and gpu_info.get("gpu"):
        used = float(gpu_info.get("vram_used_mib") or 0)
        total = float(gpu_info.get("vram_total_mib") or 0)
        util = float(gpu_info.get("gpu_util_pct") or 0)
        gpu_display = (
            f"{gpu_info['gpu']} · 显存: {used:.0f} / {total:.0f} MiB · 利用率: {util:.0f}%"
            if total > 0
            else str(gpu_info["gpu"])
        )
    updated_at = str(data.get("updated_at", ""))
    updated_unix = float(data.get("updated_unix", time.time()) or time.time())
    mid_val = str(data.get("monster_id", "") or "")
    jid_val = str(data.get("job_id", "") or "")
    jtype_val = str(data.get("job_type", "") or "")
    started_at = str(data.get("started_at") or "")
    finished_at = str(data.get("finished_at") or "")
    warnings = list(data.get("warnings") or [])
    diagnostics = list(data.get("diagnostics") or [])

    badge_colors = {
        "queued": "background:#312e81;color:#c7d2fe",
        "running": "background:#1e40af;color:#93c5fd",
        "cancelling": "background:#92400e;color:#fde68a",
        "completed": "background:#065f46;color:#6ee7b7",
        "cancelled": "background:#475569;color:#e2e8f0",
        "failed": "background:#991b1b;color:#fca5a5",
        "not_found": "background:#7c2d12;color:#fdba74",
        "idle": "background:#374151;color:#d1d5db",
    }
    badge_style = badge_colors.get(status, badge_colors["idle"])
    status_text_map = {
        "queued": "排队中",
        "running": "运行中",
        "cancelling": "取消中（待执行端确认）",
        "completed": "已完成",
        "cancelled": "已取消（执行端已确认）",
        "failed": "中断未完成（Worker重启）" if interrupted else "运行失败",
        "not_found": "未找到任务",
        "idle": "空闲就绪",
    }
    status_text = status_text_map.get(status, status)

    bar_gradients = {
        "running": "linear-gradient(90deg, #38bdf8, #70d1be)",
        "queued": "linear-gradient(90deg, #818cf8, #38bdf8)",
        "cancelling": "linear-gradient(90deg, #f59e0b, #fbbf24)",
        "completed": "linear-gradient(90deg, #10b981, #34d399)",
        "failed": "linear-gradient(90deg, #ef4444, #f87171)",
        "cancelled": "linear-gradient(90deg, #64748b, #94a3b8)",
        "not_found": "linear-gradient(90deg, #f97316, #fb923c)",
        "idle": "linear-gradient(90deg, #475569, #64748b)",
    }
    bar_bg = bar_gradients.get(status, bar_gradients["running"])

    worker_pill_text = {
        "BUSY": "Worker 执行中",
        "READY": "Worker 空闲就绪",
        "TERMINATED": "Worker 已释放",
    }.get(worker_state, f"Worker: {worker_state}")
    idle_policy_text = (
        "空闲自动释放：已禁用 (0s)"
        if idle_timeout_sec <= 0
        else f"空闲自动释放：{idle_timeout_sec}s"
    )

    mock_banner_html = ""
    if mock_banner:
        mock_banner_html = f'<div class="mock-banner">{html.escape(str(mock_banner))}</div>'

    meta_pills: list[str] = []
    if mid_val:
        meta_pills.append(f'<span class="meta-pill"><strong>角色：</strong>{html.escape(mid_val)}</span>')
    if jid_val:
        meta_pills.append(f'<span class="meta-pill"><strong>任务 ID：</strong><code>{html.escape(jid_val)}</code></span>')
    if jtype_val:
        meta_pills.append(f'<span class="meta-pill"><strong>类型：</strong>{html.escape(jtype_val)}</span>')
    meta_pills.append(f'<span class="meta-pill"><strong>阶段：</strong><code>{html.escape(stage)}</code></span>')
    meta_pills.append(f'<span class="meta-pill worker-pill">{html.escape(worker_pill_text)} · {html.escape(idle_policy_text)}</span>')
    meta_strip_html = f'<div class="meta-strip">{"".join(meta_pills)}</div>'

    loss_chips = ""
    if losses:
        labels = [("关键点 UV loss", "uv"), ("热图 loss", "heatmap"), ("可见性 loss", "visibility")]
        if "dense_xyz" in losses or "dense_mask" in losses:
            labels.extend([("表面静止坐标 loss", "dense_xyz"), ("前景掩码 loss", "dense_mask")])
        labels.append(("总 loss", "total"))
        chips_html = []
        for name, key in labels:
            val = losses.get(key)
            val_str = f"{float(val):.5f}" if val is not None else "—"
            chips_html.append(f'<div class="chip"><span class="k">{html.escape(name)}</span><span class="v">{val_str}</span></div>')
        loss_chips = f'<div class="chips-row">{"".join(chips_html)}</div>'

    loss_table_html = ""
    if history:
        rows = []
        for item in history[-15:]:
            ep_val = item.get("epoch", "—")
            cols = [str(ep_val)]
            for k in ("uv", "heatmap", "visibility", "total"):
                v = item.get(k)
                cols.append(f"{float(v):.5f}" if v is not None else "—")
            rows.append("<tr>" + "".join(f"<td>{html.escape(c)}</td>" for c in cols) + "</tr>")
        loss_table_html = f'''
        <div class="table-container">
          <table>
            <thead>
              <tr><th>轮次 (Epoch)</th><th>关键点 UV loss</th><th>热图 loss</th><th>可见性 loss</th><th>总 loss</th></tr>
            </thead>
            <tbody>{"".join(rows)}</tbody>
          </table>
        </div>
        <p class="meta">总 loss 包含可取负值的深度不确定性惩罚；以实际视频考试指标与 3D 轨迹为准。</p>
        '''

    stale_html = ""
    if status in ("running", "cancelling") and (time.time() - updated_unix > 180):
        stale_html = '<p class="warning-banner">⚠️ 进度已超过 3 分钟未更新，可能正在执行长时间渲染或等待批次，请检查日志。</p>'

    cancel_html = ""
    if status == "cancelling":
        note = str(data.get("cancel_note") or "已发送取消信号，等待执行端中止子进程并确认。")
        cancel_html = f'<div class="warning-banner"><strong>取消状态：</strong>{html.escape(note)}</div>'
    elif status == "cancelled":
        note = str(data.get("cancel_note") or "执行端已确认中止任务。")
        cancel_html = f'<div class="info-banner"><strong>取消已确认：</strong>{html.escape(note)}</div>'
    elif data.get("cancel_requested") and status == "completed":
        note = str(data.get("cancel_note") or "取消请求到达时执行端已完成，以实际完成结果为准。")
        cancel_html = f'<div class="info-banner"><strong>取消说明：</strong>{html.escape(note)}</div>'

    error_html = ""
    if status == "failed" or data.get("error"):
        err_msg = str(data.get("error") or "任务异常终止（未提供详细异常文本）。")
        fcode = str(data.get("failure_code") or "")
        title = "中断原因（切勿视作成功）：" if interrupted else "失败原因："
        code_tag = f" [{html.escape(fcode)}]" if fcode else ""
        error_html = f'<div class="error-banner"><strong>{title}{code_tag}</strong><pre>{html.escape(err_msg)}</pre></div>'

    warnings_html = ""
    if warnings:
        items = "".join(f"<li>{html.escape(str(w))}</li>" for w in warnings)
        warnings_html = f'<div class="warning-banner"><strong>兼容性与状态提示：</strong><ul class="warn-list">{items}</ul></div>'

    refresh_err_html = ""
    if refresh_state and int(refresh_state.get("consecutive_errors") or 0) > 0:
        cnt = int(refresh_state.get("consecutive_errors") or 0)
        tot = int(refresh_state.get("total_errors") or cnt)
        last_err = str(refresh_state.get("last_error") or "未知刷新异常")
        last_err_at = str(refresh_state.get("last_error_at") or "")
        refresh_err_html = (
            f'<div class="error-banner"><strong>⚠️ 监控刷新异常（连续失败 {cnt} 次 / 累计 {tot} 次 · {html.escape(last_err_at)}）：</strong>'
            f'<pre>{html.escape(last_err)}</pre></div>'
        )

    diag_html = ""
    if diagnostics:
        diag_text = " · ".join(html.escape(str(d)) for d in diagnostics[:4])
        diag_html = f'<p class="meta">校验记录：{diag_text}</p>'

    timing_bits = [f"台北时间 {html.escape(updated_at)}"]
    if started_at:
        timing_bits.append(f"开始 {html.escape(started_at[:19])}")
    if finished_at:
        timing_bits.append(f"结束 {html.escape(finished_at[:19])}")

    progress_bar_html = f'''
    <div class="track"><i style="width:{min(100.0, max(0.0, pct)):.1f}%;background:{bar_bg}"></i></div>
    <div class="progress-meta">
      <span>当前阶段进度：<strong>{pct:.1f}%</strong></span>
      <span>预计剩余 / 状态：<strong style="color:#70d1be">{html.escape(eta_str)}</strong></span>
    </div>
    '''

    return f'''<div class="monster-progress-root">
<style>
.monster-progress-root {{
  font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
  background: #0e1726;
  color: #e4edf9;
  padding: 24px;
  border-radius: 14px;
  border: 1px solid #1f2e46;
  max-width: 860px;
  margin: 12px 0;
  box-shadow: 0 8px 24px rgba(0,0,0,0.35);
}}
.monster-progress-root .mock-banner {{
  background: rgba(56, 189, 248, 0.14);
  color: #7dd3fc;
  border: 1px dashed rgba(56, 189, 248, 0.45);
  padding: 7px 12px;
  border-radius: 8px;
  font-size: 12px;
  font-weight: 600;
  margin-bottom: 14px;
}}
.monster-progress-root .header {{
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 12px;
  margin-bottom: 10px;
}}
.monster-progress-root h2 {{
  margin: 0;
  font-size: 20px;
  font-weight: 600;
  color: #ffffff;
}}
.monster-progress-root .badge {{
  font-size: 12px;
  font-weight: 600;
  padding: 4px 11px;
  border-radius: 9999px;
  letter-spacing: 0.3px;
  white-space: nowrap;
}}
.monster-progress-root .meta-strip {{
  display: flex;
  flex-wrap: wrap;
  gap: 8px;
  margin: 8px 0 12px;
}}
.monster-progress-root .meta-pill {{
  background: #162238;
  border: 1px solid #263956;
  border-radius: 6px;
  padding: 3px 8px;
  font-size: 11.5px;
  color: #cbd5e1;
}}
.monster-progress-root .meta-pill code {{
  font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
  color: #93c5fd;
  font-size: 11px;
}}
.monster-progress-root .worker-pill {{
  background: #13283c;
  border-color: #214566;
  color: #7dd3fc;
}}
.monster-progress-root .detail {{
  margin: 6px 0 14px;
  color: #cbd5e1;
  font-size: 14px;
  line-height: 1.45;
}}
.monster-progress-root .track {{
  height: 12px;
  background: #1e293b;
  border-radius: 8px;
  overflow: hidden;
  margin: 12px 0 6px;
  position: relative;
}}
.monster-progress-root .track i {{
  display: block;
  height: 100%;
  border-radius: 8px;
  transition: width 0.4s ease;
}}
.monster-progress-root .progress-meta {{
  display: flex;
  justify-content: space-between;
  font-size: 13px;
  color: #cbd5e1;
  margin-bottom: 14px;
}}
.monster-progress-root .chips-row {{
  display: flex;
  flex-wrap: wrap;
  gap: 10px;
  margin: 14px 0;
}}
.monster-progress-root .chip {{
  background: #162238;
  border: 1px solid #283a58;
  border-radius: 8px;
  padding: 8px 12px;
  display: flex;
  flex-direction: column;
  min-width: 110px;
}}
.monster-progress-root .chip .k {{
  font-size: 11px;
  color: #94a3b8;
  margin-bottom: 2px;
}}
.monster-progress-root .chip .v {{
  font-size: 15px;
  font-weight: 600;
  color: #38bdf8;
  font-feature-settings: "tnum";
}}
.monster-progress-root .gpu-row {{
  background: #141f33;
  padding: 9px 14px;
  border-radius: 8px;
  font-size: 13px;
  color: #a5b4fc;
  margin: 10px 0;
  display: flex;
  align-items: center;
}}
.monster-progress-root .table-container {{
  max-height: 220px;
  overflow-y: auto;
  margin-top: 14px;
  border: 1px solid #1f2e46;
  border-radius: 8px;
}}
.monster-progress-root table {{
  width: 100%;
  font-size: 12px;
  border-collapse: collapse;
}}
.monster-progress-root th {{
  position: sticky;
  top: 0;
  background: #162238;
  color: #cbd5e1;
  padding: 8px;
  text-align: left;
  border-bottom: 1px solid #283a58;
}}
.monster-progress-root td {{
  padding: 6px 8px;
  border-bottom: 1px solid #1b263b;
  color: #e2e8f0;
  font-feature-settings: "tnum";
}}
.monster-progress-root tr:hover td {{
  background: #1a2742;
}}
.monster-progress-root .meta {{
  font-size: 11px;
  color: #64748b;
  margin: 8px 0 0;
}}
.monster-progress-root .footer {{
  margin-top: 16px;
  padding-top: 12px;
  border-top: 1px solid #1e293b;
  display: flex;
  justify-content: space-between;
  align-items: center;
  gap: 12px;
  font-size: 11px;
  color: #64748b;
}}
.monster-progress-root .warning-banner {{
  background: rgba(245, 158, 11, 0.14);
  color: #fbbf24;
  border: 1px solid rgba(245, 158, 11, 0.32);
  padding: 8px 12px;
  border-radius: 6px;
  font-size: 12px;
  margin: 10px 0;
}}
.monster-progress-root .info-banner {{
  background: rgba(148, 163, 184, 0.14);
  color: #e2e8f0;
  border: 1px solid rgba(148, 163, 184, 0.35);
  padding: 8px 12px;
  border-radius: 6px;
  font-size: 12px;
  margin: 10px 0;
}}
.monster-progress-root .error-banner {{
  background: rgba(239, 68, 68, 0.15);
  color: #fca5a5;
  border: 1px solid rgba(239, 68, 68, 0.35);
  padding: 10px 12px;
  border-radius: 6px;
  font-size: 12px;
  margin: 10px 0;
}}
.monster-progress-root .error-banner pre {{
  margin: 6px 0 0;
  white-space: pre-wrap;
  word-break: break-word;
  font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
  font-size: 11.5px;
  color: #fecaca;
}}
.monster-progress-root .warn-list {{
  margin: 4px 0 0 18px;
  padding: 0;
}}
</style>
{mock_banner_html}
<div class="header">
  <h2>Monster · {html.escape(stage_display)}</h2>
  <span class="badge" style="{badge_style}">{html.escape(status_text)}</span>
</div>
{meta_strip_html}
<div class="detail">{html.escape(detail)}</div>
{progress_bar_html}
{loss_chips}
<div class="gpu-row">🖥️ <strong>GPU 状态：</strong>&nbsp;{html.escape(gpu_display)}</div>
{loss_table_html}
{stale_html}
{cancel_html}
{error_html}
{warnings_html}
{refresh_err_html}
{diag_html}
<div class="footer">
  <span>{" · ".join(timing_bits)} · 实时只读监控</span>
  <span>{html.escape(mid_val or "未指定角色")}</span>
</div>
</div>'''


def _render_refresh_fallback_html(error_text: str, refresh_state: dict[str, Any], monster_id: str | None, job_id: str | None) -> str:
    cnt = int(refresh_state.get("consecutive_errors") or 1)
    tot = int(refresh_state.get("total_errors") or cnt)
    ts = str(refresh_state.get("last_error_at") or datetime.now(ZoneInfo("Asia/Taipei")).strftime("%Y-%m-%d %H:%M:%S"))
    scope = f"monster_id={monster_id or 'auto'} / job_id={job_id or 'auto'}"
    return (
        '<div class="monster-progress-root" style="font-family:sans-serif;background:#0e1726;color:#fca5a5;'
        'padding:18px;border-radius:12px;border:1px solid #991b1b;max-width:860px;">'
        f'<h3 style="margin:0 0 8px;color:#fecaca;">Monster 监控刷新失败（连续 {cnt} 次 / 累计 {tot} 次）</h3>'
        f'<p style="margin:0 0 8px;font-size:12px;color:#cbd5e1;">范围：{html.escape(scope)} · 时间：{html.escape(ts)}</p>'
        f'<pre style="margin:0;white-space:pre-wrap;font-size:12px;color:#fecaca;">{html.escape(error_text)}</pre>'
        "</div>"
    )


def show_progress(
    monster_id: str | None = None,
    interval: int = 5,
    snapshot_only: bool = False,
    job_id: str | None = None,
) -> Any:
    global _monster_progress_stop
    if _monster_progress_stop is not None:
        _monster_progress_stop.set()
    _monster_progress_stop = threading.Event()

    refresh_state: dict[str, Any] = {
        "consecutive_errors": 0,
        "total_errors": 0,
        "last_error": None,
        "last_error_at": None,
        "last_ok_at": None,
    }
    last_good_data: dict[str, Any] | None = None

    try:
        initial_data = get_progress_data(monster_id=monster_id, job_id=job_id)
        last_good_data = initial_data
        refresh_state["last_ok_at"] = datetime.now(ZoneInfo("Asia/Taipei")).strftime("%Y-%m-%d %H:%M:%S")
        html_content = render_progress_html(initial_data, refresh_state=refresh_state)
    except Exception as exc:
        err_text = f"{type(exc).__name__}: {exc}"
        refresh_state["consecutive_errors"] = 1
        refresh_state["total_errors"] = 1
        refresh_state["last_error"] = err_text
        refresh_state["last_error_at"] = datetime.now(ZoneInfo("Asia/Taipei")).strftime("%Y-%m-%d %H:%M:%S")
        html_content = _render_refresh_fallback_html(err_text, refresh_state, monster_id, job_id)

    try:
        from IPython.display import HTML, display
        handle = display(HTML(html_content), display_id=True)
        if snapshot_only:
            return handle

        def _refresh_loop(stop_ev: threading.Event, disp_handle: Any) -> None:
            nonlocal last_good_data
            while not stop_ev.wait(interval):
                try:
                    fresh = get_progress_data(monster_id=monster_id, job_id=job_id)
                    last_good_data = fresh
                    refresh_state["consecutive_errors"] = 0
                    refresh_state["last_error"] = None
                    refresh_state["last_ok_at"] = datetime.now(ZoneInfo("Asia/Taipei")).strftime("%Y-%m-%d %H:%M:%S")
                    updated = render_progress_html(fresh, refresh_state=refresh_state)
                    disp_handle.update(HTML(updated))
                except Exception as exc:
                    err_text = f"{type(exc).__name__}: {exc}"
                    refresh_state["consecutive_errors"] = int(refresh_state["consecutive_errors"]) + 1
                    refresh_state["total_errors"] = int(refresh_state["total_errors"]) + 1
                    refresh_state["last_error"] = err_text
                    refresh_state["last_error_at"] = datetime.now(ZoneInfo("Asia/Taipei")).strftime("%Y-%m-%d %H:%M:%S")
                    try:
                        if last_good_data is not None:
                            err_html = render_progress_html(last_good_data, refresh_state=refresh_state)
                        else:
                            err_html = _render_refresh_fallback_html(err_text, refresh_state, monster_id, job_id)
                        disp_handle.update(HTML(err_html))
                    except Exception as disp_exc:
                        try:
                            sys.stderr.write(
                                f"[MonsterMonitor] 刷新失败且无法更新显示句柄: {err_text} | display_err={disp_exc}\n"
                            )
                            sys.stderr.flush()
                        except Exception:
                            pass

        t = threading.Thread(target=_refresh_loop, args=(_monster_progress_stop, handle), daemon=True)
        t.start()
        return handle
    except ImportError:
        print("[Monster Task Progress]")
        if last_good_data is not None:
            print(json.dumps(last_good_data, indent=2, ensure_ascii=False))
        else:
            print(json.dumps({"refresh_error": refresh_state}, indent=2, ensure_ascii=False))
        return html_content
