"""Backend/CLI client for the existing Monster Gradio API. No automatic resubmission."""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
import re
import sys
import time
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = ROOT.parents[1]
DEFAULT_REGISTRY = REPO_ROOT / "var/monster/endpoint_registry.json"
PROTOCOL = json.loads((ROOT / "contracts/protocol.json").read_text())


def _load_shared_task_progress() -> Any:
    mod = sys.modules.get("task_progress")
    if mod is not None and hasattr(mod, "resolve_progress_snapshot"):
        return mod
    tp_path = ROOT / "worker" / "task_progress.py"
    spec = importlib.util.spec_from_file_location("monster_task_progress_client", tp_path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Unable to load {tp_path}")
    loaded = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(loaded)
    return loaded


def monster_id(value):
    if not isinstance(value, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,99}", value):
        raise ValueError("Monster ID must contain only letters, digits, _ or - (1–100 characters)")
    return value


def discover_registry_path(explicit=None, *, home=None):
    if explicit:
        path = Path(explicit).expanduser().resolve()
        if not path.is_file():
            raise ValueError(f"Registry file not found: {path}")
        return path
    env_path = os.environ.get("MONSTER_REGISTRY")
    if env_path:
        path = Path(env_path).expanduser().resolve()
        if not path.is_file():
            raise ValueError(f"Registry file not found: {path}")
        return path
    base_home = Path(home).expanduser() if home else Path.home()
    candidates = [
        DEFAULT_REGISTRY,
        ROOT / "var/endpoint_registry.json",
        *base_home.glob("Library/CloudStorage/GoogleDrive-*/MyDrive/MonsterStudio/runtime/endpoint_registry.json"),
        base_home / "Google Drive/My Drive/MonsterStudio/runtime/endpoint_registry.json",
        Path("/content/drive/MyDrive/MonsterStudio/runtime/endpoint_registry.json"),
    ]
    existing = [p.resolve() for p in candidates if p.is_file()]
    if not existing:
        raise ValueError(
            "未找到 endpoint_registry.json；请先在 Colab 启动 Worker（挂载 Google Drive 桌面版可自动发现），"
            "或运行 npm run monster:call -- connect '<配对JSON>'。"
        )
    return max(existing, key=lambda p: p.stat().st_mtime)


def parse_pairing_payload(raw):
    text = raw.strip()
    path = Path(text).expanduser()
    if not text.startswith("{") and path.is_file():
        text = path.read_text(encoding="utf-8")
    data = json.loads(text)
    if not isinstance(data, dict):
        raise ValueError("Pairing payload must be a JSON object")
    return {
        **data,
        "username": data.get("username") or "monster",
    }


def save_registry(payload, destination=DEFAULT_REGISTRY, *, output_dir=None, **client_kwargs):
    data = parse_pairing_payload(payload) if isinstance(payload, str) else {**payload, "username": payload.get("username") or "monster"}
    client = MonsterClient(data, output_dir or (REPO_ROOT / "var/monster/downloads"), **client_kwargs)
    target = Path(destination).expanduser().resolve()
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    try:
        target.chmod(0o600)
    except OSError:
        pass
    return {
        "status": "CONNECTED",
        "url": data["url"],
        "username": data["username"],
        "protocol_version": PROTOCOL["protocol_version"],
        "worker_capabilities": client.capabilities,
        "registry": str(target),
        "output_dir": str(client.output_dir),
    }


def _is_missing_endpoint_error(exc: BaseException, api_name: str) -> bool:
    msg = str(exc).lower()
    ep = api_name.lstrip("/").lower()
    markers = (
        "cannot find a function with",
        "no api",
        "invalid api",
        "not found",
        "unknown api",
        "does not exist",
        "endpoint",
        ep,
    )
    return isinstance(exc, (ValueError, KeyError, LookupError)) and any(m in msg for m in markers)


def _attach_warnings(result: Any, warnings: list[str]) -> Any:
    if not warnings or not isinstance(result, dict):
        return result
    existing = list(result.get("capability_warnings") or [])
    for w in warnings:
        if w not in existing:
            existing.append(w)
    return {**result, "capability_warnings": existing}


class MonsterClient:
    def __init__(self, registry, output_dir, *, client_factory=None, file_handler=None):
        url = urlsplit(registry.get("url", ""))
        if (url.scheme not in {"http", "https"} or not url.hostname
                or url.username or url.password or url.query or url.fragment):
            raise ValueError("Invalid Worker URL")
        if url.scheme == "http" and url.hostname not in {"127.0.0.1", "localhost", "::1"}:
            raise ValueError("Remote Worker connections require HTTPS")
        if not registry.get("username") or not registry.get("token"):
            raise ValueError("Worker username and token are required")
        if client_factory is None:
            from gradio_client import Client, handle_file
            client_factory, file_handler = Client, handle_file
        self.output_dir = Path(output_dir).resolve()
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self._file = file_handler
        self._client = client_factory(
            registry["url"], auth=(registry["username"], registry["token"]),
            download_files=str(self.output_dir), verbose=False,
        )
        # Live handshake, not the potentially stale registry, establishes compatibility.
        status = self.heartbeat()
        if status.get("protocol_version") != PROTOCOL["protocol_version"]:
            raise ValueError("Incompatible Monster Worker; deploy the migrated release and reconnect")
        self._last_heartbeat: dict[str, Any] = status
        self._missing_endpoints_by_boot: dict[str, set[str]] = {}

    @property
    def capabilities(self) -> dict[str, Any]:
        caps = self._last_heartbeat.get("worker_capabilities")
        return dict(caps) if isinstance(caps, dict) else {}

    def has_capability(self, name: str) -> bool:
        return bool(self.capabilities.get(name))

    @classmethod
    def from_registry(cls, registry_path=None, output_dir=None, **kwargs):
        resolved = discover_registry_path(registry_path)
        return cls(
            json.loads(resolved.read_text(encoding="utf-8")),
            output_dir or (REPO_ROOT / "var/monster/downloads"),
            **kwargs,
        )

    def heartbeat(self):
        status = json.loads(self._client.predict(api_name="/heartbeat"))
        self._last_heartbeat = status
        return status

    def _upload(self, file, suffix):
        path = Path(file).resolve()
        if not path.is_file() or path.suffix.lower() != suffix:
            raise ValueError(f"Expected an existing {suffix} file")
        return self._file(str(path))

    def rig_candidates(self, identity, input_glb=None, run_auto_audit=True):
        identity = monster_id(identity)
        status = self.heartbeat()
        if status.get("orientation_contract") != PROTOCOL["orientation_contract"]:
            raise ValueError("Worker lacks reviewed orientation protection; upgrade the Worker release before rig generation")
        uploaded = self._upload(input_glb, ".glb") if input_glb else None
        return self._client.predict(
            identity, uploaded, run_auto_audit,
            api_name="/rig_candidates",
        )

    def train_monster_probe(self, identity, *, custom_blend=None, custom_meta_json=None,
                            num_samples=5000, epochs=15, auto_shutdown_after=False):
        identity = monster_id(identity)
        if type(num_samples) is not int or num_samples <= 0 or type(epochs) is not int or epochs <= 0:
            raise ValueError("num_samples and epochs must be positive integers")
        return self._client.predict(
            identity, self._upload(custom_blend, ".blend") if custom_blend else None,
            custom_meta_json, num_samples, epochs, auto_shutdown_after,
            api_name="/train_monster_probe",
        )

    def reexam_only(self, identity, *, rerender_exam=False, auto_shutdown_after=False):
        identity = monster_id(identity)
        return self._client.predict(
            identity, bool(rerender_exam), bool(auto_shutdown_after),
            api_name="/reexam_only",
        )

    def generate_actions_batch(self, identity, actions, *, bake_glb_on_cloud=True, auto_shutdown_after=False):
        identity = monster_id(identity)
        if not isinstance(actions, str) or not actions.strip():
            raise ValueError("At least one action is required")
        # Keep the runtime alive until callers have downloaded and adopted the bundle.
        return self._client.predict(identity, actions, bool(bake_glb_on_cloud), bool(auto_shutdown_after),
                                    api_name="/generate_actions_batch")

    def shutdown(
        self,
        reason="local_scheduler_explicit_shutdown",
        *,
        expected_boot_id=None,
        session_id=None,
        drive_root=None,
        stage_gate_verified=None,
        archive_verified=None,
        force=False,
        check_safety=True,
    ):
        """Unified CLI safe shutdown entry (Q3): checks SOP stage/archive evidence, live worker, queue & leases (fail-closed)."""
        if check_safety and not force:
            blockers: list[str] = []
            if _extract_sop_release_reason(reason) is None:
                blockers.append(
                    f"直接关机原因 {reason!r} 不在允许的 SOP 释放节点 {VALID_SOP_RELEASE_GATES} 内，拒绝关机。"
                )
            if stage_gate_verified is not True:
                blockers.append("缺少已核实的阶段门禁证据（stage_gate_verified!=True），拒绝直接关机。")
            if archive_verified is not True:
                blockers.append("缺少已核实的 Drive 产物归档证据（archive_verified!=True），拒绝直接关机。")
            try:
                hb = self.heartbeat()
            except Exception as exc:
                return {
                    "allowed": False,
                    "executed": False,
                    "status": "UNVERIFIED_RETAINED",
                    "termination_state": "unverified",
                    "verified_terminated": False,
                    "blockers": [
                        *blockers,
                        f"远端 Worker 失联或心跳失败 ({type(exc).__name__}: {exc})，拒绝关机并保留租约。",
                    ],
                }
            if hb.get("status") == "BUSY":
                blockers.append(f"远端 Worker 正在执行任务 ({hb.get('current_job')})，禁止直接关机。")
            if hb.get("active_job") or int(hb.get("active_job_count") or 0) > 0:
                blockers.append(f"远端 Worker 仍有活动作业 (active_job_count={hb.get('active_job_count')})，禁止直接关机。")
            if int(hb.get("queued_job_count") or 0) > 0:
                blockers.append(f"远端 Worker 仍有排队任务 (queued_job_count={hb.get('queued_job_count')})，禁止直接关机。")
            live_boot = str(hb.get("worker_boot_id") or "").strip()
            if expected_boot_id and live_boot and str(expected_boot_id).strip() != live_boot:
                blockers.append(f"Worker boot_id 不匹配（期望 {expected_boot_id}，实际 {live_boot}），拒绝关机。")
            # Check local/Drive active session leases for cross-session safety (fail CLOSED on EIO/corrupt!)
            lease_paths = [REPO_ROOT / "var" / "monster" / "active_sessions.json"]
            if drive_root:
                lease_paths.append(Path(drive_root).expanduser().resolve() / "runtime" / "active_sessions.json")
            now = time.time()
            ttl_default = float(os.environ.get("MONSTER_LEASE_TTL_SEC", "14400"))
            for lp in lease_paths:
                try:
                    raw_lease = lp.read_text(encoding="utf-8")
                except FileNotFoundError:
                    continue
                except Exception as exc:
                    blockers.append(f"读取会话租约文件失败 ({lp}): {type(exc).__name__}: {exc}，无法确认无其他会话，拒绝关机。")
                    continue
                try:
                    ldata = json.loads(raw_lease)
                    if not isinstance(ldata, dict) or not isinstance(ldata.get("sessions"), dict):
                        blockers.append(f"会话租约文件结构损坏 ({lp})，拒绝关机。")
                        continue
                except Exception as exc:
                    blockers.append(f"解析会话租约 JSON 失败 ({lp}): {type(exc).__name__}: {exc}，拒绝关机。")
                    continue
                for sid_k, sinfo in ldata["sessions"].items():
                    if not isinstance(sinfo, dict) or sid_k == session_id:
                        continue
                    ttl = float(sinfo.get("ttl_sec", ttl_default) or ttl_default)
                    upd = float(sinfo.get("updated_unix", 0.0) or 0.0)
                    if ttl > 0 and upd > 0 and (now - upd) > ttl:
                        continue
                    if str(sinfo.get("status") or "").upper() in ("ACTIVE", "QUEUED", "SHUTDOWN_UNVERIFIED"):
                        blockers.append(f"发现其他活跃会话租约 {sid_k} (monster={sinfo.get('monster_id')})，禁止直接关机。")
            if blockers:
                return {
                    "allowed": False,
                    "executed": False,
                    "status": "RETAINED",
                    "termination_state": "retained",
                    "verified_terminated": False,
                    "blockers": blockers,
                }

        wire_reason = reason
        if self.has_capability("verified_shutdown") and not (isinstance(reason, str) and reason.strip().startswith("{")):
            wire_reason = json.dumps(
                {
                    "reason": str(reason),
                    "expected_boot_id": expected_boot_id or self._last_heartbeat.get("worker_boot_id"),
                    "session_id": session_id,
                    "stage_gate_verified": stage_gate_verified,
                    "archive_verified": archive_verified,
                    "force": bool(force),
                },
                ensure_ascii=False,
            )
        raw = self._client.predict(wire_reason, api_name="/shutdown")
        parsed = json.loads(raw) if isinstance(raw, str) else raw
        if isinstance(parsed, dict):
            parsed.setdefault("termination_state", "terminating" if parsed.get("status") == "TERMINATING" else "unverified")
            parsed.setdefault("verified_terminated", False)
            return parsed
        return raw

    def submit_job(self, job_type, identity, payload=None, *, idempotency_key=None):
        identity = monster_id(identity)
        if not isinstance(job_type, str) or not job_type.strip():
            raise ValueError("job_type must be a non-empty string")
        if isinstance(payload, str):
            payload_obj = json.loads(payload) if payload.strip() else {}
            if not isinstance(payload_obj, dict):
                raise ValueError("payload must decode to a JSON object")
        else:
            payload_obj = dict(payload or {})
        if idempotency_key and not payload_obj.get("idempotency_key"):
            payload_obj["idempotency_key"] = str(idempotency_key).strip()
        payload_json = json.dumps(payload_obj, ensure_ascii=False)
        try:
            raw = self._client.predict(job_type.strip(), identity, payload_json, api_name="/submit_job")
        except Exception as exc:
            if _is_missing_endpoint_error(exc, "/submit_job"):
                raise RuntimeError(
                    "远端 Worker 版本过旧，不支持异步作业端点 /submit_job；请在空闲时重新运行 Colab Cell 1 + Cell 4 升级 Worker。"
                ) from exc
            raise
        result = json.loads(raw) if isinstance(raw, str) else raw
        warnings: list[str] = []
        if not self.has_capability("persistent_jobs"):
            warnings.append("旧版 Worker 未启用作业持久化，断线或重启后将无法通过 poll_job 找回记录；请勿盲目重提。")
        if payload_obj.get("idempotency_key") and not self.has_capability("idempotent_submit"):
            warnings.append("旧版 Worker 不支持 idempotency_key 服务端幂等去重，请勿重复提交同一任务。")
        return _attach_warnings(result, warnings)

    def poll_job(self, job_id):
        if not isinstance(job_id, str) or not job_id.strip():
            raise ValueError("job_id must be a non-empty string")
        try:
            raw = self._client.predict(job_id.strip(), api_name="/poll_job")
        except Exception as exc:
            if _is_missing_endpoint_error(exc, "/poll_job"):
                raise RuntimeError(
                    "远端 Worker 版本过旧，不支持异步作业查询端点 /poll_job；请在空闲时重新运行 Colab Cell 1 + Cell 4 升级 Worker。"
                ) from exc
            raise
        result = json.loads(raw) if isinstance(raw, str) else raw
        warnings: list[str] = []
        if isinstance(result, dict) and result.get("error") == "job_not_found" and not self.has_capability("persistent_jobs"):
            warnings.append(
                "旧版 Worker 仅在内存中保存作业状态，Worker 重启或重载后记录会丢失；请先检查 Google Drive 产物，切勿在未核实前重提任务。"
            )
        return _attach_warnings(result, warnings)

    def cancel_job(self, job_id):
        if not isinstance(job_id, str) or not job_id.strip():
            raise ValueError("job_id must be a non-empty string")
        try:
            raw = self._client.predict(job_id.strip(), api_name="/cancel_job")
        except Exception as exc:
            if _is_missing_endpoint_error(exc, "/cancel_job"):
                raise RuntimeError(
                    "远端 Worker 版本过旧，不支持异步作业取消端点 /cancel_job；请在空闲时重新运行 Colab Cell 1 + Cell 4 升级 Worker。"
                ) from exc
            raise
        result = json.loads(raw) if isinstance(raw, str) else raw
        warnings: list[str] = []
        if not self.has_capability("cooperative_cancel"):
            warnings.append(
                "旧版 Worker 不支持执行端确认取消与子进程终止：即使返回 cancelled/cancel_requested，运行中任务仍可能继续执行到底，请核查实际状态并升级 Worker。"
            )
        return _attach_warnings(result, warnings)

    def get_progress(self, identity=None, *, job_id=None, drive_root=None, work_root=None):
        norm_mid = monster_id(identity) if identity else ""
        norm_jid = str(job_id or "").strip()
        boot_key = str(self._last_heartbeat.get("worker_boot_id") or "legacy_no_boot")
        known_missing = self._missing_endpoints_by_boot.get(boot_key, set())
        tp = _load_shared_task_progress()

        def _harden_remote_progress_response(resp: Any) -> Any:
            if not isinstance(resp, dict):
                return resp
            out = dict(resp)
            warns = list(out.get("capability_warnings") or [])
            resp_mid = str(out.get("monster_id") or "").strip()
            resp_jid = str(out.get("job_id") or norm_jid or "").strip()

            # P0 #9: ALWAYS re-check requested scope intersection even on older Workers with /get_progress!
            if norm_mid and norm_jid and resp_mid and resp_mid != norm_mid and out.get("status") != "scope_mismatch":
                msg = (
                    f"作用域错配 (scope_mismatch)：客户端请求 monster_id={norm_mid!r} + job_id={norm_jid!r}，"
                    f"远端返回归属角色 {resp_mid!r}；客户端已拦截并拒绝静默切换角色。"
                )
                warns.append(msg)
                return {
                    **out,
                    "monster_id": norm_mid,
                    "actual_monster_id": resp_mid,
                    "job_id": norm_jid,
                    "status": "scope_mismatch",
                    "job_status": "scope_mismatch",
                    "stage": "scope_mismatch",
                    "stage_display": tp.stage_display_for("scope_mismatch"),
                    "review_status": "not_required",
                    "state_classification": "scope_mismatch",
                    "failure_code": "scope_mismatch",
                    "error": msg,
                    "detail": msg,
                    "warnings": [*list(out.get("warnings") or []), msg],
                    "capability_warnings": warns,
                }

            # When remote Worker lacks strict_scope_intersection, apply shared rules for training stage & review_status!
            if not self.has_capability("strict_scope_intersection"):
                auth_job: dict[str, Any] | None = None
                if resp_jid:
                    try:
                        polled = self.poll_job(resp_jid)
                        if isinstance(polled, dict) and polled.get("job_id") == resp_jid and not polled.get("error"):
                            auth_job = polled
                    except Exception:
                        auth_job = None

                # Verify scope against authoritative job if retrieved.
                if auth_job is not None:
                    auth_mid = str(auth_job.get("monster_id") or "").strip()
                    if norm_mid and auth_mid and auth_mid != norm_mid:
                        msg = (
                            f"作用域错配 (scope_mismatch)：客户端请求 monster_id={norm_mid!r} + job_id={resp_jid!r}，"
                            f"权威作业记录归属角色 {auth_mid!r}；已拒绝静默切换角色。"
                        )
                        warns.append(msg)
                        return {
                            **out,
                            "monster_id": norm_mid,
                            "actual_monster_id": auth_mid,
                            "job_id": resp_jid,
                            "status": "scope_mismatch",
                            "job_status": "scope_mismatch",
                            "stage": "scope_mismatch",
                            "stage_display": tp.stage_display_for("scope_mismatch"),
                            "review_status": "not_required",
                            "state_classification": "scope_mismatch",
                            "failure_code": "scope_mismatch",
                            "error": msg,
                            "detail": msg,
                            "warnings": [*list(out.get("warnings") or []), msg],
                            "capability_warnings": warns,
                        }

                # Never allow legacy Worker's stage3_dinov2_done / training_completed to prematurely claim job completed!
                stage = str(out.get("stage") or "").strip()
                status = str(out.get("status") or "").strip()
                jtype = str(out.get("job_type") or (auth_job or {}).get("job_type") or "").strip()
                if auth_job is not None:
                    auth_st = str(auth_job.get("status") or "").strip()
                    if auth_st in tp.TERMINAL_STATUSES:
                        out["status"] = auth_st
                        out["job_status"] = auth_st
                    elif auth_st in tp.ACTIVE_STATUSES and status in tp.TERMINAL_STATUSES:
                        out["status"] = auth_st
                        out["job_status"] = auth_st
                        warns.append(
                            f"旧版 Worker 进度端点提前上报 {status!r}，但权威作业仍为 {auth_st!r}，已按权威作业修正。"
                        )
                elif stage == "stage3_dinov2_done" and status == "completed" and (
                    jtype == "train_monster_probe" or not jtype
                ):
                    out["status"] = "running"
                    out["job_status"] = "running"
                    warns.append(
                        "旧版 Worker 在训练完成阶段 (stage3_dinov2_done) 提前上报 completed 且无法从权威作业核实，已按运行中处理并告警。"
                    )

                out["job_status"] = str(out.get("status") or "idle")
                out["stage_pct"] = float(out.get("stage_pct") if out.get("stage_pct") is not None else out.get("overall_pct") or 0.0)
                out["review_status"] = tp._derive_review_status(
                    jtype,
                    stage,
                    out["job_status"],
                    None,  # Never trust unverified legacy review_status="approved"
                )
                warns.append(
                    "远端 Worker 缺少 strict_scope_intersection 能力声明，客户端已按共享规则复核作用域与阶段语义。"
                )
                out["legacy_source"] = True
                out["capability_warnings"] = list(dict.fromkeys(warns))
                out["warnings"] = list(dict.fromkeys([*list(out.get("warnings") or []), *warns]))
            return out

        if self.has_capability("job_progress_query"):
            raw = self._client.predict(norm_mid, norm_jid, api_name="/get_progress")
            parsed = json.loads(raw) if isinstance(raw, str) else raw
            return _harden_remote_progress_response(parsed)

        if "/get_progress" not in known_missing:
            try:
                raw = self._client.predict(norm_mid, norm_jid, api_name="/get_progress")
                parsed = json.loads(raw) if isinstance(raw, str) else raw
                return _harden_remote_progress_response(parsed)
            except Exception as exc:
                if not _is_missing_endpoint_error(exc, "/get_progress"):
                    raise
                self._missing_endpoints_by_boot.setdefault(boot_key, set()).add("/get_progress")

        hb = self.heartbeat()
        warnings = [
            "远端 Worker 为旧版本，缺少 /get_progress 分角色/分任务进度查询端点；已安全降级为 heartbeat 遥测回退模式，建议空闲时重跑 Cell 1 + Cell 4 升级 Worker。"
        ]
        if not self.has_capability("reexam_progress"):
            warnings.append("旧版 Worker 缺少复考（reexam_only）实时进度上报与终态保留能力。")

        resolved_snapshot = None
        local_snapshot = None
        if drive_root or work_root:
            drv = Path(drive_root).expanduser().resolve() if drive_root else None
            wrk = Path(work_root).expanduser().resolve() if work_root else None

            def _read_existing(paths: list[Path]) -> list[dict[str, Any]]:
                out: list[dict[str, Any]] = []
                for p in tp.dedupe_paths_preserve_order(paths):
                    data, _ = tp.read_json_with_diagnostics(p)
                    if data:
                        out.append(data)
                return out

            job_cands: list[dict[str, Any]] = []
            if norm_jid:
                safe_jid = Path(norm_jid).name
                job_paths = [p / "runtime" / "jobs" / f"{safe_jid}.json" for p in (wrk, drv) if p is not None]
                job_cands = _read_existing(job_paths)

            probe_mid = norm_mid
            if not probe_mid and job_cands:
                sel = tp.select_authoritative_job_record(job_cands, job_id=norm_jid)
                if sel["record"]:
                    probe_mid = str(sel["record"].get("monster_id") or "").strip()

            global_cands = _read_existing(
                [p / "runtime" / "current_task_progress.json" for p in (wrk, drv) if p is not None]
            )
            if not probe_mid and global_cands:
                newest_g = tp._select_newest_progress(global_cands, live_boot_id=str(hb.get("worker_boot_id") or ""))
                probe_mid = str(newest_g.get("monster_id") or "").strip()

            scoped_cands: list[dict[str, Any]] = []
            train_cands: list[dict[str, Any]] = []
            if probe_mid:
                sp: list[Path] = []
                tp_paths: list[Path] = []
                if wrk is not None:
                    sp.append(wrk / "work" / probe_mid / "task_progress.json")
                    tp_paths.append(wrk / "work" / probe_mid / "training_progress.json")
                if drv is not None:
                    sp.append(drv / "monsters" / probe_mid / "task_progress.json")
                    tp_paths.append(drv / "monsters" / probe_mid / "training_progress.json")
                scoped_cands = _read_existing(sp)
                train_cands = _read_existing(tp_paths)

            # P0 #9 & #10: Also load authoritative job records referenced by per-monster or global progress!
            if not norm_jid:
                ref_jids = {
                    str(c.get("job_id") or "").strip()
                    for c in (*scoped_cands, *global_cands)
                    if c.get("job_id") and (not probe_mid or str(c.get("monster_id") or "").strip() == probe_mid)
                }
                for rjid in ref_jids:
                    safe_rjid = Path(rjid).name
                    job_cands.extend(
                        _read_existing([p / "runtime" / "jobs" / f"{safe_rjid}.json" for p in (wrk, drv) if p is not None])
                    )

            worker_info = {
                "worker_state": hb.get("status") or "READY",
                "worker_busy": hb.get("status") == "BUSY",
                "worker_boot_id": str(hb.get("worker_boot_id") or ""),
                "worker_capabilities": dict(hb.get("worker_capabilities") or {}),
                "idle_timeout_sec": int(hb.get("idle_timeout_sec") or 0),
                "online": True,
            }
            resolved_snapshot = tp.resolve_progress_snapshot(
                monster_id=norm_mid or None,
                job_id=norm_jid or None,
                job_candidates=job_cands,
                scoped_progress_candidates=scoped_cands,
                global_progress_candidates=global_cands,
                train_progress_candidates=train_cands,
                worker_info=worker_info,
                gpu_telemetry=hb.get("telemetry") if isinstance(hb.get("telemetry"), dict) else None,
                drive_root=drv,
                warnings=warnings,
            )
            local_snapshot = resolved_snapshot

        base = dict(resolved_snapshot) if isinstance(resolved_snapshot, dict) else {}
        return {
            **base,
            "legacy_worker_fallback": True,
            "monster_id": base.get("monster_id", norm_mid),
            "job_id": base.get("job_id", norm_jid),
            "worker_status": hb.get("status"),
            "current_job": hb.get("current_job"),
            "idle_timeout_sec": hb.get("idle_timeout_sec"),
            "telemetry": hb.get("telemetry"),
            "local_drive_progress": local_snapshot,
            "heartbeat": hb,
            "capability_warnings": warnings,
        }


VALID_SOP_RELEASE_GATES = ("stage1_candidates_fetched", "final_batch_approved")


def _extract_sop_release_reason(
    raw_reason: str | None,
    *,
    expected_monster_id: str | None = None,
) -> str | None:
    """Normalizes bare or prefixed SOP shutdown reasons (`sop_safe_shutdown:<gate>[:<monster_id>]`) (Round 3 P0 #5)."""
    text = str(raw_reason or "").strip()
    if text in VALID_SOP_RELEASE_GATES:
        return text
    if text.startswith("sop_safe_shutdown:"):
        parts = text.split(":")
        if len(parts) == 2 and parts[1].strip() in VALID_SOP_RELEASE_GATES:
            return parts[1].strip()
        if len(parts) == 3 and parts[1].strip() in VALID_SOP_RELEASE_GATES and parts[2].strip():
            if expected_monster_id and monster_id(parts[2].strip()) != monster_id(expected_monster_id):
                return None
            return parts[1].strip()
    return None


def _evaluate_direct_shutdown_dry_run(
    *,
    reason: str,
    session_id: str | None = None,
    drive_root: str | None = None,
    force: bool = False,
) -> dict[str, Any]:
    """Strictly read-only dry-run check for direct CLI `shutdown --dry-run` (P0 #1 & P0 #5: zero RPCs, fail-closed on lease EIO)."""
    blockers: list[str] = []
    if _extract_sop_release_reason(reason) is None:
        blockers.append(
            f"直接关机原因 {reason!r} 不在允许的 SOP 释放节点 {VALID_SOP_RELEASE_GATES} 内，缺少阶段与归档证据。"
        )
    lease_paths = [REPO_ROOT / "var" / "monster" / "active_sessions.json"]
    if drive_root:
        lease_paths.append(Path(drive_root).expanduser().resolve() / "runtime" / "active_sessions.json")
    now = time.time()
    ttl_default = float(os.environ.get("MONSTER_LEASE_TTL_SEC", "14400"))
    for lp in lease_paths:
        try:
            raw_lease = lp.read_text(encoding="utf-8")
        except FileNotFoundError:
            continue
        except Exception as exc:
            blockers.append(f"读取会话租约文件失败 ({lp}): {type(exc).__name__}: {exc}，干跑评估拦截关机。")
            continue
        try:
            ldata = json.loads(raw_lease)
            if not isinstance(ldata, dict) or not isinstance(ldata.get("sessions"), dict):
                blockers.append(f"会话租约文件结构损坏 ({lp})，干跑评估拦截关机。")
                continue
        except Exception as exc:
            blockers.append(f"解析会话租约 JSON 失败 ({lp}): {type(exc).__name__}: {exc}，干跑评估拦截关机。")
            continue
        for sid_k, sinfo in ldata["sessions"].items():
            if not isinstance(sinfo, dict) or sid_k == session_id:
                continue
            ttl = float(sinfo.get("ttl_sec", ttl_default) or ttl_default)
            upd = float(sinfo.get("updated_unix", 0.0) or 0.0)
            if ttl > 0 and upd > 0 and (now - upd) > ttl:
                continue
            if str(sinfo.get("status") or "").upper() in ("ACTIVE", "QUEUED", "SHUTDOWN_UNVERIFIED"):
                blockers.append(
                    f"发现其他活跃或未确认会话租约 {sid_k} (monster={sinfo.get('monster_id')})，干跑评估拦截关机。"
                )
    return {
        "allowed": (len(blockers) == 0) or bool(force),
        "executed": False,
        "dry_run": True,
        "force_requested": bool(force),
        "release_reason": reason,
        "termination_state": "dry_run",
        "verified_terminated": False,
        "lease_retained": True,
        "blockers": blockers,
    }


def main(argv: list[str] | None = None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--registry", default=None, help="Optional endpoint_registry.json path (auto-discovered by default)")
    parser.add_argument("--output", default=str(REPO_ROOT / "var/monster/downloads"))
    sub = parser.add_subparsers(dest="operation", required=True)
    connect = sub.add_parser("connect", help="Save and verify Colab Worker connection JSON or file")
    connect.add_argument("payload", help="Pairing JSON string or path to endpoint_registry.json")
    sub.add_parser("status")
    progress_p = sub.add_parser("progress", help="Query validated task progress by monster_id and/or job_id")
    progress_p.add_argument("--monster-id", default=None, help="Filter progress to a specific monster_id")
    progress_p.add_argument("--job-id", default=None, help="Filter progress to a specific job_id")
    progress_p.add_argument("--drive-root", default=None, help="Optional mounted Drive root for legacy Worker fallback")
    rig = sub.add_parser("rig")
    rig.add_argument("monster_id")
    rig.add_argument("input_glb", nargs="?", default=None, help="Optional local GLB (omit to use U1 Drive-synced GLB)")
    train = sub.add_parser("train")
    train.add_argument("monster_id")
    train.add_argument("--samples", type=int, default=5000)
    train.add_argument("--epochs", type=int, default=15)
    reexam = sub.add_parser("reexam")
    reexam.add_argument("monster_id")
    reexam.add_argument("--rerender", action="store_true")
    animate = sub.add_parser("animate")
    animate.add_argument("monster_id")
    animate.add_argument("actions")
    animate.add_argument("--no-cloud-bake", action="store_true")
    shut_p = sub.add_parser("shutdown", help="Safe verified shutdown of Colab Worker")
    shut_p.add_argument("--monster-id", default=None, help="Optional monster_id to run full SOP stage-gated shutdown")
    shut_p.add_argument("--reason", default="local_scheduler_explicit_shutdown", help="Shutdown reason or SOP release gate")
    shut_p.add_argument("--session-id", default=None)
    shut_p.add_argument("--drive-root", default=None)
    shut_p.add_argument("--project-root", default=None)
    shut_p.add_argument("--dry-run", action="store_true")
    shut_p.add_argument("--force", action="store_true")
    submit = sub.add_parser("submit", help="Submit a non-blocking async job to Worker")
    submit.add_argument("job_type")
    submit.add_argument("monster_id")
    submit.add_argument("--payload", default="{}", help="JSON payload string for the job")
    submit.add_argument("--idempotency-key", default=None, help="Optional idempotency key to prevent duplicate execution")
    poll = sub.add_parser("poll", help="Poll status/result of an async job")
    poll.add_argument("job_id")
    cancel = sub.add_parser("cancel", help="Cancel a queued or running async job")
    cancel.add_argument("job_id")
    args = parser.parse_args(argv)
    if args.operation == "connect":
        result = save_registry(
            args.payload,
            destination=args.registry or DEFAULT_REGISTRY,
            output_dir=args.output,
        )
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return 0

    # P0 #1: Dispatch `shutdown` BEFORE constructing MonsterClient so `--dry-run` and invalid
    # SOP reasons NEVER create download/scratch directories, handshake, write ledger, or call /shutdown!
    if args.operation == "shutdown":
        if args.monster_id:
            norm_mid = monster_id(args.monster_id)
            norm_reason = _extract_sop_release_reason(args.reason, expected_monster_id=norm_mid)
            if norm_reason is None:
                err_payload = {
                    "allowed": False,
                    "executed": False,
                    "dry_run": bool(args.dry_run),
                    "error": "invalid_release_reason",
                    "monster_id": norm_mid,
                    "release_reason": args.reason,
                    "termination_state": "dry_run" if args.dry_run else "rejected",
                    "verified_terminated": False,
                    "blockers": [
                        f"带 --monster-id={norm_mid} 时，--reason 必须为 {VALID_SOP_RELEASE_GATES} 之一"
                        f"（或标准前缀 sop_safe_shutdown:<gate>:<monster_id>），收到无效原因 {args.reason!r}；已拒绝执行关机。"
                    ],
                }
                print(json.dumps(err_payload, ensure_ascii=False, indent=2))
                raise SystemExit(2)
            sop_dir = str(ROOT / "skills/monster-workflow/scripts")
            if sop_dir not in sys.path:
                sys.path.insert(0, sop_dir)
            import sop_colab_guard
            result = sop_colab_guard.execute_safe_shutdown(
                norm_mid,
                norm_reason,
                session_id=args.session_id,
                project_root=args.project_root,
                drive_root=args.drive_root,
                registry_path=args.registry,
                dry_run=bool(args.dry_run),
            )
            print(json.dumps(result, ensure_ascii=False, indent=2))
            return 0 if result.get("allowed") else 2

        if args.dry_run:
            result = _evaluate_direct_shutdown_dry_run(
                reason=args.reason,
                session_id=args.session_id,
                drive_root=args.drive_root,
                force=bool(args.force),
            )
            print(json.dumps(result, ensure_ascii=False, indent=2))
            return 0 if result.get("allowed") else 2

        client = MonsterClient.from_registry(args.registry, args.output)
        result = client.shutdown(
            reason=args.reason,
            session_id=args.session_id,
            drive_root=args.drive_root,
            force=bool(args.force),
        )
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return 0 if (isinstance(result, dict) and result.get("allowed", True)) else 2

    client = MonsterClient.from_registry(args.registry, args.output)
    if args.operation == "status":
        result = client.heartbeat()
    elif args.operation == "progress":
        result = client.get_progress(
            args.monster_id,
            job_id=args.job_id,
            drive_root=args.drive_root,
        )
    elif args.operation == "rig":
        result = client.rig_candidates(args.monster_id, args.input_glb)
    elif args.operation == "train":
        result = client.train_monster_probe(args.monster_id, num_samples=args.samples, epochs=args.epochs)
    elif args.operation == "reexam":
        result = client.reexam_only(args.monster_id, rerender_exam=args.rerender)
    elif args.operation == "animate":
        result = client.generate_actions_batch(
            args.monster_id, args.actions, bake_glb_on_cloud=not args.no_cloud_bake
        )
    elif args.operation == "submit":
        result = client.submit_job(
            args.job_type,
            args.monster_id,
            args.payload,
            idempotency_key=args.idempotency_key,
        )
    elif args.operation == "poll":
        result = client.poll_job(args.job_id)
    elif args.operation == "cancel":
        result = client.cancel_job(args.job_id)
    else:
        raise ValueError(f"Unsupported operation: {args.operation!r}")
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    main()
