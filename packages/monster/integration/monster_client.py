"""Backend/CLI client for the existing Monster Gradio API. No automatic resubmission."""
from __future__ import annotations

import argparse
import json
import os
import re
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = ROOT.parents[1]
DEFAULT_REGISTRY = REPO_ROOT / "var/monster/endpoint_registry.json"
PROTOCOL = json.loads((ROOT / "contracts/protocol.json").read_text())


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

    def shutdown(self, reason="local_scheduler_explicit_shutdown"):
        return self._client.predict(reason, api_name="/shutdown")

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

    def get_progress(self, identity=None, *, job_id=None, drive_root=None):
        norm_mid = monster_id(identity) if identity else ""
        norm_jid = str(job_id or "").strip()
        if self.has_capability("job_progress_query"):
            raw = self._client.predict(norm_mid, norm_jid, api_name="/get_progress")
            return json.loads(raw) if isinstance(raw, str) else raw

        # Try endpoint once in case a newer worker omitted capability metadata, then safely fall back.
        try:
            raw = self._client.predict(norm_mid, norm_jid, api_name="/get_progress")
            return json.loads(raw) if isinstance(raw, str) else raw
        except Exception as exc:
            if not _is_missing_endpoint_error(exc, "/get_progress"):
                raise

        hb = self.heartbeat()
        warnings = [
            "远端 Worker 为旧版本，缺少 /get_progress 分角色/分任务进度查询端点；已安全降级为 heartbeat 遥测回退模式，建议空闲时重跑 Cell 1 + Cell 4 升级 Worker。"
        ]
        if not self.has_capability("reexam_progress"):
            warnings.append("旧版 Worker 缺少复考（reexam_only）实时进度上报与终态保留能力。")

        local_snapshot = None
        if drive_root:
            drv = Path(drive_root).expanduser().resolve()
            candidates: list[Path] = []
            if norm_jid:
                candidates.append(drv / "runtime" / "jobs" / f"{Path(norm_jid).name}.json")
            elif norm_mid:
                candidates.append(drv / "monsters" / norm_mid / "task_progress.json")
            else:
                candidates.append(drv / "runtime" / "current_task_progress.json")
            for p in candidates:
                if p.is_file():
                    try:
                        parsed = json.loads(p.read_text(encoding="utf-8"))
                        if isinstance(parsed, dict):
                            if norm_mid and parsed.get("monster_id") and parsed.get("monster_id") != norm_mid:
                                continue
                            local_snapshot = parsed
                            break
                    except Exception:
                        pass

        return {
            "legacy_worker_fallback": True,
            "monster_id": norm_mid,
            "job_id": norm_jid,
            "worker_status": hb.get("status"),
            "current_job": hb.get("current_job"),
            "idle_timeout_sec": hb.get("idle_timeout_sec"),
            "telemetry": hb.get("telemetry"),
            "local_drive_progress": local_snapshot,
            "heartbeat": hb,
            "capability_warnings": warnings,
        }


def main():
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
    sub.add_parser("shutdown")
    submit = sub.add_parser("submit", help="Submit a non-blocking async job to Worker")
    submit.add_argument("job_type")
    submit.add_argument("monster_id")
    submit.add_argument("--payload", default="{}", help="JSON payload string for the job")
    submit.add_argument("--idempotency-key", default=None, help="Optional idempotency key to prevent duplicate execution")
    poll = sub.add_parser("poll", help="Poll status/result of an async job")
    poll.add_argument("job_id")
    cancel = sub.add_parser("cancel", help="Cancel a queued or running async job")
    cancel.add_argument("job_id")
    args = parser.parse_args()
    if args.operation == "connect":
        result = save_registry(
            args.payload,
            destination=args.registry or DEFAULT_REGISTRY,
            output_dir=args.output,
        )
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return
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
        result = client.shutdown()
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
