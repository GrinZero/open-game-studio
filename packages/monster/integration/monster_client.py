"""Backend/CLI client for the existing Monster Gradio API. No automatic resubmission."""

from __future__ import annotations

import argparse
import contextlib
import importlib.util
import json
import os
import re
import secrets
import sys
import threading
import time
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

try:
    import fcntl
except ImportError:  # pragma: no cover - non-POSIX fallback
    fcntl = None  # type: ignore[assignment]

ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = ROOT.parents[1]
DEFAULT_REGISTRY = REPO_ROOT / "var/monster/endpoint_registry.json"
DEFAULT_OUTPUT_DIR = (REPO_ROOT / "var/monster/downloads").resolve()
DEFAULT_INTENT_LEDGER = REPO_ROOT / "var/monster/job_intents.json"
DEFAULT_CAPABILITY_CACHE = REPO_ROOT / "var/monster/worker_capability_cache.json"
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
    data = (
        parse_pairing_payload(payload)
        if isinstance(payload, str)
        else {**payload, "username": payload.get("username") or "monster"}
    )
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


def _resolve_controlled_state_paths(
    output_dir: Path,
    *,
    intent_ledger_path: Path | str | None = None,
    capability_cache_path: Path | str | None = None,
) -> tuple[Path, Path]:
    """Resolves controlled local paths for intent ledger & capability cache (never storing credentials)."""
    if intent_ledger_path:
        ledger_p = Path(intent_ledger_path).expanduser().resolve()
    elif os.environ.get("MONSTER_INTENT_LEDGER"):
        ledger_p = Path(os.environ["MONSTER_INTENT_LEDGER"]).expanduser().resolve()
    elif output_dir.resolve() != DEFAULT_OUTPUT_DIR:
        ledger_p = output_dir.resolve() / ".monster_state" / "job_intents.json"
    else:
        ledger_p = DEFAULT_INTENT_LEDGER.resolve()

    if capability_cache_path:
        cap_p = Path(capability_cache_path).expanduser().resolve()
    elif os.environ.get("MONSTER_CAPABILITY_CACHE"):
        cap_p = Path(os.environ["MONSTER_CAPABILITY_CACHE"]).expanduser().resolve()
    elif intent_ledger_path:
        cap_p = ledger_p.parent / "worker_capability_cache.json"
    elif output_dir.resolve() != DEFAULT_OUTPUT_DIR:
        cap_p = output_dir.resolve() / ".monster_state" / "worker_capability_cache.json"
    else:
        cap_p = DEFAULT_CAPABILITY_CACHE.resolve()
    return ledger_p, cap_p


_STATE_THREAD_LOCKS_GUARD = threading.Lock()
_STATE_THREAD_LOCKS: dict[str, threading.Lock] = {}


def _get_state_thread_lock(path: Path) -> threading.Lock:
    key = str(path.resolve(strict=False))
    with _STATE_THREAD_LOCKS_GUARD:
        lock = _STATE_THREAD_LOCKS.get(key)
        if lock is None:
            lock = threading.Lock()
            _STATE_THREAD_LOCKS[key] = lock
        return lock


@contextlib.contextmanager
def _interprocess_file_lock(target_path: Path):
    """Thread + inter-process fcntl.flock critical section for transactional local state files (P1-1)."""
    tlock = _get_state_thread_lock(target_path)
    lock_file = target_path.with_name(f".{target_path.name}.lock")
    with tlock:
        lock_file.parent.mkdir(parents=True, exist_ok=True)
        fh = open(lock_file, "a+", encoding="utf-8")
        try:
            if fcntl is not None:
                fcntl.flock(fh.fileno(), fcntl.LOCK_EX)
            yield
        finally:
            try:
                if fcntl is not None:
                    fcntl.flock(fh.fileno(), fcntl.LOCK_UN)
            finally:
                fh.close()


class _ReadOnlyPollUnsupportedError(RuntimeError):
    """Raised when a legacy Worker lacks readonly_job_query and cannot be polled without cancel side effects (P0-2)."""


class _MissingEndpointError(RuntimeError):
    """Raised when a remote Worker confirms an endpoint does not exist (recorded in boot cache)."""

    def __init__(self, api_name: str, boot_key: str, cause: BaseException | None = None) -> None:
        self.api_name = api_name
        self.boot_key = boot_key
        self.cause = cause
        super().__init__(f"Missing remote endpoint {api_name} for {boot_key}")


class _CachedMissingEndpointError(_MissingEndpointError):
    """Raised without making any network call when an endpoint is already cached missing for this boot."""


ALLOWED_INTENT_STATUSES = frozenset(
    {
        "pending_submit",
        "submitted",
        "response_lost",
        "conflict",
        "rejected",
        "observed_terminal",
    }
)
ALLOWED_SUBMIT_ERROR_CODES = frozenset(
    {
        "transport_timeout",
        "connection_error",
        "missing_endpoint",
        "idempotency_conflict",
        "queue_full",
        "worker_shutting_down",
        "worker_non_exclusive_read_only",
        "worker_ownership_unverified",
        "idempotency_index_unverified",
        "persistence_failed",
        "rejected",
        "transport_error",
        "unknown_error",
    }
)
ALLOWED_INTENT_FIELDS = frozenset(
    {
        "intent_id",
        "status",
        "job_type",
        "monster_id",
        "project_id",
        "character_id",
        "run_id",
        "node_id",
        "attempt_id",
        "job_id",
        "worker_boot_id",
        "expected_boot_id",
        "conflict_existing_job_id",
        "idempotency_key",
        "payload_digest",
        "input_fingerprint",
        "protocol_version",
        "task_version",
        "registry_ref",
        "created_at",
        "created_unix",
        "updated_at",
        "updated_unix",
        "last_observed_status",
        "last_observed_stage",
        "last_observed_review_status",
        "last_observed_unix",
        "submit_error_type",
        "submit_error_code",
    }
)


def _classify_exception_error_code(exc: BaseException) -> tuple[str, str]:
    """Maps an exception to controlled (error_type, error_code) WITHOUT ever storing raw exception text (P0-3)."""
    etype = type(exc).__name__
    if isinstance(exc, _MissingEndpointError):
        return etype, "missing_endpoint"
    if isinstance(exc, TimeoutError):
        return etype, "transport_timeout"
    if isinstance(exc, ConnectionError):
        return etype, "connection_error"
    msg = str(exc).lower()
    if "timed out" in msg or "timeout" in msg:
        return etype, "transport_timeout"
    if any(k in msg for k in ("connection", "unreachable", "disconnected", "refused", "reset")):
        return etype, "connection_error"
    if _is_missing_endpoint_error(exc, "/submit_job"):
        return etype, "missing_endpoint"
    return etype, "transport_error" if _is_transient_transport_error(exc) else "unknown_error"


def _classify_response_error_code(response: dict[str, Any]) -> str:
    raw_err = str(response.get("error") or "").strip().lower()
    if raw_err in ALLOWED_SUBMIT_ERROR_CODES:
        return raw_err
    if response.get("http_status") == 409 or raw_err == "idempotency_conflict":
        return "idempotency_conflict"
    if response.get("http_status") == 429 or raw_err == "queue_full":
        return "queue_full"
    return "rejected"


def _derive_drive_root_from_registry_path(registry_path: Path | str | None) -> str | None:
    """Derives verified local Drive/runtime root directory from an authenticated local endpoint_registry.json path (P1-5)."""
    if not registry_path:
        return None
    try:
        rp = Path(registry_path).expanduser().resolve()
        if rp.parent.name == "runtime":
            candidate = rp.parent.parent
            if candidate.is_dir() and (
                (rp.parent / "jobs").is_dir()
                or (rp.parent / "jobs_index.json").is_file()
                or (rp.parent / "jobs_index.jsonl").is_file()
            ):
                return str(candidate)
    except Exception:
        pass
    return None


def _sanitize_registry_ref(registry: dict[str, Any], registry_path: Path | str | None = None) -> dict[str, Any]:
    """Builds a strictly credential-free connection reference (ZERO token/password/username/query/path/raw registry) (P0-3)."""
    url_raw = str(registry.get("url") or "").strip()
    parts = urlsplit(url_raw)
    scheme = parts.scheme if parts.scheme in ("http", "https") else ""
    host = parts.hostname or ""
    port = parts.port
    ref: dict[str, Any] = {
        "endpoint_scheme": scheme,
        "endpoint_host": host,
        "endpoint_port": port,
    }
    derived_drive = _derive_drive_root_from_registry_path(registry_path)
    if derived_drive:
        ref["drive_root_hint"] = derived_drive
    return ref


def _sanitize_intent_entry(entry: dict[str, Any]) -> dict[str, Any]:
    """Strict field whitelist filter enforced before writing ANY intent to disk (P0-3)."""
    clean: dict[str, Any] = {}
    for k in ALLOWED_INTENT_FIELDS:
        if k not in entry:
            continue
        val = entry[k]
        if k == "status":
            clean[k] = val if val in ALLOWED_INTENT_STATUSES else "pending_submit"
        elif k == "submit_error_code":
            clean[k] = val if (val is None or val in ALLOWED_SUBMIT_ERROR_CODES) else "unknown_error"
        elif k == "submit_error_type":
            clean[k] = str(val)[:64] if val is not None else None
        elif k == "registry_ref" and isinstance(val, dict):
            ref_clean: dict[str, Any] = {
                "endpoint_scheme": str(val.get("endpoint_scheme") or "")[:16],
                "endpoint_host": str(val.get("endpoint_host") or "")[:255],
                "endpoint_port": int(val["endpoint_port"]) if isinstance(val.get("endpoint_port"), int) else None,
            }
            if val.get("drive_root_hint"):
                ref_clean["drive_root_hint"] = str(val["drive_root_hint"])
            clean[k] = ref_clean
        else:
            clean[k] = val
    return clean


def _is_transient_transport_error(exc: BaseException) -> bool:
    if isinstance(exc, _MissingEndpointError):
        return False
    if isinstance(exc, (TimeoutError, ConnectionError, OSError)):
        return True
    msg = str(exc).lower()
    markers = (
        "timed out",
        "timeout",
        "connection refused",
        "connection reset",
        "connection aborted",
        "temporarily unavailable",
        "remote disconnected",
        "bad gateway",
        "service unavailable",
        "gateway timeout",
        "502",
        "503",
        "504",
        "network is unreachable",
    )
    return any(m in msg for m in markers)


def _call_with_graded_backoff(
    fn: Any,
    *,
    max_retries: int = 2,
    backoff_base: float = 0.05,
    sleep_fn: Any = time.sleep,
) -> tuple[Any, dict[str, Any]]:
    """Executes a strictly read-only call with graded backoff on transient transport errors only."""
    attempts = 0
    delays: list[float] = []
    max_r = max(0, int(max_retries))
    base = max(0.0, float(backoff_base))
    while True:
        attempts += 1
        try:
            res = fn()
            return res, {"attempts": attempts, "retries": attempts - 1, "backoff_delays_sec": delays}
        except Exception as exc:
            summary = {"attempts": attempts, "retries": attempts - 1, "backoff_delays_sec": list(delays)}
            if attempts > max_r or not _is_transient_transport_error(exc):
                try:
                    setattr(exc, "_retry_summary", summary)
                except Exception:
                    pass
                raise
            delay = round(min(2.0, base * (2 ** (attempts - 1))), 4)
            delays.append(delay)
            if delay > 0:
                sleep_fn(delay)


def _compute_boot_cache_key(heartbeat: dict[str, Any] | None, *, host_hint: str = "") -> str:
    hb = heartbeat or {}
    boot_id = str(hb.get("worker_boot_id") or "").strip()
    if boot_id:
        return f"boot:{boot_id}"
    started = str(hb.get("started_at") or hb.get("release_id") or "").strip()
    return f"legacy:{host_hint or 'unknown'}:{started or 'no_boot'}"


class _WorkerCapabilityCache:
    """Persisted boot-keyed capability & missing-endpoint cache with inter-process file locking (P1-1/P1-7)."""

    MAX_ENTRIES = 128

    def __init__(self, path: Path) -> None:
        self.path = Path(path).expanduser().resolve()

    def _load_unlocked(self) -> dict[str, Any]:
        tp = _load_shared_task_progress()
        data, _ = tp.read_json_with_diagnostics(self.path)
        if isinstance(data, dict) and isinstance(data.get("entries"), dict):
            return data
        return {"schema_version": 1, "entries": {}}

    def _save_unlocked(self, data: dict[str, Any]) -> bool:
        tp = _load_shared_task_progress()
        entries = data.get("entries") or {}
        if len(entries) > self.MAX_ENTRIES:
            ordered = sorted(
                entries.items(), key=lambda kv: float((kv[1] or {}).get("updated_unix") or 0.0), reverse=True
            )
            data["entries"] = dict(ordered[: self.MAX_ENTRIES])
        data["updated_unix"] = time.time()
        ok = bool(tp.atomic_write_json(self.path, data))
        if ok:
            try:
                self.path.chmod(0o600)
            except OSError:
                pass
        return ok

    def get_entry(self, boot_key: str) -> dict[str, Any] | None:
        try:
            with _interprocess_file_lock(self.path):
                data = self._load_unlocked()
                entry = data["entries"].get(boot_key)
                return dict(entry) if isinstance(entry, dict) else None
        except OSError:
            return None

    def get_missing_endpoints(self, boot_key: str) -> set[str]:
        entry = self.get_entry(boot_key)
        if not entry:
            return set()
        return {str(ep) for ep in (entry.get("missing_endpoints") or []) if str(ep).strip()}

    def record_boot_capabilities(
        self,
        boot_key: str,
        *,
        worker_boot_id: str,
        capabilities: dict[str, Any],
        missing_endpoints: set[str] | None = None,
        host_hint: str = "",
    ) -> dict[str, Any]:
        safe_caps = {
            str(k): v
            for k, v in (capabilities or {}).items()
            if isinstance(v, (bool, int, float)) or (isinstance(v, str) and len(v) <= 64)
        }
        try:
            with _interprocess_file_lock(self.path):
                data = self._load_unlocked()
                prev = data["entries"].get(boot_key)
                merged_missing = set(prev.get("missing_endpoints") or []) if isinstance(prev, dict) else set()
                if missing_endpoints:
                    merged_missing.update(str(ep) for ep in missing_endpoints if str(ep).startswith("/"))
                entry = {
                    "boot_key": str(boot_key)[:128],
                    "worker_boot_id": str(worker_boot_id)[:128],
                    "capabilities": safe_caps,
                    "missing_endpoints": sorted(merged_missing),
                    "host": str(host_hint)[:255],
                    "updated_unix": time.time(),
                }
                data["entries"][boot_key] = entry
                self._save_unlocked(data)
                return entry
        except OSError:
            return {
                "boot_key": boot_key,
                "worker_boot_id": worker_boot_id,
                "capabilities": safe_caps,
                "missing_endpoints": sorted(missing_endpoints or ()),
            }


class _LocalIntentLedger:
    """Transactional, strict-whitelist local pre-submit intent ledger (ZERO credentials/plaintext) (A6/P0-3/P1-1)."""

    MAX_INTENTS = 500

    def __init__(self, path: Path) -> None:
        self.path = Path(path).expanduser().resolve()

    def _load_strict_unlocked(self) -> dict[str, Any]:
        tp = _load_shared_task_progress()
        res = tp.read_json_detailed(self.path)
        st = res["state"]
        if st == "missing":
            return {"schema_version": 1, "intents": {}, "order": []}
        if st != "ok" or not isinstance(res["data"], dict) or not isinstance(res["data"].get("intents"), dict):
            raise RuntimeError(f"意图账本读取失败 ({st}): {res.get('error') or 'invalid_structure'}")
        data = res["data"]
        order = list(data.get("order") or [])
        if not order:
            order = sorted(
                data["intents"].keys(),
                key=lambda k: float((data["intents"][k] or {}).get("created_unix") or 0.0),
            )
        return {"schema_version": 1, "intents": dict(data["intents"]), "order": order}

    def _save_strict_unlocked(self, data: dict[str, Any]) -> None:
        tp = _load_shared_task_progress()
        intents = {k: _sanitize_intent_entry(v) for k, v in data["intents"].items() if isinstance(v, dict)}
        order = [iid for iid in data["order"] if iid in intents]
        if len(order) > self.MAX_INTENTS:
            drop_ids = order[: len(order) - self.MAX_INTENTS]
            for did in drop_ids:
                intents.pop(did, None)
            order = order[len(order) - self.MAX_INTENTS :]
        payload = {
            "schema_version": 1,
            "intents": intents,
            "order": order,
            "updated_unix": time.time(),
            "updated_at": tp.now_taipei_iso(),
        }
        w_res = tp.atomic_write_json_detailed(self.path, payload)
        if not w_res["ok"]:
            raise RuntimeError(f"意图账本写入失败 ({w_res.get('path')}): {w_res.get('error')}")
        try:
            self.path.chmod(0o600)
        except OSError:
            pass

    def record_pre_submit(
        self,
        *,
        job_type: str,
        monster_id: str,
        idempotency_key: str,
        fingerprint: dict[str, Any],
        expected_boot_id: str,
        registry_ref: dict[str, Any],
        project_id: str | None = None,
        character_id: str | None = None,
        run_id: str | None = None,
        node_id: str | None = None,
        attempt_id: str | None = None,
    ) -> dict[str, Any]:
        """Atomically persists sanitized pre-submit intent under inter-process lock; RAISES on failure (P0-3/P1-1)."""
        tp = _load_shared_task_progress()
        now = time.time()
        intent_id = f"intent_{secrets.token_hex(6)}"
        entry = _sanitize_intent_entry(
            {
                "intent_id": intent_id,
                "status": "pending_submit",
                "job_type": str(job_type).strip(),
                "monster_id": str(monster_id).strip(),
                "project_id": str(project_id).strip() if project_id else None,
                "character_id": str(character_id or monster_id).strip(),
                "run_id": str(run_id).strip() if run_id else None,
                "node_id": str(node_id).strip() if node_id else None,
                "attempt_id": str(attempt_id).strip() if attempt_id else None,
                "job_id": None,
                "worker_boot_id": str(expected_boot_id or "").strip(),
                "expected_boot_id": str(expected_boot_id or "").strip(),
                "idempotency_key": str(idempotency_key).strip(),
                "payload_digest": fingerprint["payload_digest"],
                "input_fingerprint": fingerprint["input_fingerprint"],
                "protocol_version": fingerprint["protocol_version"],
                "task_version": fingerprint["task_version"],
                "registry_ref": dict(registry_ref),
                "created_at": tp.now_taipei_iso(),
                "created_unix": now,
                "updated_at": tp.now_taipei_iso(),
                "updated_unix": now,
                "last_observed_status": None,
                "last_observed_stage": None,
                "last_observed_unix": None,
                "submit_error_type": None,
                "submit_error_code": None,
            }
        )
        try:
            with _interprocess_file_lock(self.path):
                data = self._load_strict_unlocked()
                data["intents"][intent_id] = entry
                data["order"].append(intent_id)
                self._save_strict_unlocked(data)
        except Exception as exc:
            raise RuntimeError(f"发起提交前意图账本持久化失败，已阻断 /submit_job 调用: {type(exc).__name__}") from exc
        return dict(entry)

    def record_submit_response(
        self,
        intent_id: str,
        response: Any,
        *,
        live_boot_id: str = "",
    ) -> dict[str, Any] | None:
        tp = _load_shared_task_progress()
        with _interprocess_file_lock(self.path):
            data = self._load_strict_unlocked()
            entry = data["intents"].get(intent_id)
            if not isinstance(entry, dict):
                return None
            now = time.time()
            if isinstance(response, dict):
                if response.get("error") == "idempotency_conflict" or response.get("http_status") == 409:
                    entry["status"] = "conflict"
                    entry["conflict_existing_job_id"] = response.get("existing_job_id")
                    entry["submit_error_type"] = "IdempotencyConflict"
                    entry["submit_error_code"] = "idempotency_conflict"
                elif response.get("status") == "rejected" or response.get("error") in (
                    "queue_full",
                    "worker_shutting_down",
                    "worker_non_exclusive_read_only",
                    "worker_ownership_unverified",
                    "idempotency_index_unverified",
                    "persistence_failed",
                ):
                    entry["status"] = "rejected"
                    entry["submit_error_type"] = "SubmitRejected"
                    entry["submit_error_code"] = _classify_response_error_code(response)
                else:
                    entry["status"] = "submitted"
                    if response.get("job_id"):
                        entry["job_id"] = str(response["job_id"]).strip()
                    resp_boot = str(response.get("worker_boot_id") or live_boot_id or "").strip()
                    if resp_boot:
                        entry["worker_boot_id"] = resp_boot
                    if response.get("attempt") is not None and not entry.get("attempt_id"):
                        entry["attempt_id"] = str(response["attempt"])
                    entry["last_observed_status"] = response.get("status")
                    entry["last_observed_stage"] = response.get("stage")
                    entry["last_observed_unix"] = now
                    entry["submit_error_type"] = None
                    entry["submit_error_code"] = None
            entry["updated_at"] = tp.now_taipei_iso()
            entry["updated_unix"] = now
            data["intents"][intent_id] = _sanitize_intent_entry(entry)
            self._save_strict_unlocked(data)
            return dict(data["intents"][intent_id])

    def record_submit_error(self, intent_id: str, exc: BaseException) -> dict[str, Any] | None:
        tp = _load_shared_task_progress()
        err_type, err_code = _classify_exception_error_code(exc)
        try:
            with _interprocess_file_lock(self.path):
                data = self._load_strict_unlocked()
                entry = data["intents"].get(intent_id)
                if not isinstance(entry, dict):
                    return None
                now = time.time()
                entry["status"] = "response_lost"
                entry["submit_error_type"] = err_type
                entry["submit_error_code"] = err_code
                entry["updated_at"] = tp.now_taipei_iso()
                entry["updated_unix"] = now
                data["intents"][intent_id] = _sanitize_intent_entry(entry)
                self._save_strict_unlocked(data)
                return dict(data["intents"][intent_id])
        except Exception:
            return None

    def record_observation(
        self,
        intent_id: str,
        *,
        job_id: str | None = None,
        worker_boot_id: str | None = None,
        status: str | None = None,
        stage: str | None = None,
        review_status: str | None = None,
        recovered: bool = False,
    ) -> dict[str, Any] | None:
        tp = _load_shared_task_progress()
        with _interprocess_file_lock(self.path):
            data = self._load_strict_unlocked()
            entry = data["intents"].get(intent_id)
            if not isinstance(entry, dict):
                return None
            now = time.time()
            if job_id and not entry.get("job_id"):
                entry["job_id"] = str(job_id).strip()
            if worker_boot_id and not entry.get("worker_boot_id"):
                entry["worker_boot_id"] = str(worker_boot_id).strip()
            if status:
                entry["last_observed_status"] = str(status).strip()
                if status in tp.TERMINAL_STATUSES:
                    entry["status"] = "observed_terminal"
                elif recovered:
                    entry["status"] = "submitted"
            if stage:
                entry["last_observed_stage"] = str(stage).strip()
            if review_status:
                entry["last_observed_review_status"] = str(review_status).strip()
            entry["last_observed_unix"] = now
            entry["updated_at"] = tp.now_taipei_iso()
            entry["updated_unix"] = now
            data["intents"][intent_id] = _sanitize_intent_entry(entry)
            self._save_strict_unlocked(data)
            return dict(data["intents"][intent_id])

    def find_by_id(self, intent_id: str) -> dict[str, Any] | None:
        try:
            with _interprocess_file_lock(self.path):
                data = self._load_strict_unlocked()
        except Exception:
            return None
        found = data["intents"].get(str(intent_id).strip())
        return dict(found) if isinstance(found, dict) else None

    def find_latest(
        self,
        *,
        intent_id: str | None = None,
        job_id: str | None = None,
        idempotency_key: str | None = None,
        project_id: str | None = None,
        character_id: str | None = None,
        monster_id: str | None = None,
        run_id: str | None = None,
        node_id: str | None = None,
    ) -> dict[str, Any] | None:
        try:
            with _interprocess_file_lock(self.path):
                data = self._load_strict_unlocked()
        except Exception:
            return None
        intents = data["intents"]
        if intent_id:
            found = intents.get(str(intent_id).strip())
            return dict(found) if isinstance(found, dict) else None
        for iid in reversed(data["order"]):
            entry = intents.get(iid)
            if not isinstance(entry, dict):
                continue
            if job_id and str(entry.get("job_id") or "").strip() != str(job_id).strip():
                continue
            if idempotency_key and str(entry.get("idempotency_key") or "").strip() != str(idempotency_key).strip():
                continue
            if project_id and str(entry.get("project_id") or "").strip() != str(project_id).strip():
                continue
            if (
                character_id
                and str(entry.get("character_id") or entry.get("monster_id") or "").strip() != str(character_id).strip()
            ):
                continue
            if monster_id and str(entry.get("monster_id") or "").strip() != str(monster_id).strip():
                continue
            if run_id and str(entry.get("run_id") or "").strip() != str(run_id).strip():
                continue
            if node_id and str(entry.get("node_id") or "").strip() != str(node_id).strip():
                continue
            return dict(entry)
        return None


def _read_disk_job_by_idempotency(
    job_type: str,
    monster_id: str,
    idempotency_key: str,
    *,
    drive_root: Path | None = None,
    work_root: Path | None = None,
) -> tuple[dict[str, Any] | None, list[dict[str, Any]]]:
    """Strictly read-only lookup of a persisted job via local/Drive index + binary-safe JSONL delta + single job file (A6/P1-4)."""
    tp = _load_shared_task_progress()
    evidence: list[dict[str, Any]] = []
    roots = [r for r in (work_root, drive_root) if r is not None]
    if not roots:
        return None, evidence
    comp = f"{job_type}::{monster_id}::{idempotency_key}"
    matched_jid: str | None = None
    for root in roots:
        idx_p = root / "runtime" / "jobs_index.json"
        data, _ = tp.read_json_with_diagnostics(idx_p)
        if isinstance(data, dict):
            idem_map = data.get("idempotency") or {}
            if isinstance(idem_map, dict) and comp in idem_map:
                matched_jid = str(idem_map[comp]).strip()
                evidence.append(
                    {"source": "local_or_drive_index", "ok": True, "path": str(idx_p), "job_id": matched_jid}
                )
                break
        delta_p = root / "runtime" / "jobs_index.jsonl"
        valid_evts, had_corrupt, existed = tp.iter_valid_jsonl_records(delta_p)
        if existed and had_corrupt:
            evidence.append(
                {
                    "source": "local_or_drive_index_delta",
                    "ok": True,
                    "path": str(delta_p),
                    "warning": "truncated_or_corrupt_tail_skipped",
                }
            )
        for evt in reversed(valid_evts):
            if evt.get("comp_key") == comp and evt.get("job_id"):
                matched_jid = str(evt["job_id"]).strip()
                evidence.append(
                    {"source": "local_or_drive_index_delta", "ok": True, "path": str(delta_p), "job_id": matched_jid}
                )
                break
        if matched_jid:
            break
    if not matched_jid:
        return None, evidence
    cands: list[dict[str, Any]] = []
    safe_jid = Path(matched_jid).name
    for p in tp.dedupe_paths_preserve_order([r / "runtime" / "jobs" / f"{safe_jid}.json" for r in roots]):
        data, _ = tp.read_json_with_diagnostics(p)
        if data:
            cands.append(data)
    if not cands:
        return None, evidence
    sel = tp.select_authoritative_job_record(cands, job_id=matched_jid)
    rec = sel.get("record")
    if isinstance(rec, dict):
        evidence.append(
            {"source": "local_or_drive_job_file", "ok": True, "job_id": matched_jid, "status": rec.get("status")}
        )
        return rec, evidence
    return None, evidence


def _evaluate_recovery_consistency(
    *,
    intent: dict[str, Any] | None,
    auth_job: dict[str, Any] | None,
    req_project_id: str | None = None,
    req_character_id: str | None = None,
    req_monster_id: str | None = None,
    req_run_id: str | None = None,
    req_node_id: str | None = None,
    req_job_id: str | None = None,
    req_idempotency_key: str | None = None,
) -> list[str]:
    """Unified strict consistency & mapping-drift validator shared by online and offline recovery (P1-6).

    Distinguishes workbench `character_id` from Worker `monster_id` using the intent's recorded mapping,
    and checks explicit filters, intent fields, and remote/disk job identity/idempotency/fingerprint.
    """
    drift: list[str] = []
    if intent is not None:
        in_proj = str(intent.get("project_id") or "").strip()
        in_cid = str(intent.get("character_id") or "").strip()
        in_mid = str(intent.get("monster_id") or "").strip()
        in_run = str(intent.get("run_id") or "").strip()
        in_node = str(intent.get("node_id") or "").strip()
        in_jid = str(intent.get("job_id") or "").strip()
        in_idem = str(intent.get("idempotency_key") or "").strip()
        in_jtype = str(intent.get("job_type") or "").strip()
        in_fp = str(intent.get("input_fingerprint") or "").strip()
        in_digest = str(intent.get("payload_digest") or "").strip()

        if req_project_id and in_proj and req_project_id != in_proj:
            drift.append(f"project_id_drift:requested={req_project_id}:intent={in_proj}")
        if req_character_id and in_cid and req_character_id != in_cid:
            drift.append(f"character_id_drift:requested={req_character_id}:intent={in_cid}")
        if req_monster_id and in_mid and req_monster_id != in_mid:
            drift.append(f"monster_id_drift:requested={req_monster_id}:intent={in_mid}")
        if req_run_id and in_run and req_run_id != in_run:
            drift.append(f"run_id_drift:requested={req_run_id}:intent={in_run}")
        if req_node_id and in_node and req_node_id != in_node:
            drift.append(f"node_id_drift:requested={req_node_id}:intent={in_node}")
        if req_idempotency_key and in_idem and req_idempotency_key != in_idem:
            drift.append(f"idempotency_key_drift:requested={req_idempotency_key}:intent={in_idem}")
        if req_job_id and in_jid and req_job_id != in_jid:
            drift.append(f"job_id_drift:requested={req_job_id}:intent={in_jid}")

        if auth_job is not None:
            rem_jid = str(auth_job.get("job_id") or "").strip()
            rem_mid = str(auth_job.get("monster_id") or "").strip()
            rem_jtype = str(auth_job.get("job_type") or "").strip()
            rem_idem = str(auth_job.get("idempotency_key") or "").strip()
            rem_fp = str(auth_job.get("input_fingerprint") or "").strip()
            rem_digest = str(auth_job.get("payload_digest") or "").strip()

            if in_jid and rem_jid and rem_jid != in_jid:
                drift.append(f"intent_job_id_drift:intent={in_jid}:remote={rem_jid}")
            if in_mid and rem_mid and rem_mid != in_mid:
                drift.append(f"intent_monster_drift:intent={in_mid}:remote={rem_mid}")
            if in_jtype and rem_jtype and rem_jtype != in_jtype:
                drift.append(f"intent_job_type_drift:intent={in_jtype}:remote={rem_jtype}")
            # CRITICAL P1-6: Never let a response-lost intent (in_jid="") bind to another job with a different or missing idempotency_key!
            if in_idem:
                if rem_idem and rem_idem != in_idem:
                    drift.append(f"intent_idempotency_key_drift:intent={in_idem}:remote={rem_idem}")
                elif not in_jid and not rem_idem:
                    drift.append(f"intent_idempotency_key_unverified:intent={in_idem}:remote=missing")
            if in_fp and rem_fp and rem_fp != in_fp:
                drift.append(f"input_fingerprint_drift:intent={in_fp}:remote={rem_fp}")
            elif in_digest and rem_digest and rem_digest != in_digest:
                drift.append(f"payload_digest_drift:intent={in_digest}:remote={rem_digest}")

    if auth_job is not None:
        rem_jid = str(auth_job.get("job_id") or "").strip()
        rem_mid = str(auth_job.get("monster_id") or "").strip()
        rem_idem = str(auth_job.get("idempotency_key") or "").strip()
        if req_job_id and rem_jid and rem_jid != req_job_id:
            drift.append(f"job_id_drift:requested={req_job_id}:remote={rem_jid}")
        if req_monster_id and rem_mid and rem_mid != req_monster_id:
            drift.append(f"monster_id_drift:requested={req_monster_id}:remote={rem_mid}")
        if req_idempotency_key and rem_idem and rem_idem != req_idempotency_key:
            drift.append(f"idempotency_key_drift:requested={req_idempotency_key}:remote={rem_idem}")
        # Only compare workbench character_id directly to remote monster_id when NO intent mapping exists!
        if intent is None and req_character_id and rem_mid and rem_mid != req_character_id:
            drift.append(f"character_id_drift:requested={req_character_id}:remote={rem_mid}")

    return list(dict.fromkeys(drift))


def _read_disk_job_by_id(
    job_id: str,
    *,
    drive_root: Path | None = None,
    work_root: Path | None = None,
) -> tuple[dict[str, Any] | None, list[dict[str, Any]]]:
    tp = _load_shared_task_progress()
    evidence: list[dict[str, Any]] = []
    roots = [r for r in (work_root, drive_root) if r is not None]
    if not roots or not job_id:
        return None, evidence
    safe_jid = Path(str(job_id).strip()).name
    cands: list[dict[str, Any]] = []
    for p in tp.dedupe_paths_preserve_order([r / "runtime" / "jobs" / f"{safe_jid}.json" for r in roots]):
        data, err = tp.read_json_with_diagnostics(p)
        if data:
            cands.append(data)
        elif err:
            evidence.append({"source": "local_or_drive_job_file", "ok": False, "path": str(p), "error": err})
    if not cands:
        return None, evidence
    sel = tp.select_authoritative_job_record(cands, job_id=str(job_id).strip())
    rec = sel.get("record")
    if isinstance(rec, dict):
        evidence.append(
            {
                "source": "local_or_drive_job_file",
                "ok": True,
                "job_id": str(job_id).strip(),
                "status": rec.get("status"),
            }
        )
        return rec, evidence
    return None, evidence


class MonsterClient:
    def __init__(
        self,
        registry,
        output_dir,
        *,
        client_factory=None,
        file_handler=None,
        intent_ledger_path=None,
        capability_cache_path=None,
        registry_path_hint=None,
    ):
        url = urlsplit(registry.get("url", ""))
        if (
            url.scheme not in {"http", "https"}
            or not url.hostname
            or url.username
            or url.password
            or url.query
            or url.fragment
        ):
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
        self._registry_ref = _sanitize_registry_ref(registry, registry_path_hint)
        ledger_p, cap_p = _resolve_controlled_state_paths(
            self.output_dir,
            intent_ledger_path=intent_ledger_path,
            capability_cache_path=capability_cache_path,
        )
        self.intent_ledger_path = ledger_p
        self.capability_cache_path = cap_p
        self._intent_ledger = _LocalIntentLedger(ledger_p)
        self._capability_cache = _WorkerCapabilityCache(cap_p)
        self._client = client_factory(
            registry["url"],
            auth=(registry["username"], registry["token"]),
            download_files=str(self.output_dir),
            verbose=False,
        )
        self._missing_endpoints_by_boot: dict[str, set[str]] = {}
        self._last_heartbeat: dict[str, Any] = {}
        # Live handshake, not the potentially stale registry, establishes compatibility.
        status = self.heartbeat()
        if status.get("protocol_version") != PROTOCOL["protocol_version"]:
            raise ValueError("Incompatible Monster Worker; deploy the migrated release and reconnect")

    @property
    def boot_cache_key(self) -> str:
        reg_ref = getattr(self, "_registry_ref", None) or {}
        last_hb = getattr(self, "_last_heartbeat", None) or {}
        return _compute_boot_cache_key(
            last_hb,
            host_hint=str(reg_ref.get("endpoint_host") or ""),
        )

    @property
    def capabilities(self) -> dict[str, Any]:
        last_hb = getattr(self, "_last_heartbeat", None) or {}
        caps = last_hb.get("worker_capabilities")
        return dict(caps) if isinstance(caps, dict) else {}

    def has_capability(self, name: str) -> bool:
        return bool(self.capabilities.get(name))

    def _hydrate_missing_endpoints_for_boot(self, boot_key: str) -> set[str]:
        missing_map = getattr(self, "_missing_endpoints_by_boot", None)
        if missing_map is None:
            missing_map = {}
            self._missing_endpoints_by_boot = missing_map
        mem = missing_map.setdefault(boot_key, set())
        cap_cache = getattr(self, "_capability_cache", None)
        if cap_cache is not None:
            mem.update(cap_cache.get_missing_endpoints(boot_key))
        return mem

    def _record_missing_endpoint(self, boot_key: str, api_name: str) -> None:
        missing_map = getattr(self, "_missing_endpoints_by_boot", None)
        if missing_map is None:
            missing_map = {}
            self._missing_endpoints_by_boot = missing_map
        mem = missing_map.setdefault(boot_key, set())
        mem.add(api_name)
        cap_cache = getattr(self, "_capability_cache", None)
        if cap_cache is not None:
            reg_ref = getattr(self, "_registry_ref", None) or {}
            last_hb = getattr(self, "_last_heartbeat", None) or {}
            cap_cache.record_boot_capabilities(
                boot_key,
                worker_boot_id=str(last_hb.get("worker_boot_id") or ""),
                capabilities=self.capabilities,
                missing_endpoints=mem,
                host_hint=str(reg_ref.get("endpoint_host") or ""),
            )

    @classmethod
    def from_registry(cls, registry_path=None, output_dir=None, **kwargs):
        resolved = discover_registry_path(registry_path)
        return cls(
            json.loads(resolved.read_text(encoding="utf-8")),
            output_dir or DEFAULT_OUTPUT_DIR,
            registry_path_hint=resolved,
            **kwargs,
        )

    def heartbeat(self):
        status = json.loads(self._client.predict(api_name="/heartbeat"))
        self._last_heartbeat = status
        boot_key = self.boot_cache_key
        cached_missing = self._hydrate_missing_endpoints_for_boot(boot_key)
        cap_cache = getattr(self, "_capability_cache", None)
        if cap_cache is not None:
            self._last_heartbeat_cache_hit = cap_cache.get_entry(boot_key) is not None
            reg_ref = getattr(self, "_registry_ref", None) or {}
            cap_cache.record_boot_capabilities(
                boot_key,
                worker_boot_id=str(status.get("worker_boot_id") or ""),
                capabilities=dict(status.get("worker_capabilities") or {}),
                missing_endpoints=cached_missing,
                host_hint=str(reg_ref.get("endpoint_host") or ""),
            )
        else:
            self._last_heartbeat_cache_hit = False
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
            raise ValueError(
                "Worker lacks reviewed orientation protection; upgrade the Worker release before rig generation"
            )
        uploaded = self._upload(input_glb, ".glb") if input_glb else None
        return self._client.predict(
            identity,
            uploaded,
            run_auto_audit,
            api_name="/rig_candidates",
        )

    def train_monster_probe(
        self,
        identity,
        *,
        custom_blend=None,
        custom_meta_json=None,
        num_samples=5000,
        epochs=15,
        auto_shutdown_after=False,
    ):
        identity = monster_id(identity)
        if type(num_samples) is not int or num_samples <= 0 or type(epochs) is not int or epochs <= 0:
            raise ValueError("num_samples and epochs must be positive integers")
        return self._client.predict(
            identity,
            self._upload(custom_blend, ".blend") if custom_blend else None,
            custom_meta_json,
            num_samples,
            epochs,
            auto_shutdown_after,
            api_name="/train_monster_probe",
        )

    def reexam_only(self, identity, *, rerender_exam=False, auto_shutdown_after=False):
        identity = monster_id(identity)
        return self._client.predict(
            identity,
            bool(rerender_exam),
            bool(auto_shutdown_after),
            api_name="/reexam_only",
        )

    def generate_actions_batch(self, identity, actions, *, bake_glb_on_cloud=True, auto_shutdown_after=False):
        identity = monster_id(identity)
        if not isinstance(actions, str) or not actions.strip():
            raise ValueError("At least one action is required")
        # Keep the runtime alive until callers have downloaded and adopted the bundle.
        return self._client.predict(
            identity, actions, bool(bake_glb_on_cloud), bool(auto_shutdown_after), api_name="/generate_actions_batch"
        )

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
                blockers.append(
                    f"远端 Worker 仍有活动作业 (active_job_count={hb.get('active_job_count')})，禁止直接关机。"
                )
            if int(hb.get("queued_job_count") or 0) > 0:
                blockers.append(
                    f"远端 Worker 仍有排队任务 (queued_job_count={hb.get('queued_job_count')})，禁止直接关机。"
                )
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
                    blockers.append(
                        f"读取会话租约文件失败 ({lp}): {type(exc).__name__}: {exc}，无法确认无其他会话，拒绝关机。"
                    )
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
                        blockers.append(
                            f"发现其他活跃会话租约 {sid_k} (monster={sinfo.get('monster_id')})，禁止直接关机。"
                        )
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
        if self.has_capability("verified_shutdown") and not (
            isinstance(reason, str) and reason.strip().startswith("{")
        ):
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
            parsed.setdefault(
                "termination_state", "terminating" if parsed.get("status") == "TERMINATING" else "unverified"
            )
            parsed.setdefault("verified_terminated", False)
            return parsed
        return raw

    def _predict_endpoint(self, api_name: str, *args: Any) -> Any:
        """Centralized RPC wrapper sharing boot-keyed missing-endpoint cache across all top-level & nested calls (P1-7)."""
        boot_key = self.boot_cache_key
        known_missing = self._hydrate_missing_endpoints_for_boot(boot_key)
        if api_name in known_missing:
            raise _CachedMissingEndpointError(api_name, boot_key)
        try:
            return self._client.predict(*args, api_name=api_name)
        except Exception as exc:
            if _is_missing_endpoint_error(exc, api_name):
                self._record_missing_endpoint(boot_key, api_name)
                raise _MissingEndpointError(api_name, boot_key, exc) from exc
            raise

    def submit_job(
        self,
        job_type,
        identity,
        payload=None,
        *,
        idempotency_key=None,
        project_id=None,
        character_id=None,
        run_id=None,
        node_id=None,
        attempt_id=None,
    ):
        identity = monster_id(identity)
        if not isinstance(job_type, str) or not job_type.strip():
            raise ValueError("job_type must be a non-empty string")
        norm_type = job_type.strip()
        if isinstance(payload, str):
            payload_obj = json.loads(payload) if payload.strip() else {}
            if not isinstance(payload_obj, dict):
                raise ValueError("payload must decode to a JSON object")
        else:
            payload_obj = dict(payload or {})
        eff_idem = str(
            idempotency_key or payload_obj.get("idempotency_key") or payload_obj.get("request_id") or ""
        ).strip()
        if not eff_idem:
            eff_idem = f"idem_{secrets.token_hex(8)}"
        payload_obj["idempotency_key"] = eff_idem

        tp = _load_shared_task_progress()
        fp = tp.compute_job_fingerprint(norm_type, identity, payload_obj)
        expected_boot = str((getattr(self, "_last_heartbeat", None) or {}).get("worker_boot_id") or "").strip()
        # A6/P0-3/P1-1: Persist strict-whitelist intent BEFORE RPC; failure MUST abort with 0 RPC calls!
        intent_entry = self._intent_ledger.record_pre_submit(
            job_type=norm_type,
            monster_id=identity,
            idempotency_key=eff_idem,
            fingerprint=fp,
            expected_boot_id=expected_boot,
            registry_ref=getattr(self, "_registry_ref", None) or {},
            project_id=project_id,
            character_id=character_id or identity,
            run_id=run_id,
            node_id=node_id,
            attempt_id=attempt_id,
        )

        payload_json = json.dumps(payload_obj, ensure_ascii=False)
        try:
            raw = self._predict_endpoint("/submit_job", norm_type, identity, payload_json)
        except _MissingEndpointError as exc:
            self._intent_ledger.record_submit_error(intent_entry["intent_id"], exc)
            raise RuntimeError(
                "远端 Worker 版本过旧，不支持异步作业端点 /submit_job；请在空闲时重新运行 Colab Cell 1 + Cell 4 升级 Worker。"
            ) from exc
        except Exception as exc:
            self._intent_ledger.record_submit_error(intent_entry["intent_id"], exc)
            raise
        result = json.loads(raw) if isinstance(raw, str) else raw
        warnings: list[str] = []
        post_bind_failed = False
        try:
            self._intent_ledger.record_submit_response(
                intent_entry["intent_id"],
                result,
                live_boot_id=expected_boot,
            )
        except Exception as bind_exc:
            post_bind_failed = True
            warnings.append(
                f"提交已到达服务端但本地意图账本回写绑定失败 ({type(bind_exc).__name__})；"
                "已保留返回的 job_id 与 idempotency_key，严禁自动重提。"
            )
        if not self.has_capability("persistent_jobs"):
            warnings.append("旧版 Worker 未启用作业持久化，断线或重启后将无法通过 poll_job 找回记录；请勿盲目重提。")
        if eff_idem and not self.has_capability("idempotent_submit"):
            warnings.append("旧版 Worker 不支持 idempotency_key 服务端幂等去重，请勿重复提交同一任务。")
        if isinstance(result, dict):
            result = {
                **result,
                "intent_id": intent_entry["intent_id"],
                "idempotency_key": result.get("idempotency_key") or eff_idem,
                "input_fingerprint": result.get("input_fingerprint") or fp["input_fingerprint"],
                "payload_digest": result.get("payload_digest") or fp["payload_digest"],
            }
            if post_bind_failed:
                result["intent_persist_warning"] = True
        return _attach_warnings(result, warnings)

    def poll_job(self, job_id):
        if not isinstance(job_id, str) or not job_id.strip():
            raise ValueError("job_id must be a non-empty string")
        try:
            raw = self._predict_endpoint("/poll_job", job_id.strip())
        except _MissingEndpointError as exc:
            raise RuntimeError(
                "远端 Worker 版本过旧，不支持异步作业查询端点 /poll_job；请在空闲时重新运行 Colab Cell 1 + Cell 4 升级 Worker。"
            ) from exc
        result = json.loads(raw) if isinstance(raw, str) else raw
        warnings: list[str] = []
        if (
            isinstance(result, dict)
            and result.get("error") == "job_not_found"
            and not self.has_capability("persistent_jobs")
        ):
            warnings.append(
                "旧版 Worker 仅在内存中保存作业状态，Worker 重启或重载后记录会丢失；请先检查 Google Drive 产物，切勿在未核实前重提任务。"
            )
        return _attach_warnings(result, warnings)

    def poll_job_readonly(self, job_id: str) -> dict[str, Any]:
        """Side-effect-free poll query for A6 resume_status (ZERO ComfyUI /interrupt or terminal mutations) (P0-2)."""
        norm_jid = str(job_id or "").strip()
        if not norm_jid:
            raise ValueError("job_id must be a non-empty string")
        if not self.has_capability("readonly_job_query"):
            raise _ReadOnlyPollUnsupportedError(
                "远端 Worker 缺少 readonly_job_query 能力，已拒绝在只读恢复路径回退到带取消复核副作用的普通 /poll_job。"
            )
        wire_arg = json.dumps({"mode": "readonly_poll", "job_id": norm_jid}, ensure_ascii=False)
        try:
            raw = self._predict_endpoint("/poll_job", wire_arg)
        except _MissingEndpointError as exc:
            raise RuntimeError(
                "远端 Worker 版本过旧，不支持异步作业查询端点 /poll_job；请在空闲时重新运行 Colab Cell 1 + Cell 4 升级 Worker。"
            ) from exc
        result = json.loads(raw) if isinstance(raw, str) else raw
        return result if isinstance(result, dict) else {}

    def lookup_job_by_idempotency_readonly(
        self,
        job_type: str,
        identity: str,
        idempotency_key: str,
    ) -> dict[str, Any] | None:
        """O(1) side-effect-free composite idempotency lookup over /poll_job without recent-window cap (P1-5)."""
        if not self.has_capability("idempotency_readonly_lookup"):
            return None
        wire_arg = json.dumps(
            {
                "mode": "readonly_lookup_idempotency",
                "job_type": str(job_type).strip(),
                "monster_id": str(identity).strip(),
                "idempotency_key": str(idempotency_key).strip(),
            },
            ensure_ascii=False,
        )
        raw = self._predict_endpoint("/poll_job", wire_arg)
        result = json.loads(raw) if isinstance(raw, str) else raw
        if (
            isinstance(result, dict)
            and result.get("error") != "job_not_found"
            and result.get("job_id")
            and result.get("status")
        ):
            return result
        return None

    def cancel_job(self, job_id):
        if not isinstance(job_id, str) or not job_id.strip():
            raise ValueError("job_id must be a non-empty string")
        try:
            raw = self._predict_endpoint("/cancel_job", job_id.strip())
        except _MissingEndpointError as exc:
            raise RuntimeError(
                "远端 Worker 版本过旧，不支持异步作业取消端点 /cancel_job；请在空闲时重新运行 Colab Cell 1 + Cell 4 升级 Worker。"
            ) from exc
        result = json.loads(raw) if isinstance(raw, str) else raw
        warnings: list[str] = []
        if not self.has_capability("cooperative_cancel"):
            warnings.append(
                "旧版 Worker 不支持执行端确认取消与子进程终止：即使返回 cancelled/cancel_requested，运行中任务仍可能继续执行到底，请核查实际状态并升级 Worker。"
            )
        return _attach_warnings(result, warnings)

    def get_progress(self, identity=None, *, job_id=None, drive_root=None, work_root=None, read_only: bool = False):
        norm_mid = monster_id(identity) if identity else ""
        norm_jid = str(job_id or "").strip()
        boot_key = self.boot_cache_key
        known_missing = self._hydrate_missing_endpoints_for_boot(boot_key)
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
                    if read_only and not self.has_capability("readonly_job_query"):
                        auth_job = None
                    else:
                        try:
                            polled = self.poll_job_readonly(resp_jid) if read_only else self.poll_job(resp_jid)
                            if (
                                isinstance(polled, dict)
                                and polled.get("job_id") == resp_jid
                                and not polled.get("error")
                            ):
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
                elif (
                    stage == "stage3_dinov2_done"
                    and status == "completed"
                    and (jtype == "train_monster_probe" or not jtype)
                ):
                    out["status"] = "running"
                    out["job_status"] = "running"
                    warns.append(
                        "旧版 Worker 在训练完成阶段 (stage3_dinov2_done) 提前上报 completed 且无法从权威作业核实，已按运行中处理并告警。"
                    )

                out["job_status"] = str(out.get("status") or "idle")
                out["stage_pct"] = float(
                    out.get("stage_pct") if out.get("stage_pct") is not None else out.get("overall_pct") or 0.0
                )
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
            raw = self._predict_endpoint("/get_progress", norm_mid, norm_jid)
            parsed = json.loads(raw) if isinstance(raw, str) else raw
            return _harden_remote_progress_response(parsed)

        if "/get_progress" not in known_missing:
            try:
                raw = self._predict_endpoint("/get_progress", norm_mid, norm_jid)
                parsed = json.loads(raw) if isinstance(raw, str) else raw
                return _harden_remote_progress_response(parsed)
            except _MissingEndpointError:
                pass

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
                        _read_existing(
                            [p / "runtime" / "jobs" / f"{safe_rjid}.json" for p in (wrk, drv) if p is not None]
                        )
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

    def resume_status(
        self,
        *,
        project_id=None,
        character_id=None,
        monster_id_filter=None,
        run_id=None,
        node_id=None,
        job_id=None,
        intent_id=None,
        idempotency_key=None,
        drive_root=None,
        work_root=None,
        max_retries=2,
        backoff_base=0.05,
        sleep_fn=time.sleep,
    ) -> dict[str, Any]:
        """Strictly read-only disconnect recovery & status aggregation (A6/P0-2/P1-5/P1-6/P1-7: 0 resubmit, 0 /interrupt)."""
        tp = _load_shared_task_progress()
        req_proj = str(project_id).strip() if project_id else None
        req_mid = monster_id(monster_id_filter) if monster_id_filter else None
        req_cid = str(character_id).strip() if character_id else None
        req_run = str(run_id).strip() if run_id else None
        req_node = str(node_id).strip() if node_id else None
        req_jid = str(job_id).strip() if job_id else None
        req_iid = str(intent_id).strip() if intent_id else None
        req_idem = str(idempotency_key).strip() if idempotency_key else None
        reg_ref = getattr(self, "_registry_ref", None) or {}
        derived_drv = drive_root or reg_ref.get("drive_root_hint")
        drv = Path(derived_drv).expanduser().resolve() if derived_drv else None
        wrk = Path(work_root).expanduser().resolve() if work_root else None

        evidence_sources: list[dict[str, Any]] = []
        warnings: list[str] = []
        next_steps: list[str] = []
        total_attempts = 0
        all_backoff_delays: list[float] = []

        if req_iid:
            intent = self._intent_ledger.find_by_id(req_iid)
        else:
            intent = self._intent_ledger.find_latest(
                job_id=req_jid,
                idempotency_key=req_idem,
                project_id=req_proj,
                character_id=req_cid,
                monster_id=req_mid,
                run_id=req_run,
                node_id=req_node,
            )
            # If strict intersection missed because caller supplied conflicting explicit filter with a known job_id,
            # also check by job_id alone so consistency validator can surface mapping_drift explicitly!
            if intent is None and req_jid:
                intent = self._intent_ledger.find_latest(job_id=req_jid)

        if intent is not None:
            evidence_sources.append(
                {
                    "source": "intent_ledger",
                    "ok": True,
                    "intent_id": intent.get("intent_id"),
                    "status": intent.get("status"),
                    "job_id": intent.get("job_id"),
                    "idempotency_key": intent.get("idempotency_key"),
                    "input_fingerprint": intent.get("input_fingerprint"),
                }
            )
        else:
            evidence_sources.append(
                {
                    "source": "intent_ledger",
                    "ok": False,
                    "detail": "未在本地意图账本中找到匹配记录。",
                }
            )

        target_jid = req_jid or (str(intent.get("job_id") or "").strip() if intent else "")
        # Distinguish workbench character_id from Worker monster_id: NEVER overwrite monster_id with alias character_id!
        target_mid = (
            req_mid
            or (str(intent.get("monster_id") or "").strip() if intent else "")
            or (req_cid if intent is None else "")
        )
        target_jtype = str(intent.get("job_type") or "").strip() if intent else ""
        target_idem = req_idem or (str(intent.get("idempotency_key") or "").strip() if intent else "")
        target_fp = str(intent.get("input_fingerprint") or "").strip() if intent else ""
        target_digest = str(intent.get("payload_digest") or "").strip() if intent else ""
        expected_boot = str(
            (intent or {}).get("worker_boot_id") or (intent or {}).get("expected_boot_id") or ""
        ).strip()

        # Check pre-existing capability cache state BEFORE probing so callers can observe cache hits!
        pre_boot_key = self.boot_cache_key
        pre_cached_missing = self._hydrate_missing_endpoints_for_boot(pre_boot_key)
        capability_cache_hit = bool(pre_cached_missing)

        hb: dict[str, Any] | None = None
        worker_reachable = True
        hb_error: str | None = None
        try:
            hb, hb_retry = _call_with_graded_backoff(
                self.heartbeat,
                max_retries=max_retries,
                backoff_base=backoff_base,
                sleep_fn=sleep_fn,
            )
            total_attempts += hb_retry["attempts"]
            all_backoff_delays.extend(hb_retry["backoff_delays_sec"])
            evidence_sources.append(
                {
                    "source": "worker_heartbeat",
                    "ok": True,
                    "worker_status": hb.get("status"),
                    "worker_boot_id": hb.get("worker_boot_id"),
                    "active_job_count": hb.get("active_job_count"),
                    "queued_job_count": hb.get("queued_job_count"),
                }
            )
        except Exception as exc:
            worker_reachable = False
            rs = getattr(exc, "_retry_summary", None)
            if isinstance(rs, dict):
                total_attempts += int(rs.get("attempts") or 1)
                all_backoff_delays.extend(list(rs.get("backoff_delays_sec") or []))
            hb_error = f"{type(exc).__name__}"
            warnings.append(f"远端 Worker 心跳不可达（已按分级退避重试，未触发任何重提）：{hb_error}")
            evidence_sources.append({"source": "worker_heartbeat", "ok": False, "error_type": hb_error})

        boot_key = self.boot_cache_key
        known_missing = self._hydrate_missing_endpoints_for_boot(boot_key)
        hb_cache_hit = bool(getattr(self, "_last_heartbeat_cache_hit", False))
        if boot_key != pre_boot_key:
            capability_cache_hit = bool(known_missing or hb_cache_hit)
        elif hb_cache_hit:
            capability_cache_hit = True

        live_boot = str((hb or getattr(self, "_last_heartbeat", None) or {}).get("worker_boot_id") or "").strip()
        auth_job: dict[str, Any] | None = None
        recovered_via_idempotency = False
        legacy_missing_endpoint = False
        progress_snap: dict[str, Any] | None = None
        worker_summary: dict[str, Any] | None = None

        def _matches_idem_summary(item: Any) -> bool:
            if not isinstance(item, dict) or not target_idem:
                return False
            if str(item.get("idempotency_key") or "").strip() != target_idem:
                return False
            if target_jtype and item.get("job_type") and str(item.get("job_type")).strip() != target_jtype:
                return False
            if target_mid and item.get("monster_id") and str(item.get("monster_id")).strip() != target_mid:
                return False
            return bool(str(item.get("job_id") or "").strip())

        def _try_poll_authoritative_ro(jid_to_poll: str) -> dict[str, Any] | None:
            nonlocal total_attempts, legacy_missing_endpoint
            if not worker_reachable or not jid_to_poll:
                return None
            if not self.has_capability("readonly_job_query"):
                # P0-2: NEVER fall back to side-effecting plain /poll_job on legacy Workers lacking readonly_job_query!
                evidence_sources.append(
                    {
                        "source": "worker_poll_job_readonly",
                        "ok": False,
                        "skipped_unsupported_readonly": True,
                        "job_id": jid_to_poll,
                        "detail": "远端 Worker 缺少 readonly_job_query 能力，已拒绝回退到带取消复核副作用的普通 /poll_job。",
                    }
                )
                msg = (
                    "远端 Worker 缺少 readonly_job_query 能力：只读恢复已跳过普通 /poll_job"
                    "（避免触发 ComfyUI /interrupt 或改写 cancelling 状态），仅采集安全只读证据；无法确认将保留 unknown。"
                )
                if msg not in warnings:
                    warnings.append(msg)
                return None
            if "/poll_job" in self._hydrate_missing_endpoints_for_boot(self.boot_cache_key):
                legacy_missing_endpoint = True
                evidence_sources.append(
                    {
                        "source": "worker_poll_job",
                        "ok": False,
                        "skipped_cached_missing": True,
                        "detail": "按 boot 能力缓存跳过已知缺失的 /poll_job 端点（0 试错请求）。",
                    }
                )
                return None
            try:
                polled, p_retry = _call_with_graded_backoff(
                    lambda: self.poll_job_readonly(jid_to_poll),
                    max_retries=max_retries,
                    backoff_base=backoff_base,
                    sleep_fn=sleep_fn,
                )
                total_attempts += p_retry["attempts"]
                all_backoff_delays.extend(p_retry["backoff_delays_sec"])
                if (
                    isinstance(polled, dict)
                    and polled.get("error") != "job_not_found"
                    and polled.get("job_id")
                    and polled.get("status")
                ):
                    evidence_sources.append(
                        {
                            "source": "worker_poll_job_readonly",
                            "ok": True,
                            "job_id": jid_to_poll,
                            "status": polled.get("status"),
                            "stage": polled.get("stage"),
                        }
                    )
                    return polled
                evidence_sources.append(
                    {
                        "source": "worker_poll_job_readonly",
                        "ok": False,
                        "job_id": jid_to_poll,
                        "error": polled.get("error") if isinstance(polled, dict) else "unexpected_response",
                    }
                )
                return None
            except _ReadOnlyPollUnsupportedError:
                return None
            except RuntimeError as exc:
                if "/poll_job" in str(exc):
                    legacy_missing_endpoint = True
                    warnings.append(str(exc))
                    evidence_sources.append({"source": "worker_poll_job", "ok": False, "error": "missing_endpoint"})
                    return None
                raise
            except Exception as exc:
                warnings.append(f"只读轮询原作业 {jid_to_poll} 失败：{type(exc).__name__}")
                evidence_sources.append(
                    {"source": "worker_poll_job", "ok": False, "job_id": jid_to_poll, "error_type": type(exc).__name__}
                )
                return None

        # Priority A: Query authoritative status by original job_id first (strictly side-effect-free readonly_poll!).
        if target_jid:
            auth_job = _try_poll_authoritative_ro(target_jid)
            # Safe read-only fallback on legacy Workers lacking readonly_job_query: inspect heartbeat job summaries (0 side effects).
            if auth_job is None and worker_reachable and isinstance(hb, dict):
                hb_candidates: list[dict[str, Any]] = []
                if isinstance(hb.get("active_jobs"), list):
                    hb_candidates.extend(c for c in hb["active_jobs"] if isinstance(c, dict))
                if isinstance(hb.get("active_job"), dict):
                    hb_candidates.append(hb["active_job"])
                if isinstance(hb.get("recent_jobs"), list):
                    hb_candidates.extend(c for c in hb["recent_jobs"] if isinstance(c, dict))
                for cand in hb_candidates:
                    if str(cand.get("job_id") or "").strip() == target_jid and cand.get("status"):
                        auth_job = dict(cand)
                        evidence_sources.append(
                            {
                                "source": "worker_heartbeat_readonly_match",
                                "ok": True,
                                "job_id": target_jid,
                                "status": cand.get("status"),
                                "stage": cand.get("stage"),
                            }
                        )
                        break

        # Priority B: Response-lost recovery — O(1) composite idempotency lookup first (P1-5), NEVER capped by recent 10!
        if auth_job is None and not target_jid and target_idem:
            recovered_jid: str | None = None
            # B1: Exact O(1) side-effect-free Worker idempotency lookup over /poll_job (when capability present).
            if worker_reachable and target_jtype and target_mid and self.has_capability("idempotency_readonly_lookup"):
                if "/poll_job" not in self._hydrate_missing_endpoints_for_boot(self.boot_cache_key):
                    try:
                        found_ro, ro_retry = _call_with_graded_backoff(
                            lambda: self.lookup_job_by_idempotency_readonly(target_jtype, target_mid, target_idem),
                            max_retries=max_retries,
                            backoff_base=backoff_base,
                            sleep_fn=sleep_fn,
                        )
                        total_attempts += ro_retry["attempts"]
                        all_backoff_delays.extend(ro_retry["backoff_delays_sec"])
                        if isinstance(found_ro, dict) and found_ro.get("job_id"):
                            auth_job = found_ro
                            recovered_jid = str(found_ro["job_id"]).strip()
                            evidence_sources.append(
                                {
                                    "source": "worker_idempotency_readonly_lookup",
                                    "ok": True,
                                    "job_id": recovered_jid,
                                    "idempotency_key": target_idem,
                                }
                            )
                    except _MissingEndpointError:
                        legacy_missing_endpoint = True
                    except Exception as exc:
                        warnings.append(f"按复合幂等键只读查回失败：{type(exc).__name__}")

            # B2: Heartbeat active/recent job summaries.
            if recovered_jid is None and hb is not None:
                hb_candidates: list[Any] = []
                for key in ("active_jobs", "recent_jobs"):
                    if isinstance(hb.get(key), list):
                        hb_candidates.extend(hb[key])
                for key in ("active_job", "last_job"):
                    if isinstance(hb.get(key), dict):
                        hb_candidates.append(hb[key])
                for cand in hb_candidates:
                    if _matches_idem_summary(cand):
                        recovered_jid = str(cand["job_id"]).strip()
                        evidence_sources.append(
                            {
                                "source": "worker_heartbeat_idempotency_match",
                                "ok": True,
                                "job_id": recovered_jid,
                                "idempotency_key": target_idem,
                            }
                        )
                        break

            # B3: Local/Drive index lookup (including derived drive_root_hint from local registry!).
            if recovered_jid is None and (drv is not None or wrk is not None) and target_jtype and target_mid:
                disk_rec, disk_ev = _read_disk_job_by_idempotency(
                    target_jtype,
                    target_mid,
                    target_idem,
                    drive_root=drv,
                    work_root=wrk,
                )
                evidence_sources.extend(disk_ev)
                if disk_rec is not None:
                    recovered_jid = str(disk_rec.get("job_id") or "").strip() or None
                    auth_job = disk_rec

            # B4: /get_progress recent_jobs fallback (keep worker_summary separate; NEVER fill target status if unmatched!).
            if (
                recovered_jid is None
                and worker_reachable
                and "/get_progress" not in self._hydrate_missing_endpoints_for_boot(self.boot_cache_key)
            ):
                try:
                    prog_probe, pr_retry = _call_with_graded_backoff(
                        lambda: self.get_progress(target_mid or None, drive_root=drv, work_root=wrk, read_only=True),
                        max_retries=max_retries,
                        backoff_base=backoff_base,
                        sleep_fn=sleep_fn,
                    )
                    total_attempts += pr_retry["attempts"]
                    all_backoff_delays.extend(pr_retry["backoff_delays_sec"])
                    if isinstance(prog_probe, dict):
                        if prog_probe.get("legacy_worker_fallback"):
                            legacy_missing_endpoint = True
                        worker_summary = {
                            "monster_id": prog_probe.get("monster_id"),
                            "latest_job_id": prog_probe.get("job_id"),
                            "latest_status": prog_probe.get("status"),
                            "latest_stage": prog_probe.get("stage"),
                            "worker_state": prog_probe.get("worker_state"),
                        }
                        for cand in list(prog_probe.get("recent_jobs") or []):
                            if _matches_idem_summary(cand):
                                recovered_jid = str(cand["job_id"]).strip()
                                evidence_sources.append(
                                    {
                                        "source": "worker_get_progress_idempotency_match",
                                        "ok": True,
                                        "job_id": recovered_jid,
                                        "idempotency_key": target_idem,
                                    }
                                )
                                break
                except Exception as exc:
                    warnings.append(f"通过 /get_progress 核实丢失响应的幂等键失败：{type(exc).__name__}")

            if recovered_jid:
                target_jid = recovered_jid
                recovered_via_idempotency = True
                if auth_job is None:
                    polled_rec = _try_poll_authoritative_ro(recovered_jid)
                    if polled_rec is not None:
                        auth_job = polled_rec

        # Priority C: Local/Drive disk read-only fallback when Worker unreachable or poll unavailable.
        if auth_job is None and target_jid and (drv is not None or wrk is not None):
            disk_rec, disk_ev = _read_disk_job_by_id(target_jid, drive_root=drv, work_root=wrk)
            evidence_sources.extend(disk_ev)
            if disk_rec is not None:
                auth_job = disk_rec

        # Unified strict consistency & mapping-drift verification (P1-6).
        drift_details = _evaluate_recovery_consistency(
            intent=intent,
            auth_job=auth_job,
            req_project_id=req_proj,
            req_character_id=req_cid,
            req_monster_id=req_mid,
            req_run_id=req_run,
            req_node_id=req_node,
            req_job_id=req_jid,
            req_idempotency_key=req_idem,
        )
        mapping_drift = bool(drift_details)
        if mapping_drift:
            warnings.append(
                f"检测到角色/作业/幂等键/输入指纹映射漂移 ({'; '.join(drift_details)})："
                "已锁定为只读核实模式，禁止自动改绑、禁止重跑训练、禁止绕过人工审核。"
            )

        # Boot mismatch detection across Worker restarts.
        recorded_job_boot = str((auth_job or {}).get("worker_boot_id") or "").strip()
        ref_boot = expected_boot or recorded_job_boot
        boot_mismatch = bool(live_boot and ref_boot and live_boot != ref_boot)
        if boot_mismatch:
            warnings.append(
                f"检测到 Worker boot 变更（原记录 boot={ref_boot}，当前在线 boot={live_boot}）："
                "原运行实例已重启或更换，请核实作业终态与 Drive 产物，切勿盲目重提。"
            )

        # Fetch read-only progress snapshot ONLY when target_jid is matched OR no specific intent is unmatched (P1-5)!
        should_query_progress = (
            worker_reachable
            and not mapping_drift
            and progress_snap is None
            and (bool(target_jid) or (intent is None and bool(target_mid)))
        )
        if should_query_progress:
            if "/get_progress" in self._hydrate_missing_endpoints_for_boot(self.boot_cache_key):
                legacy_missing_endpoint = True
            try:
                progress_snap, gp_retry = _call_with_graded_backoff(
                    lambda: self.get_progress(
                        target_mid or None,
                        job_id=target_jid or None,
                        drive_root=drv,
                        work_root=wrk,
                        read_only=True,
                    ),
                    max_retries=max_retries,
                    backoff_base=backoff_base,
                    sleep_fn=sleep_fn,
                )
                total_attempts += gp_retry["attempts"]
                all_backoff_delays.extend(gp_retry["backoff_delays_sec"])
                if isinstance(progress_snap, dict):
                    if progress_snap.get("legacy_worker_fallback"):
                        legacy_missing_endpoint = True
                    # Guard against unrelated progress leaking into a targeted job!
                    if (
                        target_jid
                        and progress_snap.get("job_id")
                        and str(progress_snap.get("job_id")).strip() != target_jid
                    ):
                        worker_summary = {
                            "monster_id": progress_snap.get("monster_id"),
                            "latest_job_id": progress_snap.get("job_id"),
                            "latest_status": progress_snap.get("status"),
                            "latest_stage": progress_snap.get("stage"),
                        }
                        progress_snap = None
                    else:
                        evidence_sources.append(
                            {
                                "source": "worker_get_progress"
                                if not progress_snap.get("legacy_worker_fallback")
                                else "legacy_heartbeat_fallback",
                                "ok": True,
                                "status": progress_snap.get("status"),
                                "stage": progress_snap.get("stage"),
                                "legacy_worker_fallback": bool(progress_snap.get("legacy_worker_fallback", False)),
                            }
                        )
                        for w in list(progress_snap.get("capability_warnings") or []):
                            if w not in warnings:
                                warnings.append(w)
            except Exception as exc:
                warnings.append(f"读取进度快照失败：{type(exc).__name__}")
                evidence_sources.append(
                    {"source": "worker_get_progress", "ok": False, "error_type": type(exc).__name__}
                )

        # P1-5 & P0-2: NEVER fill target job_status from an unrelated job or unverified fallback!
        if auth_job is not None:
            job_status = str(auth_job.get("status") or "unknown").strip()
            job_stage = str(auth_job.get("stage") or "unknown").strip()
            review_status = str(auth_job.get("review_status") or "not_required").strip()
            interrupted = bool(auth_job.get("interrupted", False))
        elif progress_snap is not None and (
            (intent is None and not target_jid)
            or (
                target_jid
                and str(progress_snap.get("job_id") or "").strip() == target_jid
                and str(progress_snap.get("status") or "").strip() not in ("", "idle", "not_found")
            )
        ):
            job_status = str(progress_snap.get("status") or "unknown").strip()
            job_stage = str(progress_snap.get("stage") or "unknown").strip()
            review_status = str(progress_snap.get("review_status") or "not_required").strip()
            interrupted = bool(progress_snap.get("interrupted", False))
        else:
            job_status = "unknown"
            job_stage = "unknown"
            review_status = "not_required"
            interrupted = False

        if mapping_drift:
            recovery_state = "mapping_drift_blocked"
            next_steps.append(
                "映射漂移阻断：请核对本地意图账本、角色目录与远端作业记录的 monster_id/job_type/idempotency_key/input_fingerprint，禁止自动重跑或覆盖。"
            )
        elif not worker_reachable:
            recovery_state = "worker_unreachable"
            next_steps.append(
                "远端 Worker 不可达：请检查 Colab 运行时状态与 Google Drive 产物，确认离线原因后再手动决定下一步，切勿盲目重提。"
            )
        elif legacy_missing_endpoint and auth_job is None:
            recovery_state = "legacy_worker_degraded"
            next_steps.append(
                "旧版 Worker 缺少 /get_progress 或 /poll_job 端点（已按 boot 缓存能力位，后续查询 0 试错）：请核实 Drive 产物并在空闲时重跑 Cell 1 + Cell 4 升级 Worker。"
            )
        elif boot_mismatch and (
            interrupted or auth_job is None or job_status in ("failed", "not_found", "unknown", "")
        ):
            recovery_state = "boot_changed_or_stale"
            next_steps.append(
                "Worker 已重启更换 boot：原任务未在当前实例运行（或已标记中断），请先只读核实 Drive 产物再由人工决定是否发起新提交。"
            )
        elif recovered_via_idempotency and auth_job is not None:
            recovery_state = "recovered_after_response_loss"
            next_steps.append(f"已凭本地意图与幂等键只读找回原作业 {target_jid}（status={job_status}），无需重新提交。")
        elif auth_job is not None and job_status in tp.ACTIVE_STATUSES:
            recovery_state = "tracked_active"
            next_steps.append(
                f"原作业 {target_jid} 仍处于活动状态 ({job_status}/{job_stage})，请继续只读轮询或按需执行 cancel，切勿重复提交。"
            )
        elif auth_job is not None and job_status in tp.TERMINAL_STATUSES:
            recovery_state = "tracked_terminal"
            if review_status == "pending":
                next_steps.append(
                    f"作业 {target_jid} 已终态 ({job_status}) 且等待人工审核 (review_status=pending)，请先完成人工审核门禁再推进下游。"
                )
            else:
                next_steps.append(f"作业 {target_jid} 已处于权威终态 ({job_status}/{job_stage})，可直接检查产物。")
        elif intent is not None and (intent.get("status") == "response_lost" or target_jid):
            recovery_state = "not_found_unconfirmed"
            next_steps.append(
                "未在 Worker 或本地/Drive 索引中确认该意图对应的作业记录（目标状态保持 unknown，未混用同角色其他任务状态）：请人工核查 Colab 日志与 Drive 后再决定，系统已禁止自动重提。"
            )
        else:
            recovery_state = "no_recorded_intent"
            next_steps.append("本地意图账本无匹配记录；以上为当前 Worker 只读实时摘要。")

        if legacy_missing_endpoint and recovery_state != "legacy_worker_degraded":
            warnings.append("远端 Worker 为旧版本（已按 boot 缓存缺失端点，避免重复试错）；建议空闲时升级 Worker。")

        # Only persist local observation metadata when NO mapping drift occurred (strictly local metadata, 0 remote writes!).
        if intent is not None and not mapping_drift and auth_job is not None:
            try:
                self._intent_ledger.record_observation(
                    str(intent["intent_id"]),
                    job_id=target_jid or None,
                    worker_boot_id=recorded_job_boot or live_boot or None,
                    status=job_status or None,
                    stage=job_stage or None,
                    review_status=review_status or None,
                    recovered=recovered_via_idempotency,
                )
            except Exception as obs_exc:
                warnings.append(f"本地意图账本记录观测状态失败 ({type(obs_exc).__name__})，未影响只读核实结果。")

        # On mapping_drift, preserve the intent's original binding without adopting the conflicting job's job_id!
        safe_bound_jid = (intent.get("job_id") if mapping_drift and intent is not None else target_jid) or None
        binding = {
            "project_id": req_proj or (intent or {}).get("project_id"),
            "character_id": req_cid or (intent or {}).get("character_id") or target_mid or None,
            "monster_id": target_mid or ((auth_job or {}).get("monster_id") if not mapping_drift else None) or None,
            "run_id": req_run or (intent or {}).get("run_id"),
            "node_id": req_node or (intent or {}).get("node_id"),
            "attempt_id": (intent or {}).get("attempt_id")
            or (
                str(auth_job["attempt"])
                if (not mapping_drift and isinstance(auth_job, dict) and auth_job.get("attempt") is not None)
                else None
            ),
            "job_id": safe_bound_jid,
            "worker_boot_id": (recorded_job_boot if not mapping_drift else "") or live_boot or expected_boot or None,
            "intent_id": (intent or {}).get("intent_id"),
            "idempotency_key": target_idem
            or ((auth_job or {}).get("idempotency_key") if not mapping_drift else None)
            or None,
            "input_fingerprint": target_fp
            or ((auth_job or {}).get("input_fingerprint") if not mapping_drift else None)
            or None,
            "payload_digest": target_digest
            or ((auth_job or {}).get("payload_digest") if not mapping_drift else None)
            or None,
        }

        if worker_summary is None and hb is not None:
            worker_summary = {
                "worker_status": hb.get("status"),
                "active_job_count": hb.get("active_job_count"),
                "queued_job_count": hb.get("queued_job_count"),
                "last_job": hb.get("last_job"),
            }

        final_missing = sorted(self._hydrate_missing_endpoints_for_boot(self.boot_cache_key))
        return {
            "read_only": True,
            "auto_resubmit_count": 0,
            "recovery_state": recovery_state,
            "recovered_via_idempotency": recovered_via_idempotency,
            "worker_reachable": worker_reachable,
            "boot_mismatch": boot_mismatch,
            "expected_boot_id": ref_boot or None,
            "live_boot_id": live_boot or None,
            "mapping_drift": mapping_drift,
            "drift_details": drift_details,
            "legacy_worker_degraded": legacy_missing_endpoint,
            "capability_cache_hit": capability_cache_hit,
            "cached_missing_endpoints": final_missing,
            "worker_capabilities": dict(self.capabilities),
            "binding": binding,
            "intent": intent,
            "authoritative_job": auth_job,
            "progress": progress_snap,
            "worker_summary": worker_summary,
            "heartbeat": hb,
            "job_status": job_status,
            "stage": job_stage,
            "review_status": review_status,
            "retry_summary": {
                "attempts": total_attempts,
                "backoff_delays_sec": all_backoff_delays,
            },
            "evidence_sources": evidence_sources,
            "warnings": list(dict.fromkeys(warnings)),
            "next_steps": list(dict.fromkeys(next_steps)),
        }

    @classmethod
    def resume_from_registry(
        cls,
        registry_path=None,
        output_dir=None,
        *,
        registry_data=None,
        intent_ledger_path=None,
        capability_cache_path=None,
        client_factory=None,
        file_handler=None,
        max_retries=2,
        backoff_base=0.05,
        sleep_fn=time.sleep,
        **resume_kwargs,
    ) -> dict[str, Any]:
        """Offline-tolerant read-only resume/status aggregator with graded backoff on initial handshake (A6)."""
        out_dir = Path(output_dir or DEFAULT_OUTPUT_DIR).resolve()
        ledger_p, cap_p = _resolve_controlled_state_paths(
            out_dir,
            intent_ledger_path=intent_ledger_path,
            capability_cache_path=capability_cache_path,
        )
        resolved_reg_path: Path | None = None
        reg_obj: dict[str, Any] | None = dict(registry_data) if isinstance(registry_data, dict) else None
        if reg_obj is None:
            try:
                resolved_reg_path = discover_registry_path(registry_path)
                reg_obj = json.loads(resolved_reg_path.read_text(encoding="utf-8"))
            except Exception as exc:
                return _build_offline_resume_report(
                    ledger_p=ledger_p,
                    cap_p=cap_p,
                    error_type=type(exc).__name__,
                    retry_summary={"attempts": 0, "backoff_delays_sec": []},
                    derived_drive_root=_derive_drive_root_from_registry_path(registry_path),
                    **resume_kwargs,
                )

        derived_drive = _derive_drive_root_from_registry_path(resolved_reg_path or registry_path)

        def _connect() -> MonsterClient:
            return cls(
                reg_obj,
                out_dir,
                client_factory=client_factory,
                file_handler=file_handler,
                intent_ledger_path=ledger_p,
                capability_cache_path=cap_p,
                registry_path_hint=resolved_reg_path,
            )

        try:
            client, connect_retry = _call_with_graded_backoff(
                _connect,
                max_retries=max_retries,
                backoff_base=backoff_base,
                sleep_fn=sleep_fn,
            )
        except Exception as exc:
            if not _is_transient_transport_error(exc) and isinstance(exc, ValueError):
                raise
            actual_retry = getattr(exc, "_retry_summary", None)
            if not isinstance(actual_retry, dict):
                actual_retry = {"attempts": 1, "backoff_delays_sec": []}
            return _build_offline_resume_report(
                ledger_p=ledger_p,
                cap_p=cap_p,
                error_type=type(exc).__name__,
                retry_summary={
                    "attempts": int(actual_retry.get("attempts") or 1),
                    "backoff_delays_sec": list(actual_retry.get("backoff_delays_sec") or []),
                },
                derived_drive_root=derived_drive,
                **resume_kwargs,
            )

        report = client.resume_status(
            max_retries=max_retries,
            backoff_base=backoff_base,
            sleep_fn=sleep_fn,
            **resume_kwargs,
        )
        if connect_retry["retries"] > 0:
            report["retry_summary"]["attempts"] += connect_retry["retries"]
            report["retry_summary"]["backoff_delays_sec"] = [
                *connect_retry["backoff_delays_sec"],
                *report["retry_summary"]["backoff_delays_sec"],
            ]
        return report

    @classmethod
    def status_from_registry(
        cls,
        registry_path=None,
        output_dir=None,
        *,
        intent_ledger_path=None,
        capability_cache_path=None,
        client_factory=None,
        file_handler=None,
        drive_root=None,
        work_root=None,
        max_retries=2,
        backoff_base=0.05,
        sleep_fn=time.sleep,
    ) -> dict[str, Any]:
        """Unfiltered read-only CLI `status` supporting offline degradation while retaining legacy top-level fields."""
        out_dir = Path(output_dir or DEFAULT_OUTPUT_DIR).resolve()
        ledger_p, cap_p = _resolve_controlled_state_paths(
            out_dir,
            intent_ledger_path=intent_ledger_path,
            capability_cache_path=capability_cache_path,
        )
        resolved_reg_path: Path | None = None
        try:
            resolved_reg_path = discover_registry_path(registry_path)
            reg_obj = json.loads(resolved_reg_path.read_text(encoding="utf-8"))
        except Exception as exc:
            off = _build_offline_resume_report(
                ledger_p=ledger_p,
                cap_p=cap_p,
                error_type=type(exc).__name__,
                retry_summary={"attempts": 0, "backoff_delays_sec": []},
                drive_root=drive_root,
                work_root=work_root,
                derived_drive_root=_derive_drive_root_from_registry_path(registry_path),
            )
            return {
                **off,
                "status": "OFFLINE",
                "latest_intent": off.get("intent"),
            }

        def _connect() -> MonsterClient:
            return cls(
                reg_obj,
                out_dir,
                client_factory=client_factory,
                file_handler=file_handler,
                intent_ledger_path=ledger_p,
                capability_cache_path=cap_p,
                registry_path_hint=resolved_reg_path,
            )

        try:
            client, connect_retry = _call_with_graded_backoff(
                _connect,
                max_retries=max_retries,
                backoff_base=backoff_base,
                sleep_fn=sleep_fn,
            )
        except Exception as exc:
            if not _is_transient_transport_error(exc) and isinstance(exc, ValueError):
                raise
            actual_retry = getattr(exc, "_retry_summary", None) or {"attempts": 1, "backoff_delays_sec": []}
            off = _build_offline_resume_report(
                ledger_p=ledger_p,
                cap_p=cap_p,
                error_type=type(exc).__name__,
                retry_summary={
                    "attempts": int(actual_retry.get("attempts") or 1),
                    "backoff_delays_sec": list(actual_retry.get("backoff_delays_sec") or []),
                },
                drive_root=drive_root,
                work_root=work_root,
                derived_drive_root=_derive_drive_root_from_registry_path(resolved_reg_path),
            )
            return {
                **off,
                "status": "OFFLINE",
                "latest_intent": off.get("intent"),
            }

        hb = client._last_heartbeat or client.heartbeat()
        latest = client._intent_ledger.find_latest()
        return {
            **hb,
            "read_only": True,
            "auto_resubmit_count": 0,
            "worker_reachable": True,
            "latest_intent": latest,
            "retry_summary": {
                "attempts": connect_retry["attempts"],
                "backoff_delays_sec": connect_retry["backoff_delays_sec"],
            },
        }


def _build_offline_resume_report(
    *,
    ledger_p: Path,
    cap_p: Path,
    error_type: str,
    retry_summary: dict[str, Any],
    project_id=None,
    character_id=None,
    monster_id_filter=None,
    run_id=None,
    node_id=None,
    job_id=None,
    intent_id=None,
    idempotency_key=None,
    drive_root=None,
    work_root=None,
    derived_drive_root=None,
) -> dict[str, Any]:
    """Produces a strictly read-only offline recovery report sharing the exact same drift checks as online mode (A6/P1-6)."""
    ledger = _LocalIntentLedger(ledger_p)
    eff_drv = drive_root or derived_drive_root
    drv = Path(eff_drv).expanduser().resolve() if eff_drv else None
    wrk = Path(work_root).expanduser().resolve() if work_root else None
    req_proj = str(project_id).strip() if project_id else None
    req_mid = monster_id(monster_id_filter) if monster_id_filter else None
    req_cid = str(character_id).strip() if character_id else None
    req_run = str(run_id).strip() if run_id else None
    req_node = str(node_id).strip() if node_id else None
    req_jid = str(job_id).strip() if job_id else None
    req_iid = str(intent_id).strip() if intent_id else None
    req_idem = str(idempotency_key).strip() if idempotency_key else None

    if req_iid:
        intent = ledger.find_by_id(req_iid)
    else:
        intent = ledger.find_latest(
            job_id=req_jid,
            idempotency_key=req_idem,
            project_id=req_proj,
            character_id=req_cid,
            monster_id=req_mid,
            run_id=req_run,
            node_id=req_node,
        )
        if intent is None and req_jid:
            intent = ledger.find_latest(job_id=req_jid)

    evidence_sources: list[dict[str, Any]] = [
        {"source": "worker_connection", "ok": False, "error_type": error_type},
    ]
    if intent is not None:
        evidence_sources.append(
            {
                "source": "intent_ledger",
                "ok": True,
                "intent_id": intent.get("intent_id"),
                "status": intent.get("status"),
                "job_id": intent.get("job_id"),
                "idempotency_key": intent.get("idempotency_key"),
                "input_fingerprint": intent.get("input_fingerprint"),
            }
        )
    target_jid = str(req_jid or (intent or {}).get("job_id") or "").strip()
    target_mid = req_mid or str((intent or {}).get("monster_id") or "").strip() or (req_cid if intent is None else "")
    target_jtype = str((intent or {}).get("job_type") or "").strip()
    target_idem = str(req_idem or (intent or {}).get("idempotency_key") or "").strip()

    disk_job: dict[str, Any] | None = None
    if target_jid and (drv or wrk):
        disk_job, disk_ev = _read_disk_job_by_id(target_jid, drive_root=drv, work_root=wrk)
        evidence_sources.extend(disk_ev)
    elif target_idem and target_jtype and target_mid and (drv or wrk):
        disk_job, disk_ev = _read_disk_job_by_idempotency(
            target_jtype, target_mid, target_idem, drive_root=drv, work_root=wrk
        )
        evidence_sources.extend(disk_ev)
        if disk_job and disk_job.get("job_id"):
            target_jid = str(disk_job["job_id"]).strip()

    # P1-6: Run the EXACT SAME consistency & drift validator offline as online!
    drift_details = _evaluate_recovery_consistency(
        intent=intent,
        auth_job=disk_job,
        req_project_id=req_proj,
        req_character_id=req_cid,
        req_monster_id=req_mid,
        req_run_id=req_run,
        req_node_id=req_node,
        req_job_id=req_jid,
        req_idempotency_key=req_idem,
    )
    mapping_drift = bool(drift_details)
    warnings = [f"远端 Worker 不可达（已按分级退避尝试且未触发任何重提）：{error_type}"]
    next_steps = [
        "请检查 Colab 运行时连接与 Google Drive 产物，确认原作业状态后再由人工决定是否操作，严禁盲目重提。",
    ]
    if mapping_drift:
        recovery_state = "mapping_drift_blocked"
        warnings.append(
            f"离线核实检测到角色/作业/幂等键/输入指纹映射漂移 ({'; '.join(drift_details)})："
            "已阻断绑定并保持只读，禁止自动重跑或绕过人工审核。"
        )
        next_steps.insert(0, "离线映射漂移阻断：请核对角色映射、作业 ID 与本地意图账本，严禁自动重提或改绑。")
    else:
        recovery_state = "worker_unreachable"

    safe_bound_jid = (intent.get("job_id") if mapping_drift and intent is not None else target_jid) or None
    return {
        "read_only": True,
        "auto_resubmit_count": 0,
        "recovery_state": recovery_state,
        "recovered_via_idempotency": bool(disk_job and not mapping_drift and not (intent or {}).get("job_id")),
        "worker_reachable": False,
        "boot_mismatch": False,
        "expected_boot_id": (intent or {}).get("worker_boot_id"),
        "live_boot_id": None,
        "mapping_drift": mapping_drift,
        "drift_details": drift_details,
        "legacy_worker_degraded": False,
        "capability_cache_hit": False,
        "cached_missing_endpoints": [],
        "worker_capabilities": {},
        "binding": {
            "project_id": req_proj or (intent or {}).get("project_id"),
            "character_id": req_cid or (intent or {}).get("character_id") or target_mid or None,
            "monster_id": target_mid or ((disk_job or {}).get("monster_id") if not mapping_drift else None) or None,
            "run_id": req_run or (intent or {}).get("run_id"),
            "node_id": req_node or (intent or {}).get("node_id"),
            "attempt_id": (intent or {}).get("attempt_id"),
            "job_id": safe_bound_jid,
            "worker_boot_id": ((disk_job or {}).get("worker_boot_id") if not mapping_drift else None)
            or (intent or {}).get("worker_boot_id"),
            "intent_id": (intent or {}).get("intent_id"),
            "idempotency_key": target_idem or None,
            "input_fingerprint": (intent or {}).get("input_fingerprint")
            or ((disk_job or {}).get("input_fingerprint") if not mapping_drift else None),
            "payload_digest": (intent or {}).get("payload_digest")
            or ((disk_job or {}).get("payload_digest") if not mapping_drift else None),
        },
        "intent": intent,
        "authoritative_job": disk_job,
        "progress": None,
        "worker_summary": None,
        "heartbeat": None,
        "job_status": (disk_job or {}).get("status") if (disk_job and not mapping_drift) else "unknown",
        "stage": (disk_job or {}).get("stage") if (disk_job and not mapping_drift) else "unknown",
        "review_status": (disk_job or {}).get("review_status") or "not_required",
        "retry_summary": retry_summary,
        "evidence_sources": evidence_sources,
        "warnings": warnings,
        "next_steps": next_steps,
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
    parser.add_argument(
        "--registry", default=None, help="Optional endpoint_registry.json path (auto-discovered by default)"
    )
    parser.add_argument("--output", default=str(REPO_ROOT / "var/monster/downloads"))
    parser.add_argument("--intent-ledger", default=None, help="Optional local sanitized intent ledger JSON path")
    sub = parser.add_subparsers(dest="operation", required=True)
    connect = sub.add_parser("connect", help="Save and verify Colab Worker connection JSON or file")
    connect.add_argument("payload", help="Pairing JSON string or path to endpoint_registry.json")
    status_p = sub.add_parser(
        "status", help="Read-only Worker status & optional intent/job recovery summary (zero resubmission)"
    )
    status_p.add_argument("--project-id", default=None)
    status_p.add_argument("--character-id", default=None)
    status_p.add_argument("--monster-id", default=None)
    status_p.add_argument("--run-id", default=None)
    status_p.add_argument("--node-id", default=None)
    status_p.add_argument("--job-id", default=None)
    status_p.add_argument("--intent-id", default=None)
    status_p.add_argument("--idempotency-key", default=None)
    status_p.add_argument("--drive-root", default=None)
    status_p.add_argument("--work-root", default=None)
    status_p.add_argument("--max-retries", type=int, default=2)
    status_p.add_argument("--backoff-base", type=float, default=0.05)
    resume_p = sub.add_parser(
        "resume", help="Explicit read-only disconnect recovery aggregator (zero auto resubmission)"
    )
    resume_p.add_argument("--project-id", default=None)
    resume_p.add_argument("--character-id", default=None)
    resume_p.add_argument("--monster-id", default=None)
    resume_p.add_argument("--run-id", default=None)
    resume_p.add_argument("--node-id", default=None)
    resume_p.add_argument("--job-id", default=None)
    resume_p.add_argument("--intent-id", default=None)
    resume_p.add_argument("--idempotency-key", default=None)
    resume_p.add_argument("--drive-root", default=None)
    resume_p.add_argument("--work-root", default=None)
    resume_p.add_argument("--max-retries", type=int, default=2)
    resume_p.add_argument("--backoff-base", type=float, default=0.05)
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
    shut_p.add_argument(
        "--reason", default="local_scheduler_explicit_shutdown", help="Shutdown reason or SOP release gate"
    )
    shut_p.add_argument("--session-id", default=None)
    shut_p.add_argument("--drive-root", default=None)
    shut_p.add_argument("--project-root", default=None)
    shut_p.add_argument("--dry-run", action="store_true")
    shut_p.add_argument("--force", action="store_true")
    submit = sub.add_parser("submit", help="Submit a non-blocking async job to Worker (persists pre-submit intent)")
    submit.add_argument("job_type")
    submit.add_argument("monster_id")
    submit.add_argument("--payload", default="{}", help="JSON payload string for the job")
    submit.add_argument(
        "--idempotency-key", default=None, help="Optional idempotency key to prevent duplicate execution"
    )
    submit.add_argument("--project-id", default=None, help="Optional project_id binding for disconnect recovery")
    submit.add_argument("--character-id", default=None, help="Optional character_id binding (defaults to monster_id)")
    submit.add_argument("--run-id", default=None, help="Optional DAG run_id binding")
    submit.add_argument("--node-id", default=None, help="Optional DAG node_id binding")
    submit.add_argument("--attempt-id", default=None, help="Optional DAG attempt_id binding")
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

    if args.operation == "resume":
        result = MonsterClient.resume_from_registry(
            args.registry,
            args.output,
            intent_ledger_path=args.intent_ledger,
            project_id=args.project_id,
            character_id=args.character_id,
            monster_id_filter=args.monster_id,
            run_id=args.run_id,
            node_id=args.node_id,
            job_id=args.job_id,
            intent_id=args.intent_id,
            idempotency_key=args.idempotency_key,
            drive_root=args.drive_root,
            work_root=args.work_root,
            max_retries=args.max_retries,
            backoff_base=args.backoff_base,
        )
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return 0

    if args.operation == "status":
        has_filters = any(
            getattr(args, f, None)
            for f in (
                "project_id",
                "character_id",
                "monster_id",
                "run_id",
                "node_id",
                "job_id",
                "intent_id",
                "idempotency_key",
            )
        )
        if has_filters:
            result = MonsterClient.resume_from_registry(
                args.registry,
                args.output,
                intent_ledger_path=args.intent_ledger,
                project_id=args.project_id,
                character_id=args.character_id,
                monster_id_filter=args.monster_id,
                run_id=args.run_id,
                node_id=args.node_id,
                job_id=args.job_id,
                intent_id=args.intent_id,
                idempotency_key=args.idempotency_key,
                drive_root=args.drive_root,
                work_root=args.work_root,
                max_retries=args.max_retries,
                backoff_base=args.backoff_base,
            )
            print(json.dumps(result, ensure_ascii=False, indent=2))
            return 0
        result = MonsterClient.status_from_registry(
            args.registry,
            args.output,
            intent_ledger_path=args.intent_ledger,
            drive_root=args.drive_root,
            work_root=args.work_root,
            max_retries=args.max_retries,
            backoff_base=args.backoff_base,
        )
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return 0

    client = MonsterClient.from_registry(args.registry, args.output, intent_ledger_path=args.intent_ledger)
    if args.operation == "progress":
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
        result = client.generate_actions_batch(args.monster_id, args.actions, bake_glb_on_cloud=not args.no_cloud_bake)
    elif args.operation == "submit":
        result = client.submit_job(
            args.job_type,
            args.monster_id,
            args.payload,
            idempotency_key=args.idempotency_key,
            project_id=args.project_id,
            character_id=args.character_id,
            run_id=args.run_id,
            node_id=args.node_id,
            attempt_id=args.attempt_id,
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
