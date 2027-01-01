"""Deployment metadata independent of the algorithm's FEATURE_VERSION.

Both packaged release archives and live source checkouts report a unified,
machine-readable `release_id` (`monster-<package_version>-<12-hex-source-hash>`)
derived from the canonical SHA-256 digest of the package source tree, so two
builds sharing the same `package_version` with different source code are 100%
distinguishable.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

PACKAGE_ROOT = Path(__file__).resolve().parents[1]

CANONICAL_ROOT_FILES = (
    "package.json",
    "README.md",
    "LICENSE",
    "LICENSING.md",
    "THIRD_PARTY.md",
)

CANONICAL_SOURCE_DIRS = {
    "worker": {".py", ".txt"},
    "integration": {".py", ".txt"},
    "contracts": {".json"},
    "scripts": {".py", ".sh", ".mjs"},
    "notebooks": {".ipynb"},
    "skills": {".md", ".yaml", ".txt", ".py", ".html"},
    "licenses": {".txt"},
}

EXCLUDED_RUNTIME_SEGMENTS = frozenset(
    {
        ".venv",
        ".blender-venv",
        "__pycache__",
        "var",
        ".game-studio",
        "endpoint_registry.json",
        "runtime-update.json",
        "scratch",
        "node_modules",
        ".DS_Store",
    }
)


def _is_excluded_part(part: str) -> bool:
    if part in EXCLUDED_RUNTIME_SEGMENTS:
        return True
    if part == ".env":
        return True
    if part.startswith(".env.") and not part.endswith(".example"):
        return True
    if part.endswith(".pyc") or part.endswith(".pyo"):
        return True
    return False


def collect_canonical_source_files(root: Path = PACKAGE_ROOT) -> list[Path]:
    root = Path(root).resolve()
    files = [root / name for name in CANONICAL_ROOT_FILES]
    for directory, suffixes in CANONICAL_SOURCE_DIRS.items():
        base = root / directory
        if not base.exists():
            continue
        files.extend(
            p
            for p in base.rglob("*")
            if p.is_file()
            and p.suffix in suffixes
            and not any(_is_excluded_part(part) for part in p.relative_to(root).parts)
        )
    if any(not p.exists() or p.is_symlink() or not p.is_relative_to(root) for p in files):
        raise ValueError("Release sources must be regular files inside the package")
    return sorted(files, key=lambda p: p.relative_to(root).as_posix())


def compute_source_identity(root: Path = PACKAGE_ROOT) -> dict:
    root = Path(root).resolve()
    file_hashes: dict[str, str] = {}
    for path in collect_canonical_source_files(root):
        rel = path.relative_to(root).as_posix()
        file_hashes[rel] = hashlib.sha256(path.read_bytes()).hexdigest()

    outer = hashlib.sha256()
    for rel in sorted(file_hashes):
        outer.update(f"{rel}\0{file_hashes[rel]}\n".encode("utf-8"))
    source_digest = outer.hexdigest()
    short_hash = source_digest[:12]

    package = json.loads((root / "package.json").read_text())
    protocol_path = root / "contracts/protocol.json"
    protocol_bytes = protocol_path.read_bytes()
    protocol = json.loads(protocol_bytes)
    notebook_path = root / "notebooks/colab.ipynb"
    notebook_digest = hashlib.sha256(notebook_path.read_bytes()).hexdigest() if notebook_path.is_file() else None

    version = package["version"]
    return {
        "package_version": version,
        "protocol_version": protocol["protocol_version"],
        "orientation_contract": protocol["orientation_contract"],
        "release_id": f"monster-{version}-{short_hash}",
        "source_digest": source_digest,
        "source_short_hash": short_hash,
        "protocol_digest": hashlib.sha256(protocol_bytes).hexdigest(),
        "notebook_digest": notebook_digest,
        "source_file_count": len(file_hashes),
        "files": file_hashes,
    }


def runtime_metadata(package_root: Path | None = None) -> dict:
    root = Path(package_root).resolve() if package_root is not None else PACKAGE_ROOT
    identity = compute_source_identity(root)
    blender = json.loads((root / "contracts/blender-runtime.json").read_text())
    manifest_path = root / "release-manifest.json"
    manifest = json.loads(manifest_path.read_text()) if manifest_path.is_file() else None

    if manifest is not None:
        release_mode = "release-archive"
        manifest_digest = manifest.get("source_digest")
        manifest_release_id = manifest.get("release_id")
        manifest_verified = (
            manifest_digest == identity["source_digest"]
            and manifest_release_id == identity["release_id"]
            and manifest.get("package_version") == identity["package_version"]
            and manifest.get("protocol_version") == identity["protocol_version"]
        )
        release_integrity = "verified" if manifest_verified else "drifted"
    else:
        release_mode = "source-checkout"
        manifest_verified = None
        release_integrity = "source-live"
        manifest_release_id = None

    metadata = {
        "package_version": identity["package_version"],
        "blender_target": blender["blender_version"],
        "blender_python": blender["python_version"],
        "protocol_version": identity["protocol_version"],
        "orientation_contract": identity["orientation_contract"],
        "release_id": identity["release_id"],
        "release_mode": release_mode,
        "release_integrity": release_integrity,
        "manifest_verified": manifest_verified,
        "source_digest": identity["source_digest"],
        "source_short_hash": identity["source_short_hash"],
        "protocol_digest": identity["protocol_digest"],
        "notebook_digest": identity["notebook_digest"],
        "source_file_count": identity["source_file_count"],
    }
    if manifest is not None and not manifest_verified:
        metadata["manifest_release_id"] = manifest_release_id
        metadata["manifest_source_digest"] = manifest.get("source_digest")
    return metadata
