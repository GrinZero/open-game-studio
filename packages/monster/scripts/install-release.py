"""Unpack a Monster deployment into an isolated version directory."""

from __future__ import annotations

import hashlib
import json
import shutil
import tarfile
import tempfile
from pathlib import Path, PurePosixPath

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


def _compute_unpacked_digest(package: Path) -> tuple[str, dict[str, str]]:
    file_hashes: dict[str, str] = {}
    for file_path in sorted(package.rglob("*"), key=lambda p: p.relative_to(package).as_posix()):
        if not file_path.is_file():
            continue
        rel_parts = file_path.relative_to(package).parts
        rel = file_path.relative_to(package).as_posix()
        if rel == "release-manifest.json" or any(_is_excluded_part(part) for part in rel_parts):
            continue
        file_hashes[rel] = hashlib.sha256(file_path.read_bytes()).hexdigest()
    outer = hashlib.sha256()
    for rel in sorted(file_hashes):
        outer.update(f"{rel}\0{file_hashes[rel]}\n".encode("utf-8"))
    return outer.hexdigest(), file_hashes


def verify_package(package, expected_release_id: str = "", expected_source_digest: str = ""):
    package = Path(package).resolve()
    manifest = json.loads((package / "release-manifest.json").read_text())
    package_json = json.loads((package / "package.json").read_text())
    protocol = json.loads((package / "contracts/protocol.json").read_text())

    computed_digest, computed_files = _compute_unpacked_digest(package)
    expected_id = f"monster-{package_json['version']}-{computed_digest[:12]}"

    if (
        manifest.get("package_version") != package_json["version"]
        or manifest.get("protocol_version") != protocol["protocol_version"]
        or manifest.get("source_digest") != computed_digest
        or manifest.get("release_id") != expected_id
    ):
        raise ValueError("Release metadata or content digest does not match its contents")

    if isinstance(manifest.get("files"), dict) and manifest["files"] != computed_files:
        raise ValueError("Release file manifest does not match unpacked contents")

    if expected_release_id and manifest.get("release_id") != expected_release_id:
        raise ValueError(f"Release ID mismatch: expected {expected_release_id}, got {manifest.get('release_id')}")
    if expected_source_digest and manifest.get("source_digest") != expected_source_digest:
        raise ValueError(
            f"Release source digest mismatch: expected {expected_source_digest}, got {manifest.get('source_digest')}"
        )
    return manifest


def install_release(archive, releases_root, expected_release_id: str = "", expected_source_digest: str = ""):
    archive = Path(archive)
    if not archive.is_file():
        raise ValueError("Deployment archive not found")
    releases_root = Path(releases_root).resolve()
    releases_root.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=".install-", dir=releases_root))
    try:
        with tarfile.open(archive, "r:gz") as tar:
            members = tar.getmembers()
            if len({m.name for m in members}) != len(members):
                raise ValueError("Duplicate archive entries")
            if sum(m.size for m in members) > 32 * 1024 * 1024:
                raise ValueError("Deployment archive exceeds 32 MiB")
            for member in members:
                name = PurePosixPath(member.name)
                if (
                    not member.isfile()
                    or name.is_absolute()
                    or ".." in name.parts
                    or not name.parts
                    or name.parts[0] != "monster"
                ):
                    raise ValueError("Invalid archive entry")
            tar.extractall(staging, members=members, filter="data")
        manifest = verify_package(
            staging / "monster",
            expected_release_id=expected_release_id,
            expected_source_digest=expected_source_digest,
        )
        destination = releases_root / manifest["release_id"]
        if destination.exists():
            shutil.rmtree(destination)
        staging.rename(destination)
    finally:
        if staging.exists():
            shutil.rmtree(staging)
    return destination / "monster"
