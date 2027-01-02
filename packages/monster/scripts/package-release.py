"""Create a Colab deployment bundle, without caches, credentials or outputs."""

from __future__ import annotations

import argparse
import gzip
import hashlib
import io
import json
import tarfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
# An explicit source allowlist keeps runtime credentials / model caches out of releases.
SOURCE_DIRS = {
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


def source_files(root=ROOT):
    root = Path(root).resolve()
    files = [root / name for name in ("package.json", "README.md", "LICENSE", "LICENSING.md", "THIRD_PARTY.md")]
    for directory, suffixes in SOURCE_DIRS.items():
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


def compute_contents_digest(contents: dict[str, bytes]) -> tuple[str, dict[str, str]]:
    file_hashes = {name: hashlib.sha256(data).hexdigest() for name, data in sorted(contents.items())}
    outer = hashlib.sha256()
    for name in sorted(file_hashes):
        outer.update(f"{name}\0{file_hashes[name]}\n".encode("utf-8"))
    return outer.hexdigest(), file_hashes


def build_release(output, root=ROOT):
    root = Path(root).resolve()
    contents = {p.relative_to(root).as_posix(): p.read_bytes() for p in source_files(root)}
    file_count = len(contents)
    version = json.loads(contents["package.json"])["version"]
    protocol = json.loads(contents["contracts/protocol.json"])
    source_digest, file_hashes = compute_contents_digest(contents)
    source_short_hash = source_digest[:12]
    release_id = f"monster-{version}-{source_short_hash}"
    protocol_digest = file_hashes["contracts/protocol.json"]
    notebook_digest = file_hashes["notebooks/colab.ipynb"]

    manifest = {
        "schema_version": 1,
        "release_id": release_id,
        "release_mode": "release-archive",
        "package_version": version,
        "protocol_version": protocol["protocol_version"],
        "orientation_contract": protocol["orientation_contract"],
        "source_digest": source_digest,
        "source_short_hash": source_short_hash,
        "protocol_digest": protocol_digest,
        "notebook_digest": notebook_digest,
        "file_count": file_count,
        "files": file_hashes,
    }
    contents["release-manifest.json"] = (json.dumps(manifest, indent=2) + "\n").encode()
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    archive = output / f"{release_id}.tar.gz"
    with archive.open("wb") as stream, gzip.GzipFile(filename="", fileobj=stream, mode="wb", mtime=0) as zipped:
        with tarfile.open(fileobj=zipped, mode="w") as tar:
            for name, data in sorted(contents.items()):
                info = tarfile.TarInfo("monster/" + name)
                info.size, info.mtime, info.mode = len(data), 0, 0o644
                tar.addfile(info, io.BytesIO(data))
    archive_sha256 = hashlib.sha256(archive.read_bytes()).hexdigest()
    notebook = json.loads(contents["notebooks/colab.ipynb"])
    for cell in notebook["cells"]:
        cell["source"] = [
            line.replace(
                'RELEASE_ARCHIVE = ""',
                f'RELEASE_ARCHIVE = "/content/drive/MyDrive/MonsterStudio/releases/{archive.name}"',
            ).replace(
                'EXPECTED_RELEASE_ID = ""',
                f'EXPECTED_RELEASE_ID = "{release_id}"',
            )
            for line in cell["source"]
        ]
    notebook_path = output / f"{release_id}.ipynb"
    notebook_path.write_text(json.dumps(notebook, ensure_ascii=False, indent=2) + "\n")
    return {
        "release_id": release_id,
        "package_version": version,
        "protocol_version": protocol["protocol_version"],
        "source_digest": source_digest,
        "source_short_hash": source_short_hash,
        "protocol_digest": protocol_digest,
        "notebook_digest": notebook_digest,
        "archive": str(archive),
        "archive_sha256": archive_sha256,
        "notebook": str(notebook_path),
        "file_count": file_count,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", default=str(ROOT / "dist"))
    print(json.dumps(build_release(parser.parse_args().output), ensure_ascii=False, indent=2))
