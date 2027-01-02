"""D3 release identity regression tests: unified source/archive identity, same-version distinction, tamper, binding & legacy notebook compat."""

from __future__ import annotations

import ast
import gzip
import importlib.util
import io
import json
import re
import shutil
import sys
import tarfile
import tempfile
import unittest
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "worker") not in sys.path:
    sys.path.insert(0, str(ROOT / "worker"))


def _load(name: str, rel_path: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / rel_path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


package_release = _load("monster_package_release_d3", "scripts/package-release.py")
install_release = _load("monster_install_release_d3", "scripts/install-release.py")
runtime_metadata_mod = _load("monster_runtime_metadata_d3", "worker/runtime_metadata.py")


def _copy_canonical_package(dst: Path) -> Path:
    dst.mkdir(parents=True, exist_ok=True)
    for src_file in package_release.source_files(ROOT):
        rel = src_file.relative_to(ROOT)
        target = dst / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src_file, target)
    return dst


def _build_legacy_two_arg_archive(archive_path: Path) -> None:
    """Create a synthetic legacy e82dc67-style archive whose install_release accepts only (archive, releases_root)."""
    legacy_installer = """
from pathlib import Path
import shutil, tarfile, tempfile

def install_release(archive, releases_root):
    releases_root = Path(releases_root).resolve()
    releases_root.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=".legacy-", dir=releases_root))
    with tarfile.open(archive, "r:gz") as tar:
        tar.extractall(staging, filter="data")
    dest = releases_root / "monster-0.4.0"
    if dest.exists():
        shutil.rmtree(dest)
    staging.rename(dest)
    return dest / "monster"
"""
    files = {
        "monster/scripts/install-release.py": legacy_installer.encode("utf-8"),
        "monster/scripts/colab_runtime.py": (ROOT / "scripts/colab_runtime.py").read_bytes(),
        "monster/package.json": (ROOT / "package.json").read_bytes(),
    }
    with archive_path.open("wb") as stream, gzip.GzipFile(filename="", fileobj=stream, mode="wb", mtime=0) as zipped:
        with tarfile.open(fileobj=zipped, mode="w") as tar:
            for name, data in sorted(files.items()):
                info = tarfile.TarInfo(name)
                info.size, info.mtime, info.mode = len(data), 0, 0o644
                tar.addfile(info, io.BytesIO(data))


class ReleaseIdentityD3Tests(unittest.TestCase):
    def test_source_and_archive_report_identical_content_hashed_release_id(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source_meta = runtime_metadata_mod.runtime_metadata(ROOT)
            self.assertNotEqual(source_meta["release_id"], "source-checkout")
            self.assertRegex(
                source_meta["release_id"],
                rf"^monster-{re.escape(source_meta['package_version'])}-[0-9a-f]{{12}}$",
            )
            self.assertEqual(source_meta["release_mode"], "source-checkout")
            self.assertEqual(source_meta["release_integrity"], "source-live")
            self.assertIsNone(source_meta["manifest_verified"])

            built = package_release.build_release(root / "dist", root=ROOT)
            self.assertEqual(built["release_id"], source_meta["release_id"])
            self.assertEqual(built["source_digest"], source_meta["source_digest"])
            self.assertEqual(built["protocol_digest"], source_meta["protocol_digest"])
            self.assertEqual(built["notebook_digest"], source_meta["notebook_digest"])

            unpacked = install_release.install_release(
                built["archive"],
                root / "installed",
                expected_release_id=built["release_id"],
                expected_source_digest=built["source_digest"],
            )
            archive_meta = runtime_metadata_mod.runtime_metadata(unpacked)
            self.assertEqual(archive_meta["release_id"], source_meta["release_id"])
            self.assertEqual(archive_meta["source_digest"], source_meta["source_digest"])
            self.assertEqual(archive_meta["release_mode"], "release-archive")
            self.assertEqual(archive_meta["release_integrity"], "verified")
            self.assertTrue(archive_meta["manifest_verified"])

            self.assertEqual(archive_meta["package_version"], source_meta["package_version"])
            self.assertEqual(archive_meta["protocol_version"], source_meta["protocol_version"])
            self.assertEqual(archive_meta["orientation_contract"], source_meta["orientation_contract"])
            self.assertEqual(archive_meta["blender_target"], source_meta["blender_target"])
            self.assertEqual(archive_meta["blender_python"], source_meta["blender_python"])

    def test_same_version_different_source_is_100_percent_distinguishable(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            copy_a = _copy_canonical_package(root / "pkg_a")
            copy_b = _copy_canonical_package(root / "pkg_b")

            runner_b = copy_b / "worker/pipeline_runner.py"
            runner_b.write_text(runner_b.read_text() + "\n# d3 source distinction marker\n")

            meta_a = runtime_metadata_mod.runtime_metadata(copy_a)
            meta_b = runtime_metadata_mod.runtime_metadata(copy_b)
            self.assertEqual(meta_a["package_version"], meta_b["package_version"])
            self.assertNotEqual(meta_a["source_digest"], meta_b["source_digest"])
            self.assertNotEqual(meta_a["release_id"], meta_b["release_id"])

            rel_a = package_release.build_release(root / "out_a", root=copy_a)
            rel_b = package_release.build_release(root / "out_b", root=copy_b)
            self.assertEqual(rel_a["release_id"], meta_a["release_id"])
            self.assertEqual(rel_b["release_id"], meta_b["release_id"])
            self.assertNotEqual(rel_a["release_id"], rel_b["release_id"])
            self.assertNotEqual(Path(rel_a["archive"]).name, Path(rel_b["archive"]).name)

    def test_tampered_archive_and_mismatched_expected_release_id_are_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            built = package_release.build_release(root / "dist", root=ROOT)

            with self.assertRaisesRegex(ValueError, "Release ID mismatch"):
                install_release.install_release(
                    built["archive"],
                    root / "bad_install",
                    expected_release_id="monster-0.4.0-000000000000",
                )

            nb = json.loads(Path(built["notebook"]).read_text())
            cell_src = "".join(nb["cells"][1]["source"])
            self.assertIn(f'EXPECTED_RELEASE_ID = "{built["release_id"]}"', cell_src)
            self.assertIn(Path(built["archive"]).name, cell_src)

            unpacked = install_release.install_release(built["archive"], root / "installed")
            target = unpacked / "worker/pipeline_runner.py"
            target.write_text(target.read_text() + "\n# tampered\n")

            with self.assertRaisesRegex(ValueError, "content digest|does not match"):
                install_release.verify_package(unpacked)

            drifted_meta = runtime_metadata_mod.runtime_metadata(unpacked)
            self.assertEqual(drifted_meta["release_mode"], "release-archive")
            self.assertFalse(drifted_meta["manifest_verified"])
            self.assertEqual(drifted_meta["release_integrity"], "drifted")
            self.assertNotEqual(drifted_meta["release_id"], built["release_id"])
            self.assertEqual(drifted_meta["manifest_release_id"], built["release_id"])

    def test_notebook_handles_legacy_two_arg_archive_when_expected_id_empty_and_rejects_when_set(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            legacy_archive = root / "monster-0.4.0-legacy.tar.gz"
            _build_legacy_two_arg_archive(legacy_archive)

            notebook = json.loads((ROOT / "notebooks/colab.ipynb").read_text())
            base_source = "".join(notebook["cells"][1]["source"])
            base_source = base_source.replace(
                'RELEASE_ARCHIVE = ""',
                f'RELEASE_ARCHIVE = "{legacy_archive}"',
            )
            base_source = base_source.replace("/content/monster-releases", str(root / "versions"))

            def _exec_cell(src: str):
                tree = ast.parse(src)
                self.assertIsInstance(tree.body[-1], ast.Expr)
                tree.body.pop()
                google, colab = ModuleType("google"), ModuleType("google.colab")
                colab.drive = SimpleNamespace(mount=lambda directory: None)
                with patch.dict(sys.modules, {"google": google, "google.colab": colab}):
                    ns = {"__name__": "__legacy_compat_test__"}
                    exec(compile(tree, "colab.ipynb", "exec"), ns)
                return ns

            # 1. Empty EXPECTED_RELEASE_ID -> legacy 2-arg archive installs cleanly!
            ns_ok = _exec_cell(base_source)
            self.assertEqual(ns_ok["MONSTER_PACKAGE"], (root / "versions/monster-0.4.0/monster").resolve())

            # 2. Non-empty EXPECTED_RELEASE_ID -> legacy 2-arg installer MUST be rejected (no silent downgrade!)
            strict_source = base_source.replace(
                'EXPECTED_RELEASE_ID = ""',
                'EXPECTED_RELEASE_ID = "monster-0.4.0-abcdef012345"',
            )
            with self.assertRaisesRegex(ValueError, "EXPECTED_RELEASE_ID"):
                _exec_cell(strict_source)

    def test_protected_dirs_with_allowed_extensions_excluded_from_identity_and_archive(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            pkg_copy = _copy_canonical_package(root / "pkg")
            baseline_meta = runtime_metadata_mod.runtime_metadata(pkg_copy)

            skill_dir = pkg_copy / "skills/monster-workflow"
            planted = [
                "scratch/notes.md",
                ".game-studio/brief.md",
                ".venv/lib/sample.py",
                "var/user.txt",
            ]
            for rel in planted:
                full = skill_dir / rel
                full.parent.mkdir(parents=True, exist_ok=True)
                full.write_text(f"protected {rel}\n")

            after_meta = runtime_metadata_mod.runtime_metadata(pkg_copy)
            self.assertEqual(after_meta["release_id"], baseline_meta["release_id"])
            self.assertEqual(after_meta["source_digest"], baseline_meta["source_digest"])

            built = package_release.build_release(root / "dist", root=pkg_copy)
            self.assertEqual(built["release_id"], baseline_meta["release_id"])
            with tarfile.open(built["archive"], "r:gz") as tar:
                names = tar.getnames()
            for rel in planted:
                self.assertFalse(any(rel in n for n in names), f"archive must exclude {rel}")


if __name__ == "__main__":
    unittest.main()
