"""D3 release identity regression tests: unified source/archive identity, same-version distinction, tamper & binding gates."""
from __future__ import annotations

import importlib.util
import json
import re
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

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

            # Existing semantic fields preserved intact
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

            # Keep identical package.json version, change 1 byte in worker source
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

            # Wrong expected_release_id must be rejected at install time
            with self.assertRaisesRegex(ValueError, "Release ID mismatch"):
                install_release.install_release(
                    built["archive"],
                    root / "bad_install",
                    expected_release_id="monster-0.4.0-000000000000",
                )

            # Generated notebook embeds EXPECTED_RELEASE_ID matching archive release_id
            nb = json.loads(Path(built["notebook"]).read_text())
            cell_src = "".join(nb["cells"][1]["source"])
            self.assertIn(f'EXPECTED_RELEASE_ID = "{built["release_id"]}"', cell_src)
            self.assertIn(Path(built["archive"]).name, cell_src)

            # Unpack clean, then tamper 1 byte -> verify_package rejects & runtime_metadata flags drift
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


if __name__ == "__main__":
    unittest.main()
