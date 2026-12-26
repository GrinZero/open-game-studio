import { test } from "node:test";
import assert from "node:assert/strict";
import { createHash } from "node:crypto";
import {
  existsSync,
  mkdirSync,
  mkdtempSync,
  readFileSync,
  rmSync,
  symlinkSync,
  writeFileSync,
} from "node:fs";
import path from "node:path";
import os from "node:os";
import {
  SKILL_MARKER_FILE,
  mirrorSkillDir,
  syncSkillsRoot,
} from "../scripts/sync-skill-mirror.mjs";

function sha256(text: string): string {
  return createHash("sha256").update(text).digest("hex");
}

function writeManagedSkill(dir: string, source: string, files: Record<string, string>) {
  mkdirSync(dir, { recursive: true });
  const managedFiles: Record<string, string> = {};
  for (const [rel, content] of Object.entries(files)) {
    const full = path.join(dir, rel);
    mkdirSync(path.dirname(full), { recursive: true });
    writeFileSync(full, content);
    managedFiles[rel] = sha256(content);
  }
  writeFileSync(
    path.join(dir, SKILL_MARKER_FILE),
    JSON.stringify({ source, managedFiles }, null, 2),
  );
}

test("mirrorSkillDir deletes only unmodified stale managed files and preserves user files", () => {
  const tmp = mkdtempSync(path.join(os.tmpdir(), "sync-mirror-prod-"));
  try {
    const root = path.join(tmp, "skills-dst");
    const src = path.join(tmp, "src", "monster-workflow");
    const dst = path.join(root, "monster-workflow");

    writeManagedSkill(src, "monster-workflow", {
      "SKILL.md": "new skill v2",
      "references/legacy-v3-colab.md": "legacy doc",
    });
    writeManagedSkill(dst, "monster-workflow", {
      "SKILL.md": "old skill v1",
      "references/orientation-contract.md": "stale unmodified",
      "references/user-edited.md": "original content",
    });
    // User modifies one previously managed file and adds one unmanaged file
    writeFileSync(path.join(dst, "references", "user-edited.md"), "user modified content");
    writeFileSync(path.join(dst, "references", "my-notes.md"), "keep me");

    const res = mirrorSkillDir(src, dst, { allowedRoot: root, sourceId: "monster-workflow" });
    assert.deepEqual(res.removedFiles, ["references/orientation-contract.md"]);
    assert.deepEqual(res.skippedUserFiles, ["references/user-edited.md"]);
    assert.equal(existsSync(path.join(dst, "references", "orientation-contract.md")), false);
    assert.equal(readFileSync(path.join(dst, "references", "user-edited.md"), "utf8"), "user modified content");
    assert.equal(readFileSync(path.join(dst, "references", "my-notes.md"), "utf8"), "keep me");
    assert.equal(readFileSync(path.join(dst, "references", "legacy-v3-colab.md"), "utf8"), "legacy doc");
    assert.equal(readFileSync(path.join(dst, "SKILL.md"), "utf8"), "new skill v2");
  } finally {
    rmSync(tmp, { recursive: true, force: true });
  }
});

test("mirrorSkillDir rejects symlink target, symlink subdir, unmanaged dir, missing SKILL.md, and root paths", () => {
  const tmp = mkdtempSync(path.join(os.tmpdir(), "sync-mirror-sec-"));
  try {
    const srcRoot = path.join(tmp, "src-root");
    const dstRoot = path.join(tmp, "dst-root");
    const outside = path.join(tmp, "outside-victim");
    mkdirSync(dstRoot, { recursive: true });
    mkdirSync(outside, { recursive: true });
    writeFileSync(path.join(outside, "my-file.txt"), "precious");

    const src = path.join(srcRoot, "monster-workflow");
    writeManagedSkill(src, "monster-workflow", { "SKILL.md": "skill" });

    // 1. Symlink target pointing outside MUST be rejected without deleting outside file
    const symDst = path.join(dstRoot, "monster-workflow");
    symlinkSync(outside, symDst);
    assert.throws(
      () => mirrorSkillDir(src, symDst, { allowedRoot: dstRoot, sourceId: "monster-workflow" }),
      /符号链接/,
    );
    assert.equal(existsSync(path.join(outside, "my-file.txt")), true);
    rmSync(symDst, { force: true });

    // 2. Symlink subdirectory inside managed dst MUST be rejected
    writeManagedSkill(symDst, "monster-workflow", { "SKILL.md": "old" });
    symlinkSync(outside, path.join(symDst, "sublink"));
    assert.throws(
      () => mirrorSkillDir(src, symDst, { allowedRoot: dstRoot, sourceId: "monster-workflow" }),
      /符号链接/,
    );
    assert.equal(existsSync(path.join(outside, "my-file.txt")), true);
    rmSync(symDst, { recursive: true, force: true });

    // 3. Unmanaged user directory without .package-skill.json MUST be rejected
    mkdirSync(symDst, { recursive: true });
    writeFileSync(path.join(symDst, "my-own-file.txt"), "user owns this");
    assert.throws(
      () => mirrorSkillDir(src, symDst, { allowedRoot: dstRoot, sourceId: "monster-workflow" }),
      /非本工具管理|来源不匹配/,
    );
    assert.equal(existsSync(path.join(symDst, "my-own-file.txt")), true);

    // syncSkillsRoot with skipUnmanaged leaves user directory untouched
    const syncRes = syncSkillsRoot(srcRoot, dstRoot, { skipUnmanaged: true });
    assert.equal(syncRes.length, 0);
    assert.equal(existsSync(path.join(symDst, "my-own-file.txt")), true);

    // 4. Missing SKILL.md rejected
    const badSrc = path.join(srcRoot, "broken-skill");
    mkdirSync(badSrc, { recursive: true });
    writeFileSync(path.join(badSrc, "README.md"), "no skill md");
    assert.throws(
      () => mirrorSkillDir(badSrc, path.join(dstRoot, "broken-skill"), { allowedRoot: dstRoot }),
      /SKILL\.md/,
    );

    // 5. Empty and root paths rejected
    assert.throws(() => mirrorSkillDir("", symDst), /不能为空/);
    assert.throws(() => mirrorSkillDir(src, "/"), /根目录/);
  } finally {
    rmSync(tmp, { recursive: true, force: true });
  }
});

test("mirrorSkillDir rejects in-use user-modified and colliding unmanaged files, and removes empty subdirs via rmdirSync", () => {
  const tmp = mkdtempSync(path.join(os.tmpdir(), "sync-mirror-r2-"));
  try {
    const root = path.join(tmp, "dst-root");
    const src = path.join(tmp, "src", "monster-workflow");
    const dst = path.join(root, "monster-workflow");

    // 1. User modified an in-use managed file while upstream also updates it -> abort with conflict, preserve file
    writeManagedSkill(src, "monster-workflow", {
      "SKILL.md": "upstream v2",
      "references/guide.md": "upstream guide v2",
    });
    writeManagedSkill(dst, "monster-workflow", {
      "SKILL.md": "upstream v1",
      "references/guide.md": "upstream guide v1",
    });
    writeFileSync(path.join(dst, "references", "guide.md"), "user customized guide");
    assert.throws(
      () => mirrorSkillDir(src, dst, { allowedRoot: root, sourceId: "monster-workflow" }),
      /冲突.*guide\.md/,
    );
    assert.equal(readFileSync(path.join(dst, "references", "guide.md"), "utf8"), "user customized guide");
    assert.equal(readFileSync(path.join(dst, "SKILL.md"), "utf8"), "upstream v1");

    // 2. User created an unmanaged file whose path collides with a brand-new upstream file -> abort cleanly
    writeManagedSkill(dst, "monster-workflow", { "SKILL.md": "upstream v1" });
    writeFileSync(path.join(dst, "references", "guide.md"), "user own guide");
    assert.throws(
      () => mirrorSkillDir(src, dst, { allowedRoot: root, sourceId: "monster-workflow" }),
      /冲突.*guide\.md/,
    );
    assert.equal(readFileSync(path.join(dst, "references", "guide.md"), "utf8"), "user own guide");

    // 3. Removing the last file inside a managed subdirectory deletes both file AND empty subdir (no ERR_FS_EISDIR)
    rmSync(dst, { recursive: true, force: true });
    writeManagedSkill(dst, "monster-workflow", {
      "SKILL.md": "upstream v1",
      "old_sub/nested/leaf.txt": "obsolete",
    });
    writeManagedSkill(src, "monster-workflow", {
      "SKILL.md": "upstream v2",
    });
    const res = mirrorSkillDir(src, dst, { allowedRoot: root, sourceId: "monster-workflow" });
    assert.deepEqual(res.removedFiles, ["old_sub/nested/leaf.txt"]);
    assert.equal(existsSync(path.join(dst, "old_sub", "nested", "leaf.txt")), false);
    assert.equal(existsSync(path.join(dst, "old_sub", "nested")), false);
    assert.equal(existsSync(path.join(dst, "old_sub")), false);
    assert.equal(readFileSync(path.join(dst, "SKILL.md"), "utf8"), "upstream v2");
  } finally {
    rmSync(tmp, { recursive: true, force: true });
  }
});
