import assert from "node:assert/strict";
import { existsSync, mkdirSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import path from "node:path";
import test from "node:test";
import {
  SKILLS_MANIFEST_RELATIVE_PATH,
  buildControlledSkillsManifest,
  exportPackageSkills,
} from "./export-package-skills.mjs";

function fixture(run) {
  const repo = mkdtempSync(path.join(tmpdir(), "studio-package-skills-"));
  try {
    const source = path.join(repo, "packages/monster/skills/monster-workflow");
    mkdirSync(path.join(source, "references"), { recursive: true });
    writeFileSync(path.join(source, "SKILL.md"), "[SOP](references/sop.md)\n");
    writeFileSync(path.join(source, "references/sop.md"), "Review material\n");
    run(repo, source, path.join(repo, "skills/monster-workflow"));
  } finally {
    rmSync(repo, { recursive: true, force: true });
  }
}

test("package skills export with self-contained references and update without stale files", () => {
  fixture((repo, source, target) => {
    exportPackageSkills(repo);
    assert.equal(readFileSync(path.join(target, "references/sop.md"), "utf8"), "Review material\n");
    writeFileSync(path.join(source, "references/sop.md"), "Updated review material\n");
    writeFileSync(path.join(target, "references/stale.md"), "old generated file\n");
    exportPackageSkills(repo);
    assert.equal(readFileSync(path.join(target, "references/sop.md"), "utf8"), "Updated review material\n");
    assert.equal(existsSync(path.join(target, "references/stale.md")), false);
    assert.equal(JSON.parse(readFileSync(path.join(target, ".package-skill.json"), "utf8")).source,
      "packages/monster/skills/monster-workflow");
  });
});

test("package export preserves a hand-maintained skill on name collision", () => {
  fixture((repo, _source, target) => {
    mkdirSync(target, { recursive: true });
    writeFileSync(path.join(target, "SKILL.md"), "hand-maintained\n");
    assert.throws(() => exportPackageSkills(repo), /conflicts with an existing skill/);
    assert.equal(readFileSync(path.join(target, "SKILL.md"), "utf8"), "hand-maintained\n");
  });
});

test("controlled skills manifest covers both root skills and package-exported skills with SHA-256 digests", () => {
  fixture((repo) => {
    const rootSkill = path.join(repo, "skills/game-studio");
    mkdirSync(rootSkill, { recursive: true });
    writeFileSync(path.join(rootSkill, "SKILL.md"), "# Root Skill v1\n");

    exportPackageSkills(repo);
    const manifestPath = path.join(repo, SKILLS_MANIFEST_RELATIVE_PATH);
    assert.equal(existsSync(manifestPath), true);
    const manifestV1 = JSON.parse(readFileSync(manifestPath, "utf8"));
    assert.equal(manifestV1.skillCount, 2);
    assert.equal(manifestV1.rootSkillCount, 1);
    assert.equal(manifestV1.packageSkillCount, 1);
    assert.equal(manifestV1.skills["game-studio"].kind, "root");
    assert.equal(manifestV1.skills["game-studio"].source, "skills/game-studio");
    assert.equal(manifestV1.skills["monster-workflow"].kind, "package");
    assert.equal(
      manifestV1.skills["monster-workflow"].source,
      "packages/monster/skills/monster-workflow",
    );
    // Root git-tracked skill directory stays clean without injected marker file
    assert.equal(existsSync(path.join(rootSkill, ".package-skill.json")), false);

    // 1-byte change in root skill alters both its contentDigest and aggregate manifest digest
    writeFileSync(path.join(rootSkill, "SKILL.md"), "# Root Skill v2\n");
    const manifestV2 = buildControlledSkillsManifest(repo);
    assert.notEqual(
      manifestV2.skills["game-studio"].contentDigest,
      manifestV1.skills["game-studio"].contentDigest,
    );
    assert.notEqual(manifestV2.digest, manifestV1.digest);
  });
});
