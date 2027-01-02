import assert from "node:assert/strict";
import {
  cpSync,
  existsSync,
  mkdirSync,
  mkdtempSync,
  readFileSync,
  rmSync,
  statSync,
  symlinkSync,
  writeFileSync,
} from "node:fs";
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

test("package skills export with self-contained references and remove only verified stale managed files", () => {
  fixture((repo, source, target) => {
    writeFileSync(
      path.join(source, "references/stale.md"),
      "old generated file\n",
    );
    exportPackageSkills(repo);
    assert.equal(
      readFileSync(path.join(target, "references/sop.md"), "utf8"),
      "Review material\n",
    );
    assert.equal(existsSync(path.join(target, "references/stale.md")), true);

    // Update one file, remove managed stale.md from source, and place an unmanaged user-notes.md in target
    writeFileSync(
      path.join(source, "references/sop.md"),
      "Updated review material\n",
    );
    rmSync(path.join(source, "references/stale.md"));
    writeFileSync(
      path.join(target, "user-notes.md"),
      "keep unmanaged user notes\n",
    );

    exportPackageSkills(repo);
    assert.equal(
      readFileSync(path.join(target, "references/sop.md"), "utf8"),
      "Updated review material\n",
    );
    assert.equal(existsSync(path.join(target, "references/stale.md")), false);
    assert.equal(
      readFileSync(path.join(target, "user-notes.md"), "utf8"),
      "keep unmanaged user notes\n",
    );
    assert.equal(
      JSON.parse(readFileSync(path.join(target, ".package-skill.json"), "utf8"))
        .source,
      "packages/monster/skills/monster-workflow",
    );
  });
});

test("package export preserves a hand-maintained skill on name collision", () => {
  fixture((repo, _source, target) => {
    mkdirSync(target, { recursive: true });
    writeFileSync(path.join(target, "SKILL.md"), "hand-maintained\n");
    assert.throws(
      () => exportPackageSkills(repo),
      /conflicts with an existing skill/,
    );
    assert.equal(
      readFileSync(path.join(target, "SKILL.md"), "utf8"),
      "hand-maintained\n",
    );
  });
});

test("Round 2 P0: exportPackageSkills rejects symlinked target or skills parent dir and preserves external files, user-notes.md, and inodes", () => {
  fixture((repo, source, target) => {
    // First do a legitimate export to generate a real .package-skill.json marker
    exportPackageSkills(repo);

    // Copy the exported skill to an external directory outside the repo, hand-edit SKILL.md, add user-notes.md
    const externalParent = mkdtempSync(
      path.join(tmpdir(), "studio-export-ext-"),
    );
    try {
      const externalSkill = path.join(externalParent, "monster-workflow");
      cpSync(target, externalSkill, { recursive: true });
      writeFileSync(
        path.join(externalSkill, "SKILL.md"),
        "# user edited external SKILL.md\n",
      );
      writeFileSync(
        path.join(externalSkill, "user-notes.md"),
        "precious external user notes\n",
      );

      const skillInoBefore = statSync(path.join(externalSkill, "SKILL.md"), {
        bigint: true,
      }).ino;
      const notesInoBefore = statSync(
        path.join(externalSkill, "user-notes.md"),
        { bigint: true },
      ).ino;

      // Case 1: skills/monster-workflow is a symlink to externalSkill
      rmSync(target, { recursive: true, force: true });
      symlinkSync(externalSkill, target);
      assert.throws(() => exportPackageSkills(repo), /符号链接/);
      assert.equal(
        readFileSync(path.join(externalSkill, "SKILL.md"), "utf8"),
        "# user edited external SKILL.md\n",
      );
      assert.equal(
        readFileSync(path.join(externalSkill, "user-notes.md"), "utf8"),
        "precious external user notes\n",
      );
      assert.equal(
        statSync(path.join(externalSkill, "SKILL.md"), { bigint: true }).ino,
        skillInoBefore,
      );
      assert.equal(
        statSync(path.join(externalSkill, "user-notes.md"), { bigint: true })
          .ino,
        notesInoBefore,
      );

      // Case 2: upper `skills/` directory itself is a symlink to externalParent
      const skillsRoot = path.join(repo, "skills");
      rmSync(skillsRoot, { recursive: true, force: true });
      symlinkSync(externalParent, skillsRoot);
      assert.throws(() => exportPackageSkills(repo), /符号链接/);
      assert.equal(
        readFileSync(path.join(externalSkill, "SKILL.md"), "utf8"),
        "# user edited external SKILL.md\n",
      );
      assert.equal(
        readFileSync(path.join(externalSkill, "user-notes.md"), "utf8"),
        "precious external user notes\n",
      );
      assert.equal(
        statSync(path.join(externalSkill, "SKILL.md"), { bigint: true }).ino,
        skillInoBefore,
      );
      assert.equal(
        statSync(path.join(externalSkill, "user-notes.md"), { bigint: true })
          .ino,
        notesInoBefore,
      );

      // Case 3: regular (non-symlink) target with user-modified managed file refuses to overwrite
      rmSync(skillsRoot, { force: true });
      exportPackageSkills(repo);
      writeFileSync(
        path.join(target, "SKILL.md"),
        "# locally modified exported skill\n",
      );
      writeFileSync(
        path.join(source, "SKILL.md"),
        "# upstream updated skill\n",
      );
      assert.throws(
        () => exportPackageSkills(repo),
        /Refusing to overwrite unmanaged or modified files/,
      );
      assert.equal(
        readFileSync(path.join(target, "SKILL.md"), "utf8"),
        "# locally modified exported skill\n",
      );
    } finally {
      rmSync(externalParent, { recursive: true, force: true });
    }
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
    assert.equal(
      existsSync(path.join(rootSkill, ".package-skill.json")),
      false,
    );

    writeFileSync(path.join(rootSkill, "SKILL.md"), "# Root Skill v2\n");
    const manifestV2 = buildControlledSkillsManifest(repo);
    assert.notEqual(
      manifestV2.skills["game-studio"].contentDigest,
      manifestV1.skills["game-studio"].contentDigest,
    );
    assert.notEqual(manifestV2.digest, manifestV1.digest);
  });
});

test("repeated exportPackageSkills performs 0 rewrites (preserves inodes and mtime) and excludes protected runtime files", () => {
  fixture((repo, source, target) => {
    writeFileSync(path.join(source, ".env.local"), "SECRET=1\n");
    writeFileSync(path.join(source, "endpoint_registry.json"), '{"token":"x"}');
    mkdirSync(path.join(source, ".game-studio"), { recursive: true });
    writeFileSync(path.join(source, ".game-studio/registry.sqlite"), "db");
    mkdirSync(path.join(source, "scratch"), { recursive: true });
    writeFileSync(path.join(source, "scratch/project.dummy"), "scratch");

    const first = exportPackageSkills(repo);
    assert.equal(first[0].unchanged, false);
    assert.equal(existsSync(path.join(target, ".env.local")), false);
    assert.equal(
      existsSync(path.join(target, "endpoint_registry.json")),
      false,
    );
    assert.equal(existsSync(path.join(target, ".game-studio")), false);
    assert.equal(existsSync(path.join(target, "scratch")), false);

    const skillMdStat1 = statSync(path.join(target, "SKILL.md"), {
      bigint: true,
    });
    const markerStat1 = statSync(path.join(target, ".package-skill.json"), {
      bigint: true,
    });
    const manifestStat1 = statSync(
      path.join(repo, SKILLS_MANIFEST_RELATIVE_PATH),
      { bigint: true },
    );

    const second = exportPackageSkills(repo);
    assert.equal(second[0].unchanged, true);

    const skillMdStat2 = statSync(path.join(target, "SKILL.md"), {
      bigint: true,
    });
    const markerStat2 = statSync(path.join(target, ".package-skill.json"), {
      bigint: true,
    });
    const manifestStat2 = statSync(
      path.join(repo, SKILLS_MANIFEST_RELATIVE_PATH),
      { bigint: true },
    );

    assert.equal(skillMdStat2.ino, skillMdStat1.ino);
    assert.equal(skillMdStat2.mtimeNs, skillMdStat1.mtimeNs);
    assert.equal(markerStat2.ino, markerStat1.ino);
    assert.equal(markerStat2.mtimeNs, markerStat1.mtimeNs);
    assert.equal(manifestStat2.ino, manifestStat1.ino);
    assert.equal(manifestStat2.mtimeNs, manifestStat1.mtimeNs);
  });
});
