import { test } from "node:test";
import assert from "node:assert/strict";
import { spawnSync } from "node:child_process";
import {
  cpSync,
  mkdirSync,
  mkdtempSync,
  readFileSync,
  renameSync,
  rmSync,
  writeFileSync,
} from "node:fs";
import os from "node:os";
import path from "node:path";
import {
  EXPECTED_ROOT_SKILLS,
  exportPackageSkills,
} from "../scripts/export-package-skills.mjs";
import {
  RELEASE_MANIFEST_RELATIVE_PATH,
  buildReleaseManifest,
  computeMonsterIdentity,
  computeRootSourceDigest,
  readTarGzEntries,
  sha256Bytes,
  verifyMonsterArchive,
  verifyReleaseSurfaces,
  writeReleaseManifest,
} from "../scripts/release-manifest.mjs";
import { verifyDistribution } from "../scripts/check-distribution.mjs";
import { syncRuntime } from "../scripts/sync-runtime.mjs";

function createDistributionFixture(
  tmpRoot: string,
  versionMarker = "v0.1.14-20261231201500",
) {
  const repo = path.join(tmpRoot, "repo");
  mkdirSync(path.join(repo, "src/shared"), { recursive: true });
  mkdirSync(path.join(repo, "src/server"), { recursive: true });
  mkdirSync(path.join(repo, "scripts"), { recursive: true });
  mkdirSync(path.join(repo, "assets"), { recursive: true });
  mkdirSync(path.join(repo, "samples"), { recursive: true });
  mkdirSync(path.join(repo, "dist/ui/assets"), { recursive: true });
  mkdirSync(path.join(repo, "dist/mcp"), { recursive: true });
  mkdirSync(path.join(repo, "packages/monster/contracts"), { recursive: true });
  mkdirSync(path.join(repo, "packages/monster/worker"), { recursive: true });
  mkdirSync(path.join(repo, "packages/monster/notebooks"), { recursive: true });
  mkdirSync(path.join(repo, "packages/monster/evals"), { recursive: true });
  mkdirSync(path.join(repo, "packages/monster/skills/monster-workflow"), {
    recursive: true,
  });

  writeFileSync(
    path.join(repo, "package.json"),
    JSON.stringify({ name: "codex-game-studio", version: "0.1.14" }, null, 2) +
      "\n",
  );
  writeFileSync(
    path.join(repo, "plugin.json"),
    JSON.stringify(
      {
        name: "game-studio",
        version: "0.1.14",
        extensions: {
          "com.openai": {
            onboardingSkill: "./skills/setup/SKILL.md",
            interface: {
              composerIcon: "./assets/icon.svg",
              logo: "./assets/icon.svg",
            },
          },
        },
      },
      null,
      2,
    ) + "\n",
  );
  writeFileSync(
    path.join(repo, "mcp.json"),
    '{"mcpServers":{"game-studio":{}}}\n',
  );
  writeFileSync(path.join(repo, "assets/icon.svg"), "<svg>icon-v1</svg>\n");
  writeFileSync(path.join(repo, "samples/brief.md"), "# Sample Brief v1\n");
  writeFileSync(
    path.join(repo, "src/shared/version.ts"),
    `export const studioVersion = "0.1.14";\nexport const studioBuildTimestamp = "20261231201500";\nexport const studioVersionMarker = "${versionMarker}";\nexport const studioBuiltAt = "2026-12-31T12:15:00.000Z";\n`,
  );
  writeFileSync(
    path.join(repo, "src/shared/build.ts"),
    'export const studioBuild = "codex-deep-links-2026-10-25";\n',
  );
  writeFileSync(
    path.join(repo, "src/server/index.ts"),
    "export const v = 1;\n",
  );
  writeFileSync(path.join(repo, "scripts/noop.mjs"), "export default 1;\n");

  for (const name of EXPECTED_ROOT_SKILLS) {
    const dir = path.join(repo, "skills", name);
    mkdirSync(dir, { recursive: true });
    writeFileSync(path.join(dir, "SKILL.md"), `# ${name}\n`);
  }

  writeFileSync(
    path.join(repo, "packages/monster/package.json"),
    JSON.stringify(
      { name: "@open-game-studio/monster", version: "0.4.0" },
      null,
      2,
    ) + "\n",
  );
  writeFileSync(path.join(repo, "packages/monster/README.md"), "# Monster\n");
  writeFileSync(path.join(repo, "packages/monster/LICENSE"), "AGPL\n");
  writeFileSync(path.join(repo, "packages/monster/LICENSING.md"), "AGPL\n");
  writeFileSync(
    path.join(repo, "packages/monster/THIRD_PARTY.md"),
    "Third party\n",
  );
  writeFileSync(
    path.join(repo, "packages/monster/contracts/protocol.json"),
    JSON.stringify({
      protocol_version: 1,
      orientation_contract: "monster-reviewed-orientation-v1",
      endpoints: {},
    }),
  );
  writeFileSync(
    path.join(repo, "packages/monster/contracts/blender-runtime.json"),
    JSON.stringify({ blender_version: "5.2.3", python_version: "3.13" }),
  );
  writeFileSync(
    path.join(repo, "packages/monster/worker/runtime_metadata.py"),
    "# worker\n",
  );
  writeFileSync(
    path.join(repo, "packages/monster/evals/cli.py"),
    "# eval cli v1\n",
  );
  writeFileSync(
    path.join(repo, "packages/monster/notebooks/colab.ipynb"),
    JSON.stringify({ nbformat: 4, cells: [] }),
  );
  writeFileSync(
    path.join(repo, "packages/monster/skills/monster-workflow/SKILL.md"),
    "# monster-workflow\n",
  );

  exportPackageSkills(repo);

  writeFileSync(
    path.join(repo, "dist/ui/index.html"),
    '<!doctype html><html><head><link rel="stylesheet" href="/assets/index-css1.css"></head><body><div id="root"></div><script type="module" src="/assets/app-new.js"></script></body></html>',
  );
  writeFileSync(
    path.join(repo, "dist/ui/assets/index-css1.css"),
    "body{margin:0}",
  );
  writeFileSync(
    path.join(repo, "dist/ui/assets/app-new.js"),
    `window.__MARKER__ = "${versionMarker}";`,
  );
  writeFileSync(
    path.join(repo, "dist/ui/assets/GLTFLoader-lazy1.js"),
    "export const loader = 1;",
  );
  writeFileSync(
    path.join(repo, "dist/mcp/index.html"),
    `<!doctype html><html><body><div id="root"></div><script>${versionMarker}</script></body></html>`,
  );

  writeReleaseManifest(repo);
  return repo;
}

test("D3: Node computeMonsterIdentity matches Python runtime_metadata() byte-for-byte", () => {
  const repo = process.cwd();
  const nodeIdentity = computeMonsterIdentity(repo);
  assert.ok(nodeIdentity, "Monster identity must be computed");
  assert.match(nodeIdentity.releaseId, /^monster-\d+\.\d+\.\d+-[0-9a-f]{12}$/);

  const pythonBin = process.env.MONSTER_PYTHON || "python3";
  const py = spawnSync(
    pythonBin,
    [
      "-c",
      "import json, sys; sys.path.insert(0, 'packages/monster/worker'); from runtime_metadata import runtime_metadata; print(json.dumps(runtime_metadata()))",
    ],
    { cwd: repo, encoding: "utf8" },
  );
  assert.equal(py.status, 0, py.stderr || "python invocation failed");
  const pyMeta = JSON.parse(py.stdout.trim());

  assert.equal(nodeIdentity.releaseId, pyMeta.release_id);
  assert.equal(nodeIdentity.sourceDigest, pyMeta.source_digest);
  assert.equal(nodeIdentity.protocolDigest, pyMeta.protocol_digest);
  assert.equal(nodeIdentity.notebookDigest, pyMeta.notebook_digest);
  assert.equal(nodeIdentity.packageVersion, pyMeta.package_version);
  assert.equal(nodeIdentity.protocolVersion, pyMeta.protocol_version);
  assert.equal(pyMeta.release_mode, "source-checkout");
  assert.notEqual(pyMeta.release_id, "source-checkout");
});

test("D3 P1#5: modifying assets/icon.svg, mcp.json, samples/brief.md, or packages/monster/evals/cli.py each changes root release identity and is caught by verifyDistribution", () => {
  const tmp = mkdtempSync(path.join(os.tmpdir(), "d3-p1-5-inputs-"));
  try {
    const repo = createDistributionFixture(tmp);
    const baselineRootDigest = computeRootSourceDigest(repo).contentDigest;
    const baselineMonsterId = computeMonsterIdentity(repo)!.releaseId;

    const cases: Array<{
      rel: string;
      modified: string;
      affectsMonsterArchive: boolean;
    }> = [
      {
        rel: "assets/icon.svg",
        modified: "<svg>icon-v2</svg>\n",
        affectsMonsterArchive: false,
      },
      {
        rel: "mcp.json",
        modified: '{"mcpServers":{"game-studio":{"env":{"A":"1"}}}}\n',
        affectsMonsterArchive: false,
      },
      {
        rel: "samples/brief.md",
        modified: "# Sample Brief v2\n",
        affectsMonsterArchive: false,
      },
      {
        rel: "packages/monster/evals/cli.py",
        modified: "# eval cli v2\n",
        affectsMonsterArchive: false,
      },
    ];

    for (const c of cases) {
      const full = path.join(repo, c.rel);
      const orig = readFileSync(full, "utf8");
      writeFileSync(full, c.modified);

      const nextRootDigest = computeRootSourceDigest(repo).contentDigest;
      assert.notEqual(
        nextRootDigest,
        baselineRootDigest,
        `root digest must change for ${c.rel}`,
      );
      assert.throws(
        () => verifyDistribution({ repo }),
        /Source content digest drifted/,
        `verifyDistribution must reject stale manifest after editing ${c.rel}`,
      );
      if (!c.affectsMonsterArchive) {
        assert.equal(
          computeMonsterIdentity(repo)!.releaseId,
          baselineMonsterId,
          `Monster archive releaseId must stay invariant when editing ${c.rel}`,
        );
      }

      // Restore & verify green
      writeFileSync(full, orig);
      assert.equal(verifyDistribution({ repo }).ok, true);
    }
  } finally {
    rmSync(tmp, { recursive: true, force: true });
  }
});

test("D3 P1#6: verifyDistribution rejects deleted CSS, deleted lazy JS chunk, renamed skill, missing package skill source, and mismatched same-version Monster archive", () => {
  const tmp = mkdtempSync(path.join(os.tmpdir(), "d3-p1-6-gates-"));
  try {
    const repo = createDistributionFixture(tmp);
    assert.equal(verifyDistribution({ repo }).ok, true);

    // 1. Delete referenced CSS stylesheet -> REJECTED
    const cssPath = path.join(repo, "dist/ui/assets/index-css1.css");
    const cssOrig = readFileSync(cssPath, "utf8");
    rmSync(cssPath);
    assert.throws(
      () => verifyDistribution({ repo }),
      /stylesheet missing|asset missing/i,
    );
    writeFileSync(cssPath, cssOrig);
    assert.equal(verifyDistribution({ repo }).ok, true);

    // 2. Delete lazy-loaded JS chunk (GLTFLoader) -> REJECTED
    const gltfPath = path.join(repo, "dist/ui/assets/GLTFLoader-lazy1.js");
    const gltfOrig = readFileSync(gltfPath, "utf8");
    rmSync(gltfPath);
    assert.throws(
      () => verifyDistribution({ repo }),
      /GLTFLoader-lazy1\.js|asset missing/i,
    );
    writeFileSync(gltfPath, gltfOrig);
    assert.equal(verifyDistribution({ repo }).ok, true);

    // 3. Rename skills/setup -> skills/replacement and re-export + rewrite manifest -> STILL REJECTED!
    renameSync(
      path.join(repo, "skills/setup"),
      path.join(repo, "skills/replacement"),
    );
    exportPackageSkills(repo);
    writeReleaseManifest(repo);
    assert.throws(
      () => verifyDistribution({ repo }),
      /root skill set differs|onboardingSkill/i,
    );
    renameSync(
      path.join(repo, "skills/replacement"),
      path.join(repo, "skills/setup"),
    );
    exportPackageSkills(repo);
    writeReleaseManifest(repo);
    assert.equal(verifyDistribution({ repo }).ok, true);

    // 4. Remove live package skill source while leaving stale exported skills/monster-workflow -> REJECTED!
    const pkgSkillSrc = path.join(
      repo,
      "packages/monster/skills/monster-workflow",
    );
    const pkgSkillBackup = path.join(tmp, "monster-workflow-src-backup");
    renameSync(pkgSkillSrc, pkgSkillBackup);
    writeReleaseManifest(repo);
    assert.throws(
      () => verifyDistribution({ repo }),
      /Missing package skill source/i,
    );
    renameSync(pkgSkillBackup, pkgSkillSrc);
    exportPackageSkills(repo);
    writeReleaseManifest(repo);
    assert.equal(verifyDistribution({ repo }).ok, true);

    // 5. Real Monster archive verification: drop same-version different-source archive B into tree A -> REJECTED!
    const pythonBin = process.env.MONSTER_PYTHON || "python3";
    const realMonsterRoot = path.join(process.cwd(), "packages/monster");
    const monsterCopyA = path.join(tmp, "monster-a");
    const monsterCopyB = path.join(tmp, "monster-b");
    cpSync(realMonsterRoot, monsterCopyA, {
      recursive: true,
      filter: (s) =>
        !s.includes("__pycache__") &&
        !s.includes(".venv") &&
        !s.includes("/dist"),
    });
    cpSync(monsterCopyA, monsterCopyB, { recursive: true });

    // Modify 1 line in B's worker/pipeline_runner.py under the SAME version 0.4.0
    const runnerB = path.join(monsterCopyB, "worker/pipeline_runner.py");
    writeFileSync(
      runnerB,
      readFileSync(runnerB, "utf8") + "\n# archive B marker\n",
    );

    const buildArchive = (monsterDir: string, outDir: string) => {
      const res = spawnSync(
        pythonBin,
        [
          path.join(monsterDir, "scripts/package-release.py"),
          "--output",
          outDir,
        ],
        { encoding: "utf8" },
      );
      assert.equal(res.status, 0, res.stderr);
      return JSON.parse(res.stdout.trim());
    };

    const distA = path.join(tmp, "dist-a");
    const distB = path.join(tmp, "dist-b");
    const builtA = buildArchive(monsterCopyA, distA);
    const builtB = buildArchive(monsterCopyB, distB);
    assert.notEqual(builtA.release_id, builtB.release_id);

    // Mount monsterCopyA into fixture repo so fixture's live monster identity == A
    rmSync(path.join(repo, "packages/monster"), {
      recursive: true,
      force: true,
    });
    cpSync(monsterCopyA, path.join(repo, "packages/monster"), {
      recursive: true,
    });
    exportPackageSkills(repo);
    writeReleaseManifest(repo);

    // Matching archive A passes verifyMonsterArchive and verifyDistribution
    const verifiedA = verifyMonsterArchive(
      builtA.archive,
      computeMonsterIdentity(repo),
    );
    assert.equal(verifiedA.releaseId, builtA.release_id);
    assert.equal(verifiedA.notebookVerified, true);

    const repoMonsterDist = path.join(repo, "packages/monster/dist");
    mkdirSync(repoMonsterDist, { recursive: true });
    cpSync(
      builtA.archive,
      path.join(repoMonsterDist, path.basename(builtA.archive)),
    );
    cpSync(
      builtA.notebook,
      path.join(repoMonsterDist, path.basename(builtA.notebook)),
    );
    const distOk = verifyDistribution({ repo });
    assert.equal(distOk.verifiedMonsterArchives.length, 1);
    assert.equal(
      distOk.verifiedMonsterArchives[0].releaseId,
      builtA.release_id,
    );

    // Replace with mismatched same-version archive B in packages/monster/dist -> REJECTED!
    rmSync(repoMonsterDist, { recursive: true, force: true });
    mkdirSync(repoMonsterDist, { recursive: true });
    cpSync(
      builtB.archive,
      path.join(repoMonsterDist, path.basename(builtB.archive)),
    );
    cpSync(
      builtB.notebook,
      path.join(repoMonsterDist, path.basename(builtB.notebook)),
    );
    assert.throws(
      () => verifyDistribution({ repo }),
      /Monster archive release_id mismatch/,
    );
  } finally {
    rmSync(tmp, { recursive: true, force: true });
  }
});

test("D3: verifyDistribution rejects mismatched bundles, tampered MCP HTML, and tampered release-manifest self-digest", () => {
  const tmp = mkdtempSync(path.join(os.tmpdir(), "d3-dist-gate-"));
  try {
    const repo = createDistributionFixture(tmp);

    // 1. HTTP index.html references an old bundle lacking version marker
    writeFileSync(
      path.join(repo, "dist/ui/assets/app-old.js"),
      'window.__MARKER__ = "v0.1.14-20260101000000";',
    );
    writeFileSync(
      path.join(repo, "dist/ui/index.html"),
      '<!doctype html><html><head><link rel="stylesheet" href="/assets/index-css1.css"></head><body><div id="root"></div><script type="module" src="/assets/app-old.js"></script></body></html>',
    );
    writeReleaseManifest(repo);
    assert.throws(
      () => verifyDistribution({ repo }),
      /no script referenced by dist\/ui\/index\.html contains studioVersionMarker/,
    );

    // Restore valid HTTP HTML & manifest
    writeFileSync(
      path.join(repo, "dist/ui/index.html"),
      '<!doctype html><html><head><link rel="stylesheet" href="/assets/index-css1.css"></head><body><div id="root"></div><script type="module" src="/assets/app-new.js"></script></body></html>',
    );
    rmSync(path.join(repo, "dist/ui/assets/app-old.js"));
    writeReleaseManifest(repo);
    assert.equal(verifyDistribution({ repo }).ok, true);

    // 2. Tampered MCP bundle
    const mcpPath = path.join(repo, "dist/mcp/index.html");
    const origMcp = readFileSync(mcpPath, "utf8");
    writeFileSync(mcpPath, origMcp + "\n<!-- tampered -->");
    assert.throws(
      () => verifyDistribution({ repo }),
      /MCP dist\/mcp\/index\.html SHA-256 differs/,
    );
    writeFileSync(mcpPath, origMcp);

    // 3. Tampered release-manifest.json self-digest
    const manifestPath = path.join(repo, RELEASE_MANIFEST_RELATIVE_PATH);
    const tampered = JSON.parse(readFileSync(manifestPath, "utf8"));
    tampered.packageVersion = "9.9.9";
    writeFileSync(manifestPath, JSON.stringify(tampered, null, 2));
    assert.throws(() => verifyDistribution({ repo }), /self-digest mismatch/);
  } finally {
    rmSync(tmp, { recursive: true, force: true });
  }
});

test("D3: verifyReleaseSurfaces rejects refreshing only a new verification page while active main window is stale or unverified", () => {
  const tmp = mkdtempSync(path.join(os.tmpdir(), "d3-surfaces-"));
  try {
    const marker = "v0.1.14-20261231201500";
    const repo = createDistributionFixture(tmp, marker);
    const manifest = buildReleaseManifest(repo);

    const httpIndexSha = sha256Bytes(
      readFileSync(path.join(repo, "dist/ui/index.html")),
    );
    const httpScriptSha = sha256Bytes(
      readFileSync(path.join(repo, "dist/ui/assets/app-new.js")),
    );
    const httpStyleSha = sha256Bytes(
      readFileSync(path.join(repo, "dist/ui/assets/index-css1.css")),
    );
    const mcpSha = sha256Bytes(
      readFileSync(path.join(repo, "dist/mcp/index.html")),
    );

    const baseHttpMcp = {
      http: {
        indexHtmlSha256: httpIndexSha,
        scripts: [
          {
            src: "/assets/app-new.js",
            sha256: httpScriptSha,
            containsVersionMarker: true,
          },
        ],
        styles: [
          {
            href: "/assets/index-css1.css",
            sha256: httpStyleSha,
          },
        ],
      },
      mcp: {
        sha256: mcpSha,
        versionMarker: marker,
        containsVersionMarker: true,
      },
    };

    const onlyNewPage = verifyReleaseSurfaces(
      manifest,
      {
        ...baseHttpMcp,
        verificationPage: { versionMarker: marker },
        chatSidebar: { versionMarker: marker },
      },
      { requireMainWindow: true },
    );
    assert.equal(onlyNewPage.ok, false);
    assert.ok(
      onlyNewPage.errors.some((e) => /Main window is not verified/.test(e)),
    );

    const staleMainWindow = verifyReleaseSurfaces(
      manifest,
      {
        ...baseHttpMcp,
        verificationPage: { versionMarker: marker },
        mainWindow: { verified: true, versionMarker: "v0.1.14-20261226213416" },
      },
      { requireMainWindow: true },
    );
    assert.equal(staleMainWindow.ok, false);
    assert.ok(
      staleMainWindow.errors.some((e) =>
        /Main window still displays stale build/.test(e),
      ),
    );

    const allGood = verifyReleaseSurfaces(
      manifest,
      {
        ...baseHttpMcp,
        mainWindow: { verified: true, versionMarker: marker },
        verificationPage: { versionMarker: marker },
        chatSidebar: { versionMarker: marker },
      },
      { requireMainWindow: true },
    );
    assert.equal(allGood.ok, true, allGood.errors.join("; "));
  } finally {
    rmSync(tmp, { recursive: true, force: true });
  }
});

test("D3 Round 2 P1#2: protected directories with valid extensions inside packages/monster are excluded from root digest, Monster release_id, tar.gz archive, and synced runtime matches runtime_metadata()", () => {
  const tmp = mkdtempSync(path.join(os.tmpdir(), "d3-r2-p1-2-"));
  try {
    const repo = createDistributionFixture(tmp);
    const pythonBin = process.env.MONSTER_PYTHON || "python3";

    // Mount a real copy of packages/monster into fixture repo
    const realMonsterRoot = path.join(process.cwd(), "packages/monster");
    const repoMonster = path.join(repo, "packages/monster");
    rmSync(repoMonster, { recursive: true, force: true });
    cpSync(realMonsterRoot, repoMonster, {
      recursive: true,
      filter: (s) =>
        !s.includes("__pycache__") &&
        !s.includes(".venv") &&
        !s.includes("/dist"),
    });
    exportPackageSkills(repo);
    writeReleaseManifest(repo);

    const baselineRootDigest = computeRootSourceDigest(repo).contentDigest;
    const baselineMonster = computeMonsterIdentity(repo)!;

    // Plant 4 protected-dir files with ALLOWED extensions inside packages/monster/skills/monster-workflow/
    const skillRoot = path.join(repoMonster, "skills/monster-workflow");
    const planted = [
      "scratch/notes.md",
      ".game-studio/brief.md",
      ".venv/lib/sample.py",
      "var/user.txt",
    ];
    for (const rel of planted) {
      const full = path.join(skillRoot, rel);
      mkdirSync(path.dirname(full), { recursive: true });
      writeFileSync(full, `protected fixture ${rel}\n`);
    }

    // 1. Neither root contentDigest nor Monster release_id drifts!
    assert.equal(
      computeRootSourceDigest(repo).contentDigest,
      baselineRootDigest,
    );
    assert.equal(
      computeMonsterIdentity(repo)!.releaseId,
      baselineMonster.releaseId,
    );
    assert.equal(
      computeMonsterIdentity(repo)!.sourceDigest,
      baselineMonster.sourceDigest,
    );

    // 2. Python package-release.py includes 0/4 of the planted protected files in tar.gz!
    const distDir = path.join(repoMonster, "dist");
    const pkgRes = spawnSync(
      pythonBin,
      [
        path.join(repoMonster, "scripts/package-release.py"),
        "--output",
        distDir,
      ],
      { encoding: "utf8" },
    );
    assert.equal(pkgRes.status, 0, pkgRes.stderr);
    const builtArchive = JSON.parse(pkgRes.stdout.trim());
    assert.equal(builtArchive.release_id, baselineMonster.releaseId);
    const tarEntries = Object.keys(readTarGzEntries(builtArchive.archive));
    for (const rel of planted) {
      assert.equal(
        tarEntries.some((name) => name.includes(rel)),
        false,
        `tar.gz must exclude ${rel}`,
      );
    }

    // Verify distribution passes with the freshly packaged archive present
    exportPackageSkills(repo);
    writeReleaseManifest(repo);
    assert.equal(verifyDistribution({ repo }).ok, true);

    // 3. Hot-sync into isolated runtime -> runtime/dist/release-manifest.json Monster release_id MUST match runtime's Python runtime_metadata()!
    const base = path.join(tmp, "game-studio-local");
    const runtime = path.join(base, "runtime");
    const primaryPlugin = path.join(base, "plugins/game-studio");
    mkdirSync(path.join(runtime, "node_modules"), { recursive: true });
    mkdirSync(path.join(primaryPlugin, "skills"), { recursive: true });
    writeFileSync(
      path.join(primaryPlugin, ".mcp.json"),
      JSON.stringify({
        mcpServers: {
          "game-studio": {
            command: process.execPath,
            args: [
              path.join(runtime, "node_modules/tsx/dist/cli.mjs"),
              path.join(runtime, "src/server/mcp.ts"),
            ],
            cwd: runtime,
          },
        },
      }),
    );

    syncRuntime({
      repo,
      base,
      runtime,
      primaryPlugin,
      pluginDirs: [primaryPlugin],
      globalAgentSkills: null,
      skipDependencySync: true,
      quiet: true,
    });

    const syncedManifest = JSON.parse(
      readFileSync(path.join(runtime, RELEASE_MANIFEST_RELATIVE_PATH), "utf8"),
    );
    const runtimePy = spawnSync(
      pythonBin,
      [
        "-c",
        `import json, sys; sys.path.insert(0, ${JSON.stringify(path.join(runtime, "packages/monster/worker"))}); from runtime_metadata import runtime_metadata; print(json.dumps(runtime_metadata()))`,
      ],
      { encoding: "utf8" },
    );
    assert.equal(runtimePy.status, 0, runtimePy.stderr);
    const runtimeMeta = JSON.parse(runtimePy.stdout.trim());

    assert.equal(syncedManifest.monster.releaseId, baselineMonster.releaseId);
    assert.equal(runtimeMeta.release_id, syncedManifest.monster.releaseId);
    assert.equal(
      runtimeMeta.source_digest,
      syncedManifest.monster.sourceDigest,
    );
  } finally {
    rmSync(tmp, { recursive: true, force: true });
  }
});
