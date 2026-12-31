import { test } from "node:test";
import assert from "node:assert/strict";
import { spawnSync } from "node:child_process";
import {
  mkdirSync,
  mkdtempSync,
  readFileSync,
  rmSync,
  writeFileSync,
} from "node:fs";
import os from "node:os";
import path from "node:path";
import { exportPackageSkills } from "../scripts/export-package-skills.mjs";
import {
  RELEASE_MANIFEST_RELATIVE_PATH,
  buildReleaseManifest,
  computeMonsterIdentity,
  computeRootSourceDigest,
  sha256Bytes,
  verifyReleaseSurfaces,
  writeReleaseManifest,
} from "../scripts/release-manifest.mjs";
import { verifyDistribution } from "../scripts/check-distribution.mjs";

const ROOT_12_SKILLS = [
  "asset-curation",
  "canvas-authoring",
  "character-reference",
  "character-refinement",
  "character-workflow",
  "frame-overlay-review",
  "game-asset-delivery",
  "game-studio",
  "glb-compress",
  "resource-creation",
  "setup",
  "studio-project",
];

function createDistributionFixture(tmpRoot: string, versionMarker = "v0.1.14-20261231201500") {
  const repo = path.join(tmpRoot, "repo");
  mkdirSync(path.join(repo, "src/shared"), { recursive: true });
  mkdirSync(path.join(repo, "src/server"), { recursive: true });
  mkdirSync(path.join(repo, "scripts"), { recursive: true });
  mkdirSync(path.join(repo, "dist/ui/assets"), { recursive: true });
  mkdirSync(path.join(repo, "dist/mcp"), { recursive: true });
  mkdirSync(path.join(repo, "packages/monster/contracts"), { recursive: true });
  mkdirSync(path.join(repo, "packages/monster/worker"), { recursive: true });
  mkdirSync(path.join(repo, "packages/monster/notebooks"), { recursive: true });
  mkdirSync(path.join(repo, "packages/monster/skills/monster-workflow"), {
    recursive: true,
  });

  writeFileSync(
    path.join(repo, "package.json"),
    JSON.stringify({ name: "codex-game-studio", version: "0.1.14" }, null, 2) + "\n",
  );
  writeFileSync(
    path.join(repo, "src/shared/version.ts"),
    `export const studioVersion = "0.1.14";\nexport const studioBuildTimestamp = "20261231201500";\nexport const studioVersionMarker = "${versionMarker}";\nexport const studioBuiltAt = "2026-12-31T12:15:00.000Z";\n`,
  );
  writeFileSync(
    path.join(repo, "src/shared/build.ts"),
    'export const studioBuild = "codex-deep-links-2026-10-25";\n',
  );
  writeFileSync(path.join(repo, "src/server/index.ts"), "export const v = 1;\n");
  writeFileSync(path.join(repo, "scripts/noop.mjs"), "export default 1;\n");

  for (const name of ROOT_12_SKILLS) {
    const dir = path.join(repo, "skills", name);
    mkdirSync(dir, { recursive: true });
    writeFileSync(path.join(dir, "SKILL.md"), `# ${name}\n`);
  }

  writeFileSync(
    path.join(repo, "packages/monster/package.json"),
    JSON.stringify({ name: "@open-game-studio/monster", version: "0.4.0" }, null, 2) + "\n",
  );
  writeFileSync(path.join(repo, "packages/monster/README.md"), "# Monster\n");
  writeFileSync(path.join(repo, "packages/monster/LICENSE"), "AGPL\n");
  writeFileSync(path.join(repo, "packages/monster/LICENSING.md"), "AGPL\n");
  writeFileSync(path.join(repo, "packages/monster/THIRD_PARTY.md"), "Third party\n");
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
    '<!doctype html><html><body><div id="root"></div><script type="module" src="/assets/app-new.js"></script></body></html>',
  );
  writeFileSync(
    path.join(repo, "dist/ui/assets/app-new.js"),
    `window.__MARKER__ = "${versionMarker}";`,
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

test("D3: verifyDistribution passes for valid build and rejects mismatched bundles, missing skills, and same-version different-source drift", () => {
  const tmp = mkdtempSync(path.join(os.tmpdir(), "d3-dist-gate-"));
  try {
    const repo = createDistributionFixture(tmp);

    // 0. Valid fixture passes
    const ok = verifyDistribution({ repo });
    assert.equal(ok.ok, true);
    assert.equal(ok.skillCount, 13);
    assert.match(ok.releaseIdentity, /^v0\.1\.14\+[0-9a-f]{12}$/);
    assert.equal(ok.manifest.studioBuild, "codex-deep-links-2026-10-25");

    // 1. Negative: same version, 1-byte source change -> distinct contentDigest & verifyDistribution rejects stale manifest!
    const digestBefore = computeRootSourceDigest(repo).contentDigest;
    writeFileSync(path.join(repo, "src/server/index.ts"), "export const v = 2;\n");
    const digestAfter = computeRootSourceDigest(repo).contentDigest;
    assert.notEqual(digestAfter, digestBefore);
    assert.throws(
      () => verifyDistribution({ repo }),
      /Source content digest drifted/,
    );
    // Restore source and confirm green again
    writeFileSync(path.join(repo, "src/server/index.ts"), "export const v = 1;\n");
    assert.equal(verifyDistribution({ repo }).ok, true);

    // 2. Negative: HTTP index.html references an old bundle lacking version marker (even if stray new .js exists!)
    writeFileSync(
      path.join(repo, "dist/ui/assets/app-old.js"),
      'window.__MARKER__ = "v0.1.14-20260101000000";',
    );
    writeFileSync(
      path.join(repo, "dist/ui/index.html"),
      '<!doctype html><html><body><div id="root"></div><script type="module" src="/assets/app-old.js"></script></body></html>',
    );
    assert.throws(
      () => verifyDistribution({ repo }),
      /index\.html|version differs|SHA-256/,
    );
    // Even if manifest is regenerated against that broken HTML, verifyDistribution still rejects missing marker in referenced script!
    writeReleaseManifest(repo);
    assert.throws(
      () => verifyDistribution({ repo }),
      /no script referenced by dist\/ui\/index\.html contains studioVersionMarker/,
    );

    // Restore valid HTTP HTML & manifest
    writeFileSync(
      path.join(repo, "dist/ui/index.html"),
      '<!doctype html><html><body><div id="root"></div><script type="module" src="/assets/app-new.js"></script></body></html>',
    );
    rmSync(path.join(repo, "dist/ui/assets/app-old.js"));
    writeReleaseManifest(repo);
    assert.equal(verifyDistribution({ repo }).ok, true);

    // 3. Negative: tampered MCP bundle (hash mismatch against release manifest)
    const mcpPath = path.join(repo, "dist/mcp/index.html");
    const origMcp = readFileSync(mcpPath, "utf8");
    writeFileSync(mcpPath, origMcp + "\n<!-- tampered -->");
    assert.throws(
      () => verifyDistribution({ repo }),
      /MCP dist\/mcp\/index\.html SHA-256 differs/,
    );
    writeFileSync(mcpPath, origMcp);
    assert.equal(verifyDistribution({ repo }).ok, true);

    // 4. Negative: missing one controlled skill (12 instead of 13)
    rmSync(path.join(repo, "skills/setup"), { recursive: true, force: true });
    assert.throws(
      () => verifyDistribution({ repo }),
      /Source content digest drifted|skills digest|Expected 13 controlled skills/,
    );
    // Even if manifests are rebuilt with 12 skills, distribution gate still rejects missing skill!
    exportPackageSkills(repo);
    writeReleaseManifest(repo);
    assert.throws(
      () => verifyDistribution({ repo }),
      /Expected 13 controlled skills, found 12/,
    );

    // 5. Negative: tampered release-manifest.json self-digest
    mkdirSync(path.join(repo, "skills/setup"), { recursive: true });
    writeFileSync(path.join(repo, "skills/setup/SKILL.md"), "# setup\n");
    exportPackageSkills(repo);
    writeReleaseManifest(repo);
    const manifestPath = path.join(repo, RELEASE_MANIFEST_RELATIVE_PATH);
    const tampered = JSON.parse(readFileSync(manifestPath, "utf8"));
    tampered.packageVersion = "9.9.9";
    writeFileSync(manifestPath, JSON.stringify(tampered, null, 2));
    assert.throws(
      () => verifyDistribution({ repo }),
      /self-digest mismatch/,
    );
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

    const httpIndexSha = sha256Bytes(readFileSync(path.join(repo, "dist/ui/index.html")));
    const httpScriptSha = sha256Bytes(
      readFileSync(path.join(repo, "dist/ui/assets/app-new.js")),
    );
    const mcpSha = sha256Bytes(readFileSync(path.join(repo, "dist/mcp/index.html")));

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
      },
      mcp: {
        sha256: mcpSha,
        versionMarker: marker,
        containsVersionMarker: true,
      },
    };

    // Negative A: new verificationPage shows new marker, but mainWindow is unverified -> REJECTED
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

    // Negative B: verificationPage shows new marker, mainWindow still shows old marker -> REJECTED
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
      staleMainWindow.errors.some((e) => /Main window still displays stale build/.test(e)),
    );

    // Negative C: HTTP script hash drifted -> REJECTED
    const driftedHttp = verifyReleaseSurfaces(
      manifest,
      {
        http: {
          indexHtmlSha256: httpIndexSha,
          scripts: [
            {
              src: "/assets/app-new.js",
              sha256: "0".repeat(64),
              containsVersionMarker: true,
            },
          ],
        },
        mcp: baseHttpMcp.mcp,
        mainWindow: { verified: true, versionMarker: marker },
      },
      { requireMainWindow: true },
    );
    assert.equal(driftedHttp.ok, false);
    assert.ok(driftedHttp.errors.some((e) => /SHA-256 mismatch/.test(e)));

    // Positive: HTTP + MCP + real mainWindow all match -> ACCEPTED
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
