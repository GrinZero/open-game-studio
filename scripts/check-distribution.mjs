import assert from "node:assert/strict";
import { existsSync, readFileSync } from "node:fs";
import path from "node:path";
import { pathToFileURL } from "node:url";
import {
  SKILLS_MANIFEST_RELATIVE_PATH,
  buildControlledSkillsManifest,
} from "./export-package-skills.mjs";
import {
  RELEASE_MANIFEST_RELATIVE_PATH,
  computeManifestSelfDigest,
  computeMonsterIdentity,
  computeRootSourceDigest,
  extractHtmlScriptSrcs,
  parseStudioBuild,
  parseVersionTs,
  sha256Bytes,
  sha256File,
} from "./release-manifest.mjs";

export function verifyDistribution(options = {}) {
  const repo = path.resolve(options.repo || process.cwd());
  const expectedSkillCount = options.expectedSkillCount ?? 13;
  const expectedRootSkillCount = options.expectedRootSkillCount ?? 12;
  const expectedPackageSkillCount = options.expectedPackageSkillCount ?? 1;

  const pkg = JSON.parse(readFileSync(path.join(repo, "package.json"), "utf8"));
  const versionInfo = parseVersionTs(repo);
  const marker = versionInfo.studioVersionMarker;
  assert.match(
    marker,
    new RegExp(`^v${pkg.version.replaceAll(".", "\\.")}-\\d{14}$`),
    `Invalid studioVersionMarker format: ${marker}`,
  );

  // 1. Validate release manifest presence and tamper-proof self-digest
  const releaseManifestPath = path.join(repo, RELEASE_MANIFEST_RELATIVE_PATH);
  assert.ok(
    existsSync(releaseManifestPath),
    `Missing ${RELEASE_MANIFEST_RELATIVE_PATH}; run npm run build`,
  );
  const manifest = JSON.parse(readFileSync(releaseManifestPath, "utf8"));
  assert.equal(manifest.schemaVersion, 1, "Unsupported release manifest schemaVersion");
  assert.equal(
    manifest.manifestDigest,
    computeManifestSelfDigest(manifest),
    "Release manifest self-digest mismatch (file modified or truncated)",
  );
  assert.equal(
    manifest.packageVersion,
    pkg.version,
    "Release manifest packageVersion differs from package.json",
  );
  assert.equal(
    manifest.studioVersionMarker,
    marker,
    "Release manifest studioVersionMarker differs from src/shared/version.ts",
  );
  const currentStudioBuild = parseStudioBuild(repo);
  assert.equal(
    manifest.studioBuild,
    currentStudioBuild,
    "Release manifest studioBuild differs from src/shared/build.ts",
  );

  // 2. Verify live source content digest matches built manifest (rejects same-version different-source drift!)
  const liveMonster = computeMonsterIdentity(repo);
  const liveSource = computeRootSourceDigest(repo, liveMonster);
  assert.equal(
    liveSource.contentDigest,
    manifest.source?.contentDigest,
    `Source content digest drifted from ${RELEASE_MANIFEST_RELATIVE_PATH} (same version with modified source requires rebuild)`,
  );
  assert.equal(
    manifest.source?.releaseIdentity,
    `v${pkg.version}+${liveSource.shortDigest}`,
    "Release manifest releaseIdentity does not match package version + source digest",
  );

  // 3. Verify HTTP index.html AND its actually referenced JS bundles match marker & SHA-256
  const httpIndexPath = path.join(repo, "dist/ui/index.html");
  assert.ok(existsSync(httpIndexPath), "Missing dist/ui/index.html");
  const httpIndexBytes = readFileSync(httpIndexPath);
  const httpIndexText = httpIndexBytes.toString("utf8");
  assert.equal(
    sha256Bytes(httpIndexBytes),
    manifest.artifacts?.http?.indexHtml?.sha256,
    "HTTP dist/ui/index.html SHA-256 differs from release manifest",
  );
  const actualScriptSrcs = extractHtmlScriptSrcs(httpIndexText);
  assert.ok(
    actualScriptSrcs.length > 0,
    "HTTP dist/ui/index.html references no script bundles",
  );
  const expectedScripts = manifest.artifacts?.http?.referencedScripts || [];
  assert.deepEqual(
    actualScriptSrcs,
    expectedScripts.map((s) => s.src),
    "HTTP index.html referenced scripts differ from release manifest",
  );
  let httpMarkerInReferencedScript = false;
  for (const expectedScript of expectedScripts) {
    const absScript = path.join(repo, expectedScript.path);
    assert.ok(
      existsSync(absScript),
      `HTTP referenced script missing on disk: ${expectedScript.path}`,
    );
    const scriptBytes = readFileSync(absScript);
    assert.equal(
      sha256Bytes(scriptBytes),
      expectedScript.sha256,
      `HTTP referenced script SHA-256 mismatch: ${expectedScript.path}`,
    );
    if (scriptBytes.toString("utf8").includes(marker)) {
      httpMarkerInReferencedScript = true;
    }
  }
  assert.ok(
    httpMarkerInReferencedScript,
    "HTTP workbench version differs (no script referenced by dist/ui/index.html contains studioVersionMarker)",
  );

  // 4. Verify MCP single-file workbench matches marker & SHA-256
  const mcpPath = path.join(repo, "dist/mcp/index.html");
  assert.ok(existsSync(mcpPath), "Missing dist/mcp/index.html");
  const mcpBytes = readFileSync(mcpPath);
  const mcpText = mcpBytes.toString("utf8");
  assert.ok(mcpText.includes(marker), "MCP workbench version differs");
  assert.equal(
    sha256Bytes(mcpBytes),
    manifest.artifacts?.mcp?.indexHtml?.sha256,
    "MCP dist/mcp/index.html SHA-256 differs from release manifest",
  );

  // 5. Verify controlled skills manifest (12 root + 1 package = 13 skills, no missing or drifted skills)
  const skillsManifestPath = path.join(repo, SKILLS_MANIFEST_RELATIVE_PATH);
  assert.ok(
    existsSync(skillsManifestPath),
    `Missing ${SKILLS_MANIFEST_RELATIVE_PATH}; run export-package-skills`,
  );
  assert.equal(
    sha256File(skillsManifestPath),
    manifest.skills?.manifestSha256,
    "Skills manifest SHA-256 differs from release manifest",
  );
  const liveSkillsManifest = buildControlledSkillsManifest(repo);
  assert.equal(
    liveSkillsManifest.digest,
    manifest.skills?.digest,
    "Live skills directory drifted from release manifest skills digest",
  );
  if (expectedSkillCount !== null) {
    assert.equal(
      liveSkillsManifest.skillCount,
      expectedSkillCount,
      `Expected ${expectedSkillCount} controlled skills, found ${liveSkillsManifest.skillCount}`,
    );
  }
  if (expectedRootSkillCount !== null) {
    assert.equal(
      liveSkillsManifest.rootSkillCount,
      expectedRootSkillCount,
      `Expected ${expectedRootSkillCount} root skills, found ${liveSkillsManifest.rootSkillCount}`,
    );
  }
  if (expectedPackageSkillCount !== null) {
    assert.equal(
      liveSkillsManifest.packageSkillCount,
      expectedPackageSkillCount,
      `Expected ${expectedPackageSkillCount} package skills, found ${liveSkillsManifest.packageSkillCount}`,
    );
  }

  // 6. Verify Monster contract, notebook & release_id binding when packages/monster is present
  if (liveMonster || manifest.monster) {
    assert.ok(liveMonster && manifest.monster, "Monster identity missing");
    assert.equal(
      liveMonster.releaseId,
      manifest.monster.releaseId,
      "Monster releaseId drifted from release manifest",
    );
    assert.equal(
      liveMonster.sourceDigest,
      manifest.monster.sourceDigest,
      "Monster sourceDigest drifted from release manifest",
    );
    assert.equal(
      liveMonster.protocolDigest,
      manifest.monster.protocolDigest,
      "Monster protocolDigest drifted from release manifest",
    );
    assert.equal(
      liveMonster.notebookDigest,
      manifest.monster.notebookDigest,
      "Monster notebookDigest drifted from release manifest",
    );
  }

  return {
    ok: true,
    marker,
    releaseIdentity: manifest.source.releaseIdentity,
    skillCount: liveSkillsManifest.skillCount,
    monsterReleaseId: liveMonster?.releaseId || null,
    manifest,
  };
}

if (
  process.argv[1] &&
  import.meta.url === pathToFileURL(path.resolve(process.argv[1])).href
) {
  const result = verifyDistribution();
  console.log(
    `HTTP and MCP workbenches match ${result.marker} (${result.releaseIdentity}, skills=${result.skillCount}, monster=${result.monsterReleaseId || "none"})`,
  );
}
