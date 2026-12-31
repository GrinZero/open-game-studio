import { createHash } from "node:crypto";
import { spawnSync } from "node:child_process";
import {
  existsSync,
  lstatSync,
  mkdirSync,
  readFileSync,
  readdirSync,
  writeFileSync,
} from "node:fs";
import path from "node:path";
import {
  SKILLS_MANIFEST_RELATIVE_PATH,
  buildControlledSkillsManifest,
} from "./export-package-skills.mjs";
import { runtimeCopyFilter } from "./runtime-copy.mjs";

export const RELEASE_MANIFEST_RELATIVE_PATH = "dist/release-manifest.json";

const MONSTER_ROOT_FILES = [
  "package.json",
  "README.md",
  "LICENSE",
  "LICENSING.md",
  "THIRD_PARTY.md",
];

const MONSTER_SOURCE_DIRS = {
  worker: new Set([".py", ".txt"]),
  integration: new Set([".py", ".txt"]),
  contracts: new Set([".json"]),
  scripts: new Set([".py", ".sh", ".mjs"]),
  notebooks: new Set([".ipynb"]),
  skills: new Set([".md", ".yaml", ".txt", ".py", ".html"]),
  licenses: new Set([".txt"]),
};

function codepointSort(a, b) {
  return a < b ? -1 : a > b ? 1 : 0;
}

export function sha256Bytes(buf) {
  return createHash("sha256").update(buf).digest("hex");
}

export function sha256File(filePath) {
  return sha256Bytes(readFileSync(filePath));
}

function hashMapCanonical(fileHashes) {
  const hash = createHash("sha256");
  for (const rel of Object.keys(fileHashes).sort(codepointSort)) {
    hash.update(`${rel}\0${fileHashes[rel]}\n`);
  }
  return hash.digest("hex");
}

function walkTreeFiles(rootDir, baseDir, out, options = {}) {
  if (!existsSync(rootDir)) return;
  const entries = readdirSync(rootDir, { withFileTypes: true }).sort((a, b) =>
    codepointSort(a.name, b.name),
  );
  for (const entry of entries) {
    const full = path.join(rootDir, entry.name);
    const st = lstatSync(full);
    if (st.isSymbolicLink()) continue;
    const rel = path.relative(baseDir, full).split(path.sep).join("/");
    if (options.filter && !options.filter(rel, full, entry, st)) continue;
    if (st.isDirectory()) {
      walkTreeFiles(full, baseDir, out, options);
    } else if (st.isFile()) {
      out[rel] = sha256File(full);
    }
  }
}

/**
 * Compute Monster package canonical source digest and unified release_id.
 * Algorithm matches `packages/monster/worker/runtime_metadata.py` and
 * `packages/monster/scripts/package-release.py` byte-for-byte.
 */
export function computeMonsterIdentity(repo = process.cwd()) {
  const monsterRoot = path.join(repo, "packages/monster");
  if (!existsSync(path.join(monsterRoot, "package.json"))) {
    return null;
  }
  const pkg = JSON.parse(
    readFileSync(path.join(monsterRoot, "package.json"), "utf8"),
  );
  const protocolPath = path.join(monsterRoot, "contracts/protocol.json");
  const blenderPath = path.join(monsterRoot, "contracts/blender-runtime.json");
  const notebookPath = path.join(monsterRoot, "notebooks/colab.ipynb");

  const protocol = JSON.parse(readFileSync(protocolPath, "utf8"));
  const files = {};

  for (const name of MONSTER_ROOT_FILES) {
    const full = path.join(monsterRoot, name);
    if (!existsSync(full)) {
      throw new Error(`Missing required Monster release source file: ${full}`);
    }
    const st = lstatSync(full);
    if (st.isSymbolicLink() || !st.isFile()) {
      throw new Error(`Monster release source must be a regular file: ${full}`);
    }
    files[name] = sha256File(full);
  }

  for (const [dirName, suffixes] of Object.entries(MONSTER_SOURCE_DIRS)) {
    const dirRoot = path.join(monsterRoot, dirName);
    if (!existsSync(dirRoot)) continue;
    walkTreeFiles(dirRoot, monsterRoot, files, {
      filter: (rel, _full, entry, st) => {
        if (entry.name === "__pycache__" || rel.split("/").includes("__pycache__")) {
          return false;
        }
        if (st.isDirectory()) return true;
        return suffixes.has(path.extname(entry.name));
      },
    });
  }

  const sourceDigest = hashMapCanonical(files);
  const sourceShortHash = sourceDigest.slice(0, 12);
  const releaseId = `monster-${pkg.version}-${sourceShortHash}`;
  const protocolDigest = sha256File(protocolPath);
  const blenderRuntimeDigest = existsSync(blenderPath)
    ? sha256File(blenderPath)
    : null;
  const notebookDigest = sha256File(notebookPath);

  return {
    packageVersion: pkg.version,
    protocolVersion: protocol.protocol_version,
    orientationContract: protocol.orientation_contract,
    protocolDigest,
    blenderRuntimeDigest,
    notebookPath: "packages/monster/notebooks/colab.ipynb",
    notebookDigest,
    sourceDigest,
    sourceShortHash,
    releaseId,
    fileCount: Object.keys(files).length,
    archiveBinding: {
      expectedArchiveName: `${releaseId}.tar.gz`,
      expectedNotebookName: `${releaseId}.ipynb`,
    },
  };
}

/**
 * Compute deterministic content digest across canonical root source inputs.
 * Excludes generated `src/shared/version.ts` timestamp file so identical source yields
 * identical `contentDigest` while any real source change is 100% distinguishable.
 */
export function computeRootSourceDigest(repo = process.cwd(), monsterIdentity = null) {
  const srcFiles = {};
  walkTreeFiles(path.join(repo, "src"), repo, srcFiles, {
    filter: (rel, full) => {
      if (rel === "src/shared/version.ts") return false;
      return runtimeCopyFilter("src", full, repo);
    },
  });

  const scriptsFiles = {};
  walkTreeFiles(path.join(repo, "scripts"), repo, scriptsFiles, {
    filter: (_rel, full) => runtimeCopyFilter("scripts", full, repo),
  });

  const skillsManifest = buildControlledSkillsManifest(repo);
  const skillsFiles = {};
  for (const [name, entry] of Object.entries(skillsManifest.skills)) {
    for (const [rel, digest] of Object.entries(entry.files)) {
      skillsFiles[`skills/${name}/${rel}`] = digest;
    }
  }

  const configFiles = {};
  for (const name of [
    "package.json",
    "package-lock.json",
    "plugin.json",
    "vite.config.ts",
    "tsconfig.json",
    "index.html",
  ]) {
    const full = path.join(repo, name);
    if (existsSync(full) && lstatSync(full).isFile()) {
      configFiles[name] = sha256File(full);
    }
  }

  const monster = monsterIdentity || computeMonsterIdentity(repo);
  const combined = {
    ...srcFiles,
    ...scriptsFiles,
    ...skillsFiles,
    ...configFiles,
  };
  if (monster) {
    combined["packages/monster::__canonical_source_digest__"] =
      monster.sourceDigest;
  }

  const contentDigest = hashMapCanonical(combined);
  const shortDigest = contentDigest.slice(0, 12);

  return {
    contentDigest,
    shortDigest,
    fileCount: Object.keys(combined).length,
    inputs: {
      srcDigest: hashMapCanonical(srcFiles),
      scriptsDigest: hashMapCanonical(scriptsFiles),
      skillsDigest: skillsManifest.digest,
      configDigest: hashMapCanonical(configFiles),
      monsterDigest: monster?.sourceDigest || null,
    },
  };
}

function readGitIdentity(repo) {
  const rev = spawnSync("git", ["rev-parse", "HEAD"], {
    cwd: repo,
    encoding: "utf8",
  });
  if (rev.status !== 0 || !rev.stdout.trim()) {
    return { commit: null, shortCommit: null, dirty: null };
  }
  const commit = rev.stdout.trim();
  const status = spawnSync("git", ["status", "--porcelain"], {
    cwd: repo,
    encoding: "utf8",
  });
  const dirty = status.status === 0 ? status.stdout.trim().length > 0 : null;
  return {
    commit,
    shortCommit: commit.slice(0, 12),
    dirty,
  };
}

export function parseVersionTs(repo = process.cwd()) {
  const versionPath = path.join(repo, "src/shared/version.ts");
  const raw = readFileSync(versionPath, "utf8");
  const studioVersion = raw.match(/studioVersion = "([^"]+)"/)?.[1] || null;
  const studioBuildTimestamp =
    raw.match(/studioBuildTimestamp = "([^"]+)"/)?.[1] || null;
  const studioVersionMarker =
    raw.match(/studioVersionMarker = "([^"]+)"/)?.[1] || null;
  const studioBuiltAt = raw.match(/studioBuiltAt = "([^"]+)"/)?.[1] || null;
  if (!studioVersionMarker) {
    throw new Error(`Unable to parse studioVersionMarker from ${versionPath}`);
  }
  return {
    studioVersion,
    studioBuildTimestamp,
    studioVersionMarker,
    studioBuiltAt,
  };
}

export function parseStudioBuild(repo = process.cwd()) {
  const buildPath = path.join(repo, "src/shared/build.ts");
  if (!existsSync(buildPath)) return null;
  const raw = readFileSync(buildPath, "utf8");
  return raw.match(/studioBuild = "([^"]+)"/)?.[1] || null;
}

export function extractHtmlScriptSrcs(html) {
  return [...html.matchAll(/<script\b[^>]*\bsrc="([^"]+)"/g)].map((m) => m[1]);
}

export function extractHtmlStylesheetHrefs(html) {
  return [
    ...html.matchAll(
      /<link\b[^>]*rel="stylesheet"[^>]*\bhref="([^"]+)"|<link\b[^>]*\bhref="([^"]+)"[^>]*rel="stylesheet"/g,
    ),
  ].map((m) => m[1] || m[2]);
}

function collectHttpArtifacts(repo, versionMarker) {
  const uiDir = path.join(repo, "dist/ui");
  const indexPath = path.join(uiDir, "index.html");
  if (!existsSync(indexPath)) {
    throw new Error(`Missing HTTP build output: ${indexPath}`);
  }
  const indexBytes = readFileSync(indexPath);
  const indexHtml = indexBytes.toString("utf8");
  const indexSha256 = sha256Bytes(indexBytes);

  const scriptSrcs = extractHtmlScriptSrcs(indexHtml);
  if (scriptSrcs.length === 0) {
    throw new Error("dist/ui/index.html does not reference any JS script bundle");
  }
  const referencedScripts = scriptSrcs.map((src) => {
    const cleanRel = src.replace(/^\/+/, "");
    const absPath = path.join(uiDir, cleanRel);
    if (!existsSync(absPath)) {
      throw new Error(`dist/ui/index.html references missing script: ${src}`);
    }
    const bytes = readFileSync(absPath);
    const text = bytes.toString("utf8");
    return {
      src,
      path: `dist/ui/${cleanRel}`,
      sha256: sha256Bytes(bytes),
      bytes: bytes.length,
      containsVersionMarker: text.includes(versionMarker),
    };
  });

  const referencedStyles = extractHtmlStylesheetHrefs(indexHtml).map((href) => {
    const cleanRel = href.replace(/^\/+/, "");
    const absPath = path.join(uiDir, cleanRel);
    if (!existsSync(absPath)) {
      throw new Error(`dist/ui/index.html references missing stylesheet: ${href}`);
    }
    const bytes = readFileSync(absPath);
    return {
      href,
      path: `dist/ui/${cleanRel}`,
      sha256: sha256Bytes(bytes),
      bytes: bytes.length,
    };
  });

  const assets = {};
  walkTreeFiles(uiDir, uiDir, assets);

  return {
    indexHtml: {
      path: "dist/ui/index.html",
      sha256: indexSha256,
      bytes: indexBytes.length,
    },
    referencedScripts,
    referencedStyles,
    bundleDigest: hashMapCanonical(assets),
    fileCount: Object.keys(assets).length,
    assets,
  };
}

function collectMcpArtifact(repo, versionMarker) {
  const mcpPath = path.join(repo, "dist/mcp/index.html");
  if (!existsSync(mcpPath)) {
    throw new Error(`Missing MCP build output: ${mcpPath}`);
  }
  const bytes = readFileSync(mcpPath);
  const text = bytes.toString("utf8");
  return {
    indexHtml: {
      path: "dist/mcp/index.html",
      sha256: sha256Bytes(bytes),
      bytes: bytes.length,
      containsVersionMarker: text.includes(versionMarker),
    },
  };
}

export function computeManifestSelfDigest(manifestWithoutDigest) {
  const copy = { ...manifestWithoutDigest };
  delete copy.manifestDigest;
  return sha256Bytes(Buffer.from(JSON.stringify(copy), "utf8"));
}

export function buildReleaseManifest(repo = process.cwd()) {
  const pkg = JSON.parse(readFileSync(path.join(repo, "package.json"), "utf8"));
  const versionInfo = parseVersionTs(repo);
  const studioBuild = parseStudioBuild(repo);
  const monster = computeMonsterIdentity(repo);
  const source = computeRootSourceDigest(repo, monster);
  const git = readGitIdentity(repo);

  const skillsManifestPath = path.join(repo, SKILLS_MANIFEST_RELATIVE_PATH);
  const skillsManifest = existsSync(skillsManifestPath)
    ? JSON.parse(readFileSync(skillsManifestPath, "utf8"))
    : buildControlledSkillsManifest(repo);
  const skillsManifestSha256 = existsSync(skillsManifestPath)
    ? sha256File(skillsManifestPath)
    : sha256Bytes(Buffer.from(JSON.stringify(skillsManifest, null, 2) + "\n", "utf8"));

  const httpArtifacts = collectHttpArtifacts(repo, versionInfo.studioVersionMarker);
  const mcpArtifacts = collectMcpArtifact(repo, versionInfo.studioVersionMarker);

  const manifestBody = {
    schemaVersion: 1,
    packageName: pkg.name,
    packageVersion: pkg.version,
    studioVersionMarker: versionInfo.studioVersionMarker,
    studioBuildTimestamp: versionInfo.studioBuildTimestamp,
    studioBuiltAt: versionInfo.studioBuiltAt,
    studioBuild,
    git,
    source: {
      ...source,
      releaseIdentity: `v${pkg.version}+${source.shortDigest}`,
    },
    artifacts: {
      http: httpArtifacts,
      mcp: mcpArtifacts,
    },
    skills: {
      manifestPath: SKILLS_MANIFEST_RELATIVE_PATH,
      manifestSha256: skillsManifestSha256,
      skillCount: skillsManifest.skillCount,
      rootSkillCount: skillsManifest.rootSkillCount,
      packageSkillCount: skillsManifest.packageSkillCount,
      digest: skillsManifest.digest,
      names: Object.keys(skillsManifest.skills || {}).sort(codepointSort),
    },
    monster,
  };

  return {
    ...manifestBody,
    manifestDigest: computeManifestSelfDigest(manifestBody),
  };
}

export function writeReleaseManifest(
  repo = process.cwd(),
  outputPath = path.join(repo, RELEASE_MANIFEST_RELATIVE_PATH),
) {
  const manifest = buildReleaseManifest(repo);
  mkdirSync(path.dirname(outputPath), { recursive: true });
  writeFileSync(outputPath, JSON.stringify(manifest, null, 2) + "\n");
  return manifest;
}

/**
 * Verify observed release surfaces against a release manifest.
 * Strictly distinguishes HTTP endpoint, MCP resource, real user main window,
 * chat sidebar, and newly opened verification page. Refreshing only a new verification
 * page NEVER satisfies `requireMainWindow: true`.
 */
export function verifyReleaseSurfaces(manifest, observations, options = {}) {
  const errors = [];
  const expectedMarker = manifest?.studioVersionMarker;
  const expectedHttpIndexSha = manifest?.artifacts?.http?.indexHtml?.sha256;
  const expectedHttpScripts = manifest?.artifacts?.http?.referencedScripts || [];
  const expectedMcpSha = manifest?.artifacts?.mcp?.indexHtml?.sha256;

  if (!expectedMarker) {
    errors.push("Release manifest is missing studioVersionMarker");
  }

  // 1. HTTP surface check
  if (observations?.http) {
    const httpObs = observations.http;
    if (httpObs.indexHtmlSha256 && httpObs.indexHtmlSha256 !== expectedHttpIndexSha) {
      errors.push(
        `HTTP index.html SHA-256 mismatch: expected ${expectedHttpIndexSha}, got ${httpObs.indexHtmlSha256}`,
      );
    }
    if (Array.isArray(httpObs.scripts)) {
      for (const expectedScript of expectedHttpScripts) {
        const matched = httpObs.scripts.find(
          (item) => item.src === expectedScript.src || item.path === expectedScript.path,
        );
        if (!matched) {
          errors.push(`HTTP surface missing referenced script: ${expectedScript.src}`);
        } else if (matched.sha256 !== expectedScript.sha256) {
          errors.push(
            `HTTP script ${expectedScript.src} SHA-256 mismatch: expected ${expectedScript.sha256}, got ${matched.sha256}`,
          );
        }
      }
      if (!httpObs.scripts.some((item) => item.containsVersionMarker)) {
        errors.push(`HTTP served scripts do not contain ${expectedMarker}`);
      }
    } else if (httpObs.versionMarker !== expectedMarker) {
      errors.push(
        `HTTP surface version marker mismatch: expected ${expectedMarker}, got ${httpObs.versionMarker || "none"}`,
      );
    }
  } else if (options.requireHttp !== false) {
    errors.push("Missing HTTP surface observation");
  }

  // 2. MCP surface check
  if (observations?.mcp) {
    const mcpObs = observations.mcp;
    if (mcpObs.sha256 && mcpObs.sha256 !== expectedMcpSha) {
      errors.push(
        `MCP workbench resource SHA-256 mismatch: expected ${expectedMcpSha}, got ${mcpObs.sha256}`,
      );
    }
    if (
      mcpObs.containsVersionMarker === false ||
      (mcpObs.versionMarker && mcpObs.versionMarker !== expectedMarker)
    ) {
      errors.push(
        `MCP workbench version marker mismatch: expected ${expectedMarker}, got ${mcpObs.versionMarker || "missing"}`,
      );
    }
  } else if (options.requireMcp !== false) {
    errors.push("Missing MCP surface observation");
  }

  // 3. Main window vs verification page / sidebar separation
  const mainWindow = observations?.mainWindow || null;
  const verificationPage = observations?.verificationPage || null;
  const chatSidebar = observations?.chatSidebar || null;

  if (options.requireMainWindow) {
    if (!mainWindow || !mainWindow.verified) {
      if (verificationPage?.versionMarker === expectedMarker) {
        errors.push(
          "Main window is not verified on the new build; refreshing only a newly opened verification page does not prove the active main window updated",
        );
      } else {
        errors.push("Main window observation is missing or unverified");
      }
    } else if (mainWindow.versionMarker !== expectedMarker) {
      errors.push(
        `Main window still displays stale build ${mainWindow.versionMarker || "none"} (expected ${expectedMarker}); refreshing a separate verification page does not satisfy hot-update acceptance`,
      );
    }
  } else if (mainWindow && mainWindow.versionMarker && mainWindow.versionMarker !== expectedMarker) {
    errors.push(
      `Observed main window is stale: expected ${expectedMarker}, got ${mainWindow.versionMarker}`,
    );
  }

  return {
    ok: errors.length === 0,
    expectedMarker,
    errors,
    surfaces: {
      http: Boolean(observations?.http),
      mcp: Boolean(observations?.mcp),
      mainWindow: mainWindow
        ? {
            verified: Boolean(mainWindow.verified),
            versionMarker: mainWindow.versionMarker || null,
            matches: mainWindow.versionMarker === expectedMarker,
          }
        : null,
      chatSidebar: chatSidebar
        ? {
            versionMarker: chatSidebar.versionMarker || null,
            matches: chatSidebar.versionMarker === expectedMarker,
          }
        : null,
      verificationPage: verificationPage
        ? {
            versionMarker: verificationPage.versionMarker || null,
            matches: verificationPage.versionMarker === expectedMarker,
          }
        : null,
    },
  };
}
