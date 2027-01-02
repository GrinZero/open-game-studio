import assert from "node:assert/strict";
import { spawn } from "node:child_process";
import { mkdtempSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import net from "node:net";
import os from "node:os";
import path from "node:path";
import { Client } from "@modelcontextprotocol/sdk/client/index.js";
import { StdioClientTransport } from "@modelcontextprotocol/sdk/client/stdio.js";
import {
  RELEASE_MANIFEST_RELATIVE_PATH,
  extractHtmlScriptSrcs,
  extractHtmlStylesheetHrefs,
  sha256Bytes,
  verifyReleaseSurfaces,
} from "./release-manifest.mjs";

async function findFreePort() {
  return await new Promise((resolve, reject) => {
    const server = net.createServer();
    server.listen(0, "127.0.0.1", () => {
      const addr = server.address();
      if (!addr || typeof addr === "string") {
        server.close();
        reject(new Error("failed to allocate free port"));
        return;
      }
      const { port } = addr;
      server.close(() => resolve(port));
    });
    server.on("error", reject);
  });
}

async function waitForHealth(baseUrl, timeoutMs = 15000) {
  const deadline = Date.now() + timeoutMs;
  let lastError;
  while (Date.now() < deadline) {
    try {
      const res = await fetch(`${baseUrl}/api/health`);
      if (res.ok) return await res.json();
      lastError = new Error(`HTTP ${res.status}`);
    } catch (error) {
      lastError = error;
    }
    await new Promise((r) => setTimeout(r, 150));
  }
  throw new Error(`HTTP server did not become healthy: ${String(lastError)}`);
}

async function fetchOkBytes(url) {
  const res = await fetch(url);
  assert.equal(
    res.status,
    200,
    `Expected HTTP 200 for ${url}, got ${res.status}`,
  );
  return Buffer.from(await res.arrayBuffer());
}

const startedAt = Date.now();
const dir = mkdtempSync(path.join(os.tmpdir(), "studio-ci-smoke-"));
const studioHome = path.join(dir, "studio-home");
const codexHome = path.join(dir, "codex-home");
const projectRoot = path.join(dir, "smoke-project");
const port = await findFreePort();
const baseUrl = `http://127.0.0.1:${port}`;
const tsxCli = path.resolve("node_modules/tsx/dist/cli.mjs");

const versionSource = readFileSync("src/shared/version.ts", "utf8");
const markerMatch = versionSource.match(/studioVersionMarker = "([^"]+)"/);
assert.ok(
  markerMatch,
  "studioVersionMarker must exist in src/shared/version.ts",
);
const versionMarker = markerMatch[1];

const releaseManifest = JSON.parse(
  readFileSync(RELEASE_MANIFEST_RELATIVE_PATH, "utf8"),
);
assert.equal(
  releaseManifest.studioVersionMarker,
  versionMarker,
  "dist/release-manifest.json studioVersionMarker must match src/shared/version.ts",
);

const sharedEnv = {
  ...Object.fromEntries(
    Object.entries(process.env).filter((entry) => entry[1] !== undefined),
  ),
  STUDIO_HOME: studioHome,
  CODEX_HOME: codexHome,
  PORT: String(port),
  NODE_ENV: "production",
};

const httpServer = spawn(
  process.execPath,
  [tsxCli, "src/server/http.ts", "--production"],
  { env: sharedEnv, stdio: ["ignore", "pipe", "pipe"] },
);
let httpLogs = "";
httpServer.stdout?.on("data", (chunk) => {
  httpLogs += chunk.toString("utf8");
});
httpServer.stderr?.on("data", (chunk) => {
  httpLogs += chunk.toString("utf8");
});

const client = new Client(
  { name: "studio-ci-smoke", version: "1.0.0" },
  { capabilities: {} },
);
const transport = new StdioClientTransport({
  command: process.execPath,
  args: [tsxCli, "src/server/mcp.ts"],
  env: sharedEnv,
  stderr: "pipe",
});

try {
  const health = await waitForHealth(baseUrl);
  assert.equal(health.status, "ok");

  const indexBytes = await fetchOkBytes(`${baseUrl}/`);
  const indexHtml = indexBytes.toString("utf8");
  assert.ok(
    indexHtml.includes('<div id="root"></div>'),
    "Production HTTP UI index must render root container",
  );
  const scriptMatches = extractHtmlScriptSrcs(indexHtml);
  assert.ok(
    scriptMatches.length > 0,
    "Production HTTP UI index must reference at least one JS bundle",
  );
  const observedScripts = [];
  for (const scriptSrc of scriptMatches) {
    const scriptUrl = scriptSrc.startsWith("http")
      ? scriptSrc
      : `${baseUrl}${scriptSrc.startsWith("/") ? "" : "/"}${scriptSrc}`;
    const scriptBytes = await fetchOkBytes(scriptUrl);
    const scriptText = scriptBytes.toString("utf8");
    observedScripts.push({
      src: scriptSrc,
      sha256: sha256Bytes(scriptBytes),
      containsVersionMarker: scriptText.includes(versionMarker),
    });
  }
  assert.ok(
    observedScripts.some((s) => s.containsVersionMarker),
    `HTTP served JS bundle must contain ${versionMarker}`,
  );

  // Verify stylesheets referenced by index.html return HTTP 200 with exact SHA-256
  const styleHrefs = extractHtmlStylesheetHrefs(indexHtml);
  const observedStyles = [];
  for (const href of styleHrefs) {
    const styleUrl = href.startsWith("http")
      ? href
      : `${baseUrl}${href.startsWith("/") ? "" : "/"}${href}`;
    const styleBytes = await fetchOkBytes(styleUrl);
    observedStyles.push({
      href,
      sha256: sha256Bytes(styleBytes),
    });
  }

  // Verify every registered JS & CSS asset (including lazy-loaded chunks like GLTFLoader / vrm-stage)
  const observedAssets = [];
  const manifestAssets = releaseManifest.artifacts?.http?.assets || {};
  for (const rel of Object.keys(manifestAssets).sort()) {
    if (!rel.endsWith(".js") && !rel.endsWith(".css")) continue;
    const assetUrl = `${baseUrl}/${rel.replace(/^\/+/, "")}`;
    const assetBytes = await fetchOkBytes(assetUrl);
    observedAssets.push({
      rel,
      sha256: sha256Bytes(assetBytes),
    });
  }
  assert.ok(
    observedAssets.length >= observedScripts.length + observedStyles.length,
    "CI smoke must verify all registered JS/CSS chunks",
  );

  await client.connect(transport);
  const resource = await client.readResource({
    uri: "ui://game-studio/workbench",
  });
  const view = resource.contents[0];
  assert.ok(
    "text" in view && view.text.includes(versionMarker),
    `MCP workbench HTML must contain ${versionMarker}`,
  );
  const mcpSha256 = sha256Bytes(Buffer.from(view.text, "utf8"));

  const surfaceCheck = verifyReleaseSurfaces(
    releaseManifest,
    {
      http: {
        indexHtmlSha256: sha256Bytes(indexBytes),
        scripts: observedScripts,
        styles: observedStyles,
        assets: observedAssets,
      },
      mcp: {
        sha256: mcpSha256,
        versionMarker,
        containsVersionMarker: view.text.includes(versionMarker),
      },
    },
    { requireHttp: true, requireMcp: true, requireMainWindow: false },
  );
  assert.equal(
    surfaceCheck.ok,
    true,
    `HTTP/MCP served artifacts do not match release manifest: ${surfaceCheck.errors.join("; ")}`,
  );

  // Create project via MCP
  const created = await client.callTool({
    name: "project_manage",
    arguments: {
      action: "create",
      name: "CI Smoke Project",
      root: projectRoot,
    },
  });
  assert.equal(created.isError, undefined, JSON.stringify(created));
  const project = created.structuredContent.result;
  assert.ok(project.id);

  // Import a file via HTTP into the same project
  const docFile = path.join(projectRoot, "design.md");
  writeFileSync(
    docFile,
    "# CI Smoke Spec\nVerified HTTP + MCP shared state.\n",
  );
  const importRes = await fetch(
    `${baseUrl}/api/projects/${project.id}/import-paths`,
    {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ fileRefs: ["design.md"], name: "CI Spec" }),
    },
  );
  assert.equal(importRes.status, 200, await importRes.clone().text());
  const imported = await importRes.json();
  assert.ok(imported.id);

  // Read snapshot from both HTTP and MCP and assert parity
  const httpSnap = await (
    await fetch(`${baseUrl}/api/projects/${project.id}`)
  ).json();
  const mcpOpen = await client.callTool({
    name: "project_open",
    arguments: { projectId: project.id },
  });
  assert.equal(mcpOpen.isError, undefined, JSON.stringify(mcpOpen));
  const mcpSnap = mcpOpen.structuredContent.result;

  assert.equal(httpSnap.project.id, project.id);
  assert.equal(mcpSnap.project.id, project.id);
  assert.equal(httpSnap.assets.length, 1);
  assert.equal(mcpSnap.assets.length, 1);
  assert.equal(httpSnap.assets[0].revisions[0].id, imported.id);
  assert.equal(mcpSnap.assets[0].revisions[0].id, imported.id);

  const elapsedMs = Date.now() - startedAt;
  console.log(
    `CI smoke OK: HTTP + MCP shared project ${project.id}, version ${versionMarker}, release ${releaseManifest.source.releaseIdentity}, verified ${observedAssets.length} HTTP assets (${observedStyles.length} CSS), duration ${elapsedMs}ms`,
  );
} catch (error) {
  console.error("CI smoke failed. HTTP server logs:\n", httpLogs);
  throw error;
} finally {
  await client.close().catch(() => {});
  httpServer.kill("SIGTERM");
  await new Promise((resolve) => {
    const timer = setTimeout(() => {
      httpServer.kill("SIGKILL");
      resolve();
    }, 3000);
    httpServer.once("exit", () => {
      clearTimeout(timer);
      resolve();
    });
  });
  rmSync(dir, { recursive: true, force: true });
}
