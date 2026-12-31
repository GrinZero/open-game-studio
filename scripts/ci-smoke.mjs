import assert from "node:assert/strict";
import { spawn } from "node:child_process";
import {
  mkdtempSync,
  readFileSync,
  rmSync,
  writeFileSync,
} from "node:fs";
import net from "node:net";
import os from "node:os";
import path from "node:path";
import { Client } from "@modelcontextprotocol/sdk/client/index.js";
import { StdioClientTransport } from "@modelcontextprotocol/sdk/client/stdio.js";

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

const dir = mkdtempSync(path.join(os.tmpdir(), "studio-ci-smoke-"));
const studioHome = path.join(dir, "studio-home");
const codexHome = path.join(dir, "codex-home");
const projectRoot = path.join(dir, "smoke-project");
const port = await findFreePort();
const baseUrl = `http://127.0.0.1:${port}`;
const tsxCli = path.resolve("node_modules/tsx/dist/cli.mjs");

const versionSource = readFileSync("src/shared/version.ts", "utf8");
const markerMatch = versionSource.match(/studioVersionMarker = "([^"]+)"/);
assert.ok(markerMatch, "studioVersionMarker must exist in src/shared/version.ts");
const versionMarker = markerMatch[1];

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

  const indexHtml = await (await fetch(`${baseUrl}/`)).text();
  assert.ok(
    indexHtml.includes('<div id="root"></div>'),
    "Production HTTP UI index must render root container",
  );
  const scriptMatches = [...indexHtml.matchAll(/<script[^>]+src="([^"]+)"/g)].map(
    (m) => m[1],
  );
  assert.ok(
    scriptMatches.length > 0,
    "Production HTTP UI index must reference at least one JS bundle",
  );
  let httpMarkerFound = false;
  for (const scriptSrc of scriptMatches) {
    const scriptUrl = scriptSrc.startsWith("http")
      ? scriptSrc
      : `${baseUrl}${scriptSrc.startsWith("/") ? "" : "/"}${scriptSrc}`;
    const scriptText = await (await fetch(scriptUrl)).text();
    if (scriptText.includes(versionMarker)) {
      httpMarkerFound = true;
      break;
    }
  }
  assert.ok(
    httpMarkerFound,
    `HTTP served JS bundle must contain ${versionMarker}`,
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
  writeFileSync(docFile, "# CI Smoke Spec\nVerified HTTP + MCP shared state.\n");
  const importRes = await fetch(`${baseUrl}/api/projects/${project.id}/import-paths`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ fileRefs: ["design.md"], name: "CI Spec" }),
  });
  assert.equal(importRes.status, 200, await importRes.clone().text());
  const imported = await importRes.json();
  assert.ok(imported.id);

  // Read snapshot from both HTTP and MCP and assert parity
  const httpSnap = await (await fetch(`${baseUrl}/api/projects/${project.id}`)).json();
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

  console.log(
    `CI smoke OK: HTTP + MCP shared project ${project.id}, version ${versionMarker}`,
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
