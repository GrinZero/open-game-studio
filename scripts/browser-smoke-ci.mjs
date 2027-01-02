import { spawn } from "node:child_process";
import { mkdtempSync, rmSync } from "node:fs";
import net from "node:net";
import os from "node:os";
import path from "node:path";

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

async function waitForHealth(baseUrl, httpServer, timeoutMs = 15000) {
  const deadline = Date.now() + timeoutMs;
  let lastError;
  while (Date.now() < deadline) {
    if (httpServer.exitCode !== null) {
      throw new Error(
        `HTTP server exited before becoming healthy (code=${httpServer.exitCode})`,
      );
    }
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

async function stopProcess(child) {
  if (!child || child.exitCode !== null) return;
  child.kill("SIGTERM");
  await new Promise((resolve) => {
    const timer = setTimeout(() => {
      if (child.exitCode === null) child.kill("SIGKILL");
      resolve();
    }, 3000);
    child.once("exit", () => {
      clearTimeout(timer);
      resolve();
    });
  });
}

const dir = mkdtempSync(path.join(os.tmpdir(), "studio-ui-smoke-"));
const studioHome = path.join(dir, "studio-home");
const codexHome = path.join(dir, "codex-home");
const port = await findFreePort();
const baseUrl = `http://127.0.0.1:${port}`;
const tsxCli = path.resolve("node_modules/tsx/dist/cli.mjs");

const serverEnv = {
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
  { env: serverEnv, stdio: ["ignore", "pipe", "pipe"] },
);

let httpLogs = "";
httpServer.stdout?.on("data", (chunk) => {
  httpLogs += chunk.toString("utf8");
});
httpServer.stderr?.on("data", (chunk) => {
  httpLogs += chunk.toString("utf8");
});

let browserSmokeChild;
let cleanedUp = false;
async function cleanup() {
  if (cleanedUp) return;
  cleanedUp = true;
  await stopProcess(browserSmokeChild);
  await stopProcess(httpServer);
  rmSync(dir, { recursive: true, force: true });
}

for (const signal of ["SIGINT", "SIGTERM"]) {
  process.once(signal, () => {
    cleanup().finally(() => process.exit(1));
  });
}

try {
  const health = await waitForHealth(baseUrl, httpServer);
  if (health.status !== "ok") {
    throw new Error(`Unexpected health status: ${JSON.stringify(health)}`);
  }

  const exitCode = await new Promise((resolve, reject) => {
    browserSmokeChild = spawn(
      process.execPath,
      [path.resolve("scripts/browser-smoke.mjs")],
      {
        env: {
          ...serverEnv,
          STUDIO_TEST_URL: baseUrl,
        },
        stdio: "inherit",
      },
    );
    browserSmokeChild.on("error", reject);
    browserSmokeChild.on("exit", (code, signal) => {
      if (signal) resolve(1);
      else resolve(code ?? 1);
    });
  });

  if (exitCode !== 0) {
    throw new Error(`browser-smoke.mjs exited with code ${exitCode}`);
  }
} catch (error) {
  console.error("Managed UI smoke failed. HTTP server logs:\n", httpLogs);
  process.exitCode = 1;
  throw error;
} finally {
  await cleanup();
}
