import { targetQuery } from "../shared/workbench-target";
import { App as McpExtApp } from "@modelcontextprotocol/ext-apps";
import { installAppTransport, request } from "./api";
import { studioBuild } from "../shared/build";
import {
  launchRequest,
  launchSequence,
  receiveLaunch,
} from "./workbench-launch";
import { primeWorkbenchBootstrap } from "./workbench-bootstrap";
import {
  prefetchForWorkbenchTarget,
  preloadChunksForTarget,
} from "./chunk-prefetch";
import type { Project, ProjectSnapshot } from "../shared/types";
import { applyLocale, resolveInitialLocale, translate } from "./i18n";
import "./style.css";

type StudioOpenServiceResponse = {
  build?: string;
  projects?: Project[];
  project?: ProjectSnapshot;
};

applyLocale(resolveInitialLocale());
document.documentElement.dataset.mcpApp = "true";
// Hosts may omit the initial mode. Keep that case bounded like a chat embed.
document.documentElement.dataset.mcpDisplayMode = "inline";

const root = document.getElementById("root")!;

// Render an immediate lightweight boot shell so users see feedback while
// host IPC connection and service handshake run in parallel.
function renderBootShell(message: string) {
  const shell = document.createElement("div");
  shell.className = "workbench-boot-shell";
  shell.setAttribute("role", "status");
  shell.setAttribute("aria-live", "polite");
  const title = document.createElement("strong");
  title.textContent = "Open Game Studio";
  const note = document.createElement("span");
  note.textContent = message;
  shell.append(title, note);
  root.replaceChildren(shell);
}

renderBootShell(translate("mcp.connecting"));

// Initialize the service-independent React/UI mount shell concurrently with
// host connection and studio_open compatibility verification.
const mountModulePromise = import("./mount-workbench");

// Pre-warm target subview initializer if the saved launch payload already
// identifies a deep link (e.g., iframe reload into a workspace/character view).
prefetchForWorkbenchTarget(launchRequest());

const app = new McpExtApp(
  { name: "Open Game Studio", version: "0.1.14" },
  { availableDisplayModes: ["fullscreen", "inline"] },
  { autoResize: false },
);

let mounted = false;

app.ontoolinput = ({ arguments: args }) => {
  receiveLaunch(args);
  prefetchForWorkbenchTarget(launchRequest());
};
app.ontoolresult = (result) => {
  const payload = (result.structuredContent as { result?: unknown } | undefined)
    ?.result;
  receiveLaunch(payload);
  // If a newer launch result arrived before React mounted, prime its matching
  // project snapshot so App can render the latest target immediately without
  // an extra round-trip.
  if (!mounted && payload && typeof payload === "object") {
    const data = payload as StudioOpenServiceResponse;
    const latestProjectId = launchRequest().projectId;
    if (
      data.project?.project?.id &&
      data.project.project.id === latestProjectId
    ) {
      primeWorkbenchBootstrap({
        projects: data.projects,
        snapshot: data.project,
      });
    } else if (Array.isArray(data.projects)) {
      primeWorkbenchBootstrap({ projects: data.projects });
    }
  }
  prefetchForWorkbenchTarget(launchRequest());
};
function syncDisplayMode() {
  document.documentElement.dataset.mcpDisplayMode =
    app.getHostContext()?.displayMode === "fullscreen"
      ? "fullscreen"
      : "inline";
}
app.addEventListener("hostcontextchanged", syncDisplayMode);

await app.connect();
syncDisplayMode();
installAppTransport(app);

// Capture the navigation sequence right before sending studio_open so a late
// handshake response can still check build compatibility without overwriting a
// newer navigation intent delivered by the host while studio_open was in flight.
const openSeq = launchSequence();
const openBody = launchRequest();

const [service, mountModule] = await Promise.all([
  request<StudioOpenServiceResponse>("/api/tools/studio_open", {
    method: "POST",
    body: JSON.stringify(openBody),
  }).catch(() => undefined),
  mountModulePromise,
]);

const handshakeStale = launchSequence() !== openSeq;

if (service && !handshakeStale) {
  receiveLaunch(service);
}

if (service && service.build !== studioBuild) {
  const fallbackUrl = `http://127.0.0.1:4310/?${targetQuery(launchRequest())}`;
  const panel = document.createElement("div");
  panel.className = "workbench-reconnect";
  const title = document.createElement("h2");
  title.textContent = translate("mcp.reconnectTitle");
  const detail = document.createElement("p");
  detail.textContent = translate("mcp.reconnectDetail");
  const button = document.createElement("button");
  button.className = "button primary";
  button.textContent = translate("mcp.openNewWorkbench");
  button.onclick = async () => {
    try {
      await app.openLink({ url: fallbackUrl });
    } catch {
      detail.textContent = translate("mcp.openLinkFallback", {
        url: fallbackUrl,
      });
    }
  };
  panel.append(title, detail, button);
  root.replaceChildren(panel);
} else {
  if (service) {
    if (!handshakeStale) {
      primeWorkbenchBootstrap({
        projects: service.projects,
        snapshot: service.project,
      });
    } else if (Array.isArray(service.projects)) {
      // Preserve fresh project list, but never inject stale project A snapshot
      // when the host has already navigated to a newer target B.
      primeWorkbenchBootstrap({ projects: service.projects });
    }
  }
  await preloadChunksForTarget(launchRequest()).catch(() => undefined);
  mounted = true;
  mountModule.mountWorkbench(root);
}
