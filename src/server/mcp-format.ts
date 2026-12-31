export function shouldUseCompactMcpText(params: {
  args?: Record<string, unknown>;
  meta?: Record<string, unknown>;
  clientCapabilities?: Record<string, unknown>;
  env?: Record<string, string | undefined>;
}): boolean {
  if (params.args?.compact === true) return true;
  if (params.args?.compact === false) return false;
  if (
    params.meta?.compactText === true ||
    params.meta?.["gameStudio/compactText"] === true
  ) {
    return true;
  }
  const experimental = params.clientCapabilities?.experimental as
    | Record<string, unknown>
    | undefined;
  if (
    experimental?.compactText === true ||
    experimental?.["gameStudio/compactText"] === true ||
    experimental?.structuredContentCompactText === true
  ) {
    return true;
  }
  if ((params.env ?? process.env).STUDIO_MCP_COMPACT_TEXT === "1") {
    return true;
  }
  return false;
}

export function formatMcpToolText(
  name: string,
  result: unknown,
  compact: boolean,
): string {
  if (!compact) return JSON.stringify(result);
  if (!result || typeof result !== "object") return JSON.stringify(result);
  const r = result as Record<string, any>;
  switch (name) {
    case "project_open":
      return JSON.stringify({
        tool: name,
        compact: true,
        projectId: r.project?.id,
        projectName: r.project?.name,
        sync: r.sync,
        projection: r.projection,
        counts: r.counts ?? {
          assets: Array.isArray(r.assets) ? r.assets.length : undefined,
          canvases: Array.isArray(r.canvases) ? r.canvases.length : undefined,
          tasks: Array.isArray(r.tasks) ? r.tasks.length : undefined,
          runs: Array.isArray(r.runs) ? r.runs.length : undefined,
          reviews: Array.isArray(r.reviews) ? r.reviews.length : undefined,
          exports: Array.isArray(r.exports) ? r.exports.length : undefined,
        },
        canvasIds: Array.isArray(r.canvasHeaders)
          ? r.canvasHeaders.map((c: any) => c.id)
          : Array.isArray(r.canvases)
            ? r.canvases.map((c: any) => c.id)
            : undefined,
      });
    case "asset_search":
      return JSON.stringify({
        tool: name,
        compact: true,
        total: r.total,
        cursor: r.cursor,
        returned: Array.isArray(r.assets) ? r.assets.length : 0,
        assetIds: Array.isArray(r.assets)
          ? r.assets.map((a: any) => ({
              id: a.id,
              name: a.name,
              kind: a.kind,
              latestRevisionId: a.latestRevisionId,
              versionCount: a.versionCount,
            }))
          : [],
      });
    case "selection_context":
      return JSON.stringify({
        tool: name,
        compact: true,
        projectId: r.project?.id,
        canvasId: r.canvas?.id,
        graphRevision: r.canvas?.graphRevision,
        nodeIds: Array.isArray(r.selection)
          ? r.selection.map((s: any) => s.nodeId)
          : [],
        revisionIds: Array.isArray(r.revisions)
          ? r.revisions.map((rev: any) => rev.id)
          : [],
        runIds: Array.isArray(r.runs) ? r.runs.map((run: any) => run.id) : [],
      });
    case "studio_open":
      return JSON.stringify({
        tool: name,
        compact: true,
        projectId: r.project?.project?.id,
        projectCount: Array.isArray(r.projects) ? r.projects.length : 0,
        navigationId: r.navigationId,
        navigationStatus: r.navigationStatus,
        url: r.url,
        target: r.target,
      });
    case "asset_inspect":
      return JSON.stringify({
        tool: name,
        compact: true,
        assetId: r.asset?.id,
        name: r.asset?.name,
        latestRevisionId: r.asset?.latestRevisionId,
        revisionCount: Array.isArray(r.asset?.revisions)
          ? r.asset.revisions.length
          : 0,
        referenceCount: Array.isArray(r.references) ? r.references.length : 0,
      });
    case "canvas_open":
      return JSON.stringify({
        tool: name,
        compact: true,
        canvasId: r.id,
        name: r.name,
        graphRevision: r.graphRevision,
        layoutRevision: r.layoutRevision,
        nodeCount: Array.isArray(r.nodes) ? r.nodes.length : 0,
        edgeCount: Array.isArray(r.edges) ? r.edges.length : 0,
      });
    case "workflow_get":
      return JSON.stringify({
        tool: name,
        compact: true,
        runId: r.run?.id,
        status: r.run?.status,
        revision: r.run?.revision,
        nextAction: r.nextAction?.key,
        claimableDagNodeKeys: Array.isArray(r.claimableDagNodes)
          ? r.claimableDagNodes.map((n: any) => n.key)
          : [],
      });
    default: {
      const summary: Record<string, unknown> = { tool: name, compact: true };
      for (const key of [
        "id",
        "projectId",
        "canvasId",
        "assetId",
        "revisionId",
        "runId",
        "taskId",
        "status",
        "revision",
        "cursor",
        "total",
      ]) {
        if (r[key] !== undefined) summary[key] = r[key];
      }
      return JSON.stringify(summary);
    }
  }
}
