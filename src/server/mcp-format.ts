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

function asRecord(value: unknown): Record<string, unknown> | undefined {
  return value && typeof value === "object"
    ? (value as Record<string, unknown>)
    : undefined;
}

export function formatMcpToolText(
  name: string,
  result: unknown,
  compact: boolean,
): string {
  if (!compact) return JSON.stringify(result);
  const r = asRecord(result);
  if (!r) return JSON.stringify(result);
  const project = asRecord(r.project);
  switch (name) {
    case "project_open":
      return JSON.stringify({
        tool: name,
        compact: true,
        projectId: project?.id,
        projectName: project?.name,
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
          ? r.canvasHeaders.map((c) => asRecord(c)?.id)
          : Array.isArray(r.canvases)
            ? r.canvases.map((c) => asRecord(c)?.id)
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
          ? r.assets.map((item) => {
              const a = asRecord(item);
              return {
                id: a?.id,
                name: a?.name,
                kind: a?.kind,
                latestRevisionId: a?.latestRevisionId,
                versionCount: a?.versionCount,
              };
            })
          : [],
      });
    case "selection_context": {
      const canvas = asRecord(r.canvas);
      return JSON.stringify({
        tool: name,
        compact: true,
        projectId: project?.id,
        canvasId: canvas?.id,
        graphRevision: canvas?.graphRevision,
        nodeIds: Array.isArray(r.selection)
          ? r.selection.map((s) => asRecord(s)?.nodeId)
          : [],
        revisionIds: Array.isArray(r.revisions)
          ? r.revisions.map((rev) => asRecord(rev)?.id)
          : [],
        runIds: Array.isArray(r.runs)
          ? r.runs.map((run) => asRecord(run)?.id)
          : [],
      });
    }
    case "studio_open":
      return JSON.stringify({
        tool: name,
        compact: true,
        projectId: asRecord(project?.project)?.id,
        projectCount: Array.isArray(r.projects) ? r.projects.length : 0,
        navigationId: r.navigationId,
        navigationStatus: r.navigationStatus,
        url: r.url,
        target: r.target,
      });
    case "asset_inspect": {
      const asset = asRecord(r.asset);
      return JSON.stringify({
        tool: name,
        compact: true,
        assetId: asset?.id,
        name: asset?.name,
        latestRevisionId: asset?.latestRevisionId,
        revisionCount: Array.isArray(asset?.revisions)
          ? asset.revisions.length
          : 0,
        referenceCount: Array.isArray(r.references) ? r.references.length : 0,
      });
    }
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
    case "workflow_get": {
      const run = asRecord(r.run);
      const nextAction = asRecord(r.nextAction);
      return JSON.stringify({
        tool: name,
        compact: true,
        runId: run?.id,
        status: run?.status,
        revision: run?.revision,
        nextAction: nextAction?.key,
        claimableDagNodeKeys: Array.isArray(r.claimableDagNodes)
          ? r.claimableDagNodes.map((n) => asRecord(n)?.key)
          : [],
      });
    }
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
