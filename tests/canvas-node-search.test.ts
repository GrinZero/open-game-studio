import test from "node:test";
import assert from "node:assert/strict";
import type {
  Asset,
  GenerationTask,
  StudioNode,
  WorkflowInstance,
} from "../src/shared/types";
import { buildAssetLookupIndex, buildTaskMap } from "../src/ui/canvas-nodes";
import {
  buildCanvasNodeSearchEntries,
  isEditableShortcutTarget,
  searchCanvasNodes,
  type CanvasNodeSearchContext,
} from "../src/ui/canvas-node-search";

function makeFixture(): {
  nodes: StudioNode[];
  ctx: CanvasNodeSearchContext;
} {
  const assets: Asset[] = [
    {
      id: "asset-hero",
      name: "Valkyrie Concept Art",
      kind: "image",
      tags: ["分类:角色", "armor", "main-cast"],
      archived: false,
      revision: 1,
      latestRevisionId: "rev-1",
      createdAt: "2026-01-01T00:00:00.000Z",
      revisions: [],
    },
    {
      id: "asset-sword",
      name: "Dragon Blade Mesh",
      kind: "model",
      tags: ["分类:道具", "weapon"],
      archived: false,
      revision: 1,
      latestRevisionId: "rev-2",
      createdAt: "2026-01-01T00:00:00.000Z",
      revisions: [],
    },
  ];

  const tasks: GenerationTask[] = [
    {
      id: "task-1",
      projectId: "proj-1",
      canvasId: "canvas-1",
      nodeId: "node-gen",
      kind: "image",
      name: "Forest Shrine Concept",
      prompt: "Sunlit mossy stone shrine with glowing cyan runes and mist",
      settings: {},
      inputSnapshot: {
        graphRevision: 1,
        targetNodeIds: [],
        revisionIds: [],
        items: [],
        prompt: "",
      },
      status: "succeeded",
      revision: 1,
      idempotencyKey: "idem-1",
      createdAt: "2026-01-01T00:00:00.000Z",
      updatedAt: "2026-01-01T00:00:00.000Z",
    },
  ];

  const instances: WorkflowInstance[] = [
    {
      id: "inst-1",
      templateVersion: "1.0.0",
      name: "Valkyrie Character Rig Pipeline",
      inputRevisionIds: ["rev-1"],
    },
  ];

  const nodes: StudioNode[] = [
    {
      id: "node-asset",
      type: "asset",
      position: { x: 0, y: 0 },
      data: {
        title: "Hero Portrait",
        assetId: "asset-hero",
        revisionId: "rev-1",
      },
    },
    {
      id: "node-note",
      type: "note",
      position: { x: 300, y: 0 },
      data: {
        title: "Lighting Direction",
        text: "Keep rim light warm gold while hero armor catches cyan bounce.",
      },
    },
    {
      id: "node-workflow",
      type: "workflow",
      position: { x: 600, y: 0 },
      data: {
        title: "Character Production",
        instanceId: "inst-1",
      },
    },
    {
      id: "node-gen",
      type: "generation",
      position: { x: 900, y: 0 },
      data: {
        title: "Environment Pass",
        taskId: "task-1",
      },
    },
    {
      id: "node-untitled-asset",
      type: "asset",
      position: { x: 1200, y: 0 },
      data: {
        title: "",
        assetId: "asset-sword",
      },
    },
  ];

  return {
    nodes,
    ctx: {
      assetIndex: buildAssetLookupIndex(assets),
      taskById: buildTaskMap(tasks),
      instances,
      locale: "en",
    },
  };
}

test("extracts metadata for all 4 StudioNode types and falls back cleanly for empty titles", () => {
  const { nodes, ctx } = makeFixture();
  const entries = buildCanvasNodeSearchEntries(nodes, ctx);
  assert.equal(entries.length, 5);

  const assetEntry = entries.find((e) => e.nodeId === "node-asset")!;
  assert.equal(assetEntry.title, "Hero Portrait");
  assert.equal(assetEntry.typeLabel, "Asset");
  assert.equal(assetEntry.assetName, "Valkyrie Concept Art");
  assert.deepEqual(assetEntry.assetTags, ["分类:角色", "armor", "main-cast"]);

  const noteEntry = entries.find((e) => e.nodeId === "node-note")!;
  assert.equal(noteEntry.typeLabel, "Note");
  assert.match(noteEntry.noteText, /rim light warm gold/);

  const workflowEntry = entries.find((e) => e.nodeId === "node-workflow")!;
  assert.equal(workflowEntry.typeLabel, "Workflow");
  assert.equal(workflowEntry.instanceName, "Valkyrie Character Rig Pipeline");

  const genEntry = entries.find((e) => e.nodeId === "node-gen")!;
  assert.equal(genEntry.typeLabel, "Generation");
  assert.equal(genEntry.taskName, "Forest Shrine Concept");
  assert.match(genEntry.taskPrompt, /glowing cyan runes/);

  const untitledEntry = entries.find(
    (e) => e.nodeId === "node-untitled-asset",
  )!;
  assert.equal(untitledEntry.title, "Dragon Blade Mesh");
});

test("filters across title, bilingual node type, asset name/tags, note text, workflow name, and generation prompt", () => {
  const { nodes, ctx } = makeFixture();

  // Case-insensitive title match
  const byTitle = searchCanvasNodes(nodes, "LIGHTING", ctx);
  assert.equal(byTitle[0]?.nodeId, "node-note");

  // Bilingual type match (Chinese query while locale is en)
  const byZhType = searchCanvasNodes(nodes, "制作流程", ctx);
  assert.deepEqual(
    byZhType.map((r) => r.nodeId),
    ["node-workflow"],
  );

  // Asset tag match
  const byTag = searchCanvasNodes(nodes, "weapon", ctx);
  assert.deepEqual(
    byTag.map((r) => r.nodeId),
    ["node-untitled-asset"],
  );

  // Workflow instance name match
  const byInstance = searchCanvasNodes(nodes, "rig pipeline", ctx);
  assert.deepEqual(
    byInstance.map((r) => r.nodeId),
    ["node-workflow"],
  );

  // Generation prompt match with excerpt snippet
  const byPrompt = searchCanvasNodes(nodes, "cyan runes", ctx);
  assert.deepEqual(
    byPrompt.map((r) => r.nodeId),
    ["node-gen"],
  );
  assert.match(byPrompt[0].snippet, /cyan runes/i);

  // Subsequence fuzzy match ("hrpt" -> "Hero Portrait")
  const byFuzzy = searchCanvasNodes(nodes, "hrpt", ctx);
  assert.equal(byFuzzy[0]?.nodeId, "node-asset");
});

test("ranks title matches ahead of asset/workflow/type matches and body/prompt matches", () => {
  const { nodes, ctx } = makeFixture();
  // "hero" matches node-asset title ("Hero Portrait") and node-note body ("hero armor")
  const heroResults = searchCanvasNodes(nodes, "hero", ctx);
  assert.deepEqual(
    heroResults.map((r) => r.nodeId),
    ["node-asset", "node-note"],
  );

  // "cyan" appears in note text and generation prompt; add a node titled "Cyan Reference"
  const extraNode: StudioNode = {
    id: "node-cyan-title",
    type: "note",
    position: { x: 0, y: 200 },
    data: { title: "Cyan Reference", text: "Palette swatch" },
  };
  const ranked = searchCanvasNodes([...nodes, extraNode], "cyan", ctx);
  assert.equal(ranked[0]?.nodeId, "node-cyan-title");
  assert.ok(ranked.some((r) => r.nodeId === "node-note"));
  assert.ok(ranked.some((r) => r.nodeId === "node-gen"));
});

test("handles empty query, empty canvas, localized labels, and no-match queries", () => {
  const { nodes, ctx } = makeFixture();

  // Empty canvas
  assert.deepEqual(searchCanvasNodes([], "hero", ctx), []);
  assert.deepEqual(searchCanvasNodes([], "", ctx), []);

  // Empty query returns all nodes in order with localized labels
  const allZh = searchCanvasNodes(nodes, "   ", { ...ctx, locale: "zh-CN" });
  assert.equal(allZh.length, nodes.length);
  assert.equal(allZh[0].typeLabel, "资源");
  assert.equal(allZh[1].typeLabel, "便签");
  assert.equal(allZh[2].typeLabel, "制作流程");
  assert.equal(allZh[3].typeLabel, "生成任务");

  // No matching results
  assert.deepEqual(searchCanvasNodes(nodes, "zzzz-no-match-999", ctx), []);
});

test("isEditableShortcutTarget blocks inputs, textareas, selects, and contenteditable elements", () => {
  assert.equal(isEditableShortcutTarget(null), false);
  assert.equal(isEditableShortcutTarget({ tagName: "DIV" }), false);
  assert.equal(isEditableShortcutTarget({ tagName: "BUTTON" }), false);
  assert.equal(isEditableShortcutTarget({ tagName: "input" }), true);
  assert.equal(isEditableShortcutTarget({ tagName: "TEXTAREA" }), true);
  assert.equal(isEditableShortcutTarget({ tagName: "SELECT" }), true);
  assert.equal(
    isEditableShortcutTarget({ tagName: "DIV", isContentEditable: true }),
    true,
  );
  assert.equal(
    isEditableShortcutTarget({
      tagName: "SPAN",
      getAttribute: (name) => (name === "contenteditable" ? "true" : null),
    }),
    true,
  );
  assert.equal(
    isEditableShortcutTarget({
      tagName: "SPAN",
      closest: () => ({}),
    }),
    true,
  );
});
