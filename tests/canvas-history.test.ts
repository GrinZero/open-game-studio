import assert from "node:assert/strict";
import { mkdtempSync, rmSync, writeFileSync } from "node:fs";
import os from "node:os";
import path from "node:path";
import { test } from "node:test";
import { StudioCore } from "../src/server/core.js";
import type { Canvas, StudioEdge, StudioNode } from "../src/shared/types.js";
import {
  copyCanvasSelection,
  pasteCanvasSelection,
} from "../src/ui/canvas-clipboard.js";
import {
  MAX_CANVAS_HISTORY,
  buildAddNodesCommand,
  buildConnectEdgeCommand,
  buildDisconnectEdgesCommand,
  buildMoveNodesCommand,
  buildNoteEditCommand,
  buildRemoveElementsCommand,
  buildResizeNodeCommand,
  captureLayoutSnapshot,
  clearCanvasHistory,
  commitCanvasHistoryStep,
  formatCanvasHistoryError,
  getCanvasHistoryStack,
  isCanvasConflictError,
  peekCanvasHistory,
  pushCanvasHistory,
  resolveCanvasHistoryShortcut,
  shouldIgnoreCanvasHistoryShortcut,
  type CanvasHistoryMap,
} from "../src/ui/canvas-history.js";

function makeCanvas(nodes: StudioNode[], edges: StudioEdge[] = []): Canvas {
  return {
    id: "canvas-1",
    name: "Main",
    archived: false,
    graphRevision: 1,
    layoutRevision: 1,
    nodes,
    edges,
    viewport: { x: 0, y: 0, zoom: 1 },
    instances: [],
    updatedAt: "2027-01-01T00:00:00.000Z",
  };
}

test("single-node and multi-node deletion generate atomic inverse restore with all incident edges", () => {
  const noteA: StudioNode = {
    id: "note-a",
    type: "note",
    position: { x: 40, y: 60 },
    width: 300,
    height: 220,
    data: { title: "Prompt", text: "Keep silhouette sharp" },
  };
  const assetB: StudioNode = {
    id: "asset-b",
    type: "asset",
    position: { x: 360, y: 80 },
    data: { title: "Hero", assetId: "a1", revisionId: "r1" },
  };
  const noteC: StudioNode = {
    id: "note-c",
    type: "note",
    position: { x: 680, y: 120 },
    data: { title: "Target", text: "Final style notes" },
  };
  const edgeAB: StudioEdge = {
    id: "e-ab",
    source: "note-a",
    target: "asset-b",
    kind: "reference",
  };
  const edgeBC: StudioEdge = {
    id: "e-bc",
    source: "asset-b",
    target: "note-c",
    kind: "reference",
  };
  const edgeAC: StudioEdge = {
    id: "e-ac",
    source: "note-a",
    target: "note-c",
    kind: "reference",
  };
  const canvas = makeCanvas([noteA, assetB, noteC], [edgeAB, edgeBC, edgeAC]);

  // Single-node delete: assetB has both incoming edgeAB and outgoing edgeBC.
  const single = buildRemoveElementsCommand(canvas, ["asset-b"]);
  assert.equal(single.blockedNodes.length, 0);
  assert.ok(single.command);
  assert.equal(single.command.target, "graph");
  assert.deepEqual(single.command.redoOps, [{ op: "remove", id: "asset-b" }]);
  assert.deepEqual(single.command.undoOps, [
    { op: "add", node: assetB },
    { op: "connect", edge: edgeAB },
    { op: "connect", edge: edgeBC },
  ]);

  // Multi-node delete: noteA + assetB with overlapping incident edgeAB and explicit edge duplicate.
  const multi = buildRemoveElementsCommand(
    canvas,
    ["note-a", "asset-b"],
    ["e-ab"],
  );
  assert.equal(multi.blockedNodes.length, 0);
  assert.ok(multi.command);
  assert.deepEqual(multi.command.redoOps, [
    { op: "remove", id: "note-a" },
    { op: "remove", id: "asset-b" },
  ]);
  assert.deepEqual(multi.command.undoOps, [
    { op: "add", node: noteA },
    { op: "add", node: assetB },
    { op: "connect", edge: edgeAB },
    { op: "connect", edge: edgeBC },
    { op: "connect", edge: edgeAC },
  ]);
});

test("blocks workflow and generation nodes from irreversible deletion", () => {
  const workflowNode: StudioNode = {
    id: "wf-1",
    type: "workflow",
    position: { x: 10, y: 20 },
    data: { title: "Character Workflow", instanceId: "inst-1" },
  };
  const generationNode: StudioNode = {
    id: "gen-1",
    type: "generation",
    position: { x: 200, y: 20 },
    data: { title: "Draft Image", taskId: "task-1" },
  };
  const noteNode: StudioNode = {
    id: "note-1",
    type: "note",
    position: { x: 400, y: 20 },
    data: { title: "Note", text: "Body" },
  };
  const canvas = makeCanvas([workflowNode, generationNode, noteNode]);

  const wfBlocked = buildRemoveElementsCommand(canvas, ["note-1", "wf-1"]);
  assert.equal(wfBlocked.command, null);
  assert.deepEqual(
    wfBlocked.blockedNodes.map((n) => n.id),
    ["wf-1"],
  );

  const genBlocked = buildRemoveElementsCommand(canvas, ["gen-1"]);
  assert.equal(genBlocked.command, null);
  assert.deepEqual(
    genBlocked.blockedNodes.map((n) => n.id),
    ["gen-1"],
  );
});

test("paste batch command removes all pasted nodes on undo and recreates nodes + edges on redo", () => {
  const canvas = makeCanvas(
    [
      {
        id: "n1",
        type: "note",
        position: { x: 10, y: 20 },
        data: { title: "Prompt", text: "Blue armor" },
      },
      {
        id: "n2",
        type: "asset",
        position: { x: 280, y: 40 },
        data: { title: "Ref", assetId: "a1", revisionId: "r1" },
      },
    ],
    [{ id: "e1", source: "n1", target: "n2", kind: "reference" }],
  );
  const clip = copyCanvasSelection(canvas, ["n1", "n2"], "proj-1");
  let seq = 0;
  const pasted = pasteCanvasSelection(
    clip,
    "proj-1",
    { x: 500, y: 300 },
    () => `copy-${++seq}`,
  );
  const cmd = buildAddNodesCommand(pasted.nodes, pasted.edges, "粘贴节点");
  assert.ok(cmd);
  assert.equal(cmd.target, "graph");
  assert.deepEqual(cmd.undoOps, [
    { op: "remove", id: "copy-1" },
    { op: "remove", id: "copy-2" },
  ]);
  assert.equal(cmd.redoOps.length, 3);
  assert.deepEqual(cmd.redoOps[2], {
    op: "connect",
    edge: {
      id: "copy-3",
      source: "copy-1",
      target: "copy-2",
      kind: "reference",
    },
  });
});

test("note edit command captures title and text inverses and suppresses no-op edits", () => {
  const note: StudioNode = {
    id: "n1",
    type: "note",
    position: { x: 0, y: 0 },
    data: { title: "Old Title", text: "Old Body" },
  };
  assert.equal(
    buildNoteEditCommand(note, { title: "Old Title", text: "Old Body" }),
    null,
  );

  const titleOnly = buildNoteEditCommand(note, { title: "New Title" });
  assert.ok(titleOnly);
  assert.deepEqual(titleOnly.redoOps, [
    { op: "note", id: "n1", title: "New Title" },
  ]);
  assert.deepEqual(titleOnly.undoOps, [
    { op: "note", id: "n1", title: "Old Title" },
  ]);

  const both = buildNoteEditCommand(note, {
    title: "Renamed",
    text: "Updated Body",
  });
  assert.ok(both);
  assert.deepEqual(both.redoOps, [
    { op: "note", id: "n1", title: "Renamed", text: "Updated Body" },
  ]);
  assert.deepEqual(both.undoOps, [
    { op: "note", id: "n1", title: "Old Title", text: "Old Body" },
  ]);
});

test("stack enforces 50-entry cap, clears redo on new edit, and isolates canvases", () => {
  let map: CanvasHistoryMap = {};
  for (let i = 1; i <= 60; i++) {
    map = pushCanvasHistory(map, "canvas-a", {
      target: "graph",
      label: `step-${i}`,
      undoOps: [{ op: "remove", id: `n-${i}` }],
      redoOps: [{ op: "add", node: { id: `n-${i}` } }],
    });
  }
  const stackA = getCanvasHistoryStack(map, "canvas-a");
  assert.equal(stackA.undo.length, MAX_CANVAS_HISTORY);
  assert.equal(stackA.undo[0].label, "step-11");
  assert.equal(stackA.undo.at(-1)?.label, "step-60");
  assert.equal(stackA.redo.length, 0);

  // Undo once moves top to redo
  map = commitCanvasHistoryStep(map, "canvas-a", "undo");
  assert.equal(getCanvasHistoryStack(map, "canvas-a").undo.length, 49);
  assert.equal(peekCanvasHistory(map, "canvas-a", "redo")?.label, "step-60");

  // Canvas B is completely isolated
  map = pushCanvasHistory(map, "canvas-b", {
    target: "layout",
    label: "move-b",
    undoOps: [{ op: "move", id: "b1", position: { x: 0, y: 0 } }],
    redoOps: [{ op: "move", id: "b1", position: { x: 10, y: 20 } }],
  });
  assert.equal(getCanvasHistoryStack(map, "canvas-b").undo.length, 1);
  assert.equal(getCanvasHistoryStack(map, "canvas-a").redo.length, 1);

  // New edit on canvas-a clears its redo stack without touching canvas-b
  map = pushCanvasHistory(map, "canvas-a", {
    target: "graph",
    label: "step-61",
    undoOps: [{ op: "remove", id: "n-61" }],
    redoOps: [{ op: "add", node: { id: "n-61" } }],
  });
  assert.equal(getCanvasHistoryStack(map, "canvas-a").redo.length, 0);
  assert.equal(getCanvasHistoryStack(map, "canvas-b").undo.length, 1);

  map = clearCanvasHistory(map, "canvas-b");
  assert.equal(getCanvasHistoryStack(map, "canvas-b").undo.length, 0);
});

test("keyboard shortcut resolver and focus/modal guards follow ComfyUI and Excalidraw conventions", () => {
  assert.equal(
    resolveCanvasHistoryShortcut({
      key: "z",
      ctrlKey: true,
      metaKey: false,
      shiftKey: false,
      altKey: false,
    }),
    "undo",
  );
  assert.equal(
    resolveCanvasHistoryShortcut({
      key: "Z",
      ctrlKey: false,
      metaKey: true,
      shiftKey: false,
      altKey: false,
    }),
    "undo",
  );
  assert.equal(
    resolveCanvasHistoryShortcut({
      key: "y",
      ctrlKey: true,
      metaKey: false,
      shiftKey: false,
      altKey: false,
    }),
    "redo",
  );
  assert.equal(
    resolveCanvasHistoryShortcut({
      key: "Z",
      ctrlKey: false,
      metaKey: true,
      shiftKey: true,
      altKey: false,
    }),
    "redo",
  );
  assert.equal(
    resolveCanvasHistoryShortcut({
      key: "z",
      ctrlKey: true,
      metaKey: false,
      shiftKey: true,
      altKey: false,
    }),
    "redo",
  );
  assert.equal(
    resolveCanvasHistoryShortcut({
      key: "z",
      ctrlKey: true,
      metaKey: false,
      shiftKey: false,
      altKey: true,
    }),
    null,
  );

  assert.equal(
    shouldIgnoreCanvasHistoryShortcut({ tagName: "TEXTAREA" }, false),
    true,
  );
  assert.equal(
    shouldIgnoreCanvasHistoryShortcut({ tagName: "INPUT" }, false),
    true,
  );
  assert.equal(
    shouldIgnoreCanvasHistoryShortcut({ isContentEditable: true }, false),
    true,
  );
  assert.equal(
    shouldIgnoreCanvasHistoryShortcut({ tagName: "DIV" }, true),
    true,
  );
  assert.equal(
    shouldIgnoreCanvasHistoryShortcut({ tagName: "DIV" }, false, true),
    true,
  );
  assert.equal(
    shouldIgnoreCanvasHistoryShortcut({ tagName: "DIV" }, false, false),
    false,
  );
});

test("conflict detection and user-visible error formatting", () => {
  const conflictErr = new Error(
    "版本冲突：当前版本 5，请求版本 4。请刷新后重试。",
  );
  assert.equal(isCanvasConflictError(conflictErr), true);
  const formatted = formatCanvasHistoryError("undo", conflictErr);
  assert.equal(formatted.isConflict, true);
  assert.match(formatted.message, /撤销失败.*刷新最新状态/);

  const generic = formatCanvasHistoryError("redo", new Error("网络超时"));
  assert.equal(generic.isConflict, false);
  assert.equal(generic.message, "重做失败：网络超时");
});

test("StudioCore.canvasPatch round-trips mixed graph and layout undo/redo and surfaces 409 conflicts", () => {
  const dir = mkdtempSync(path.join(os.tmpdir(), "studio-history-"));
  const registry = path.join(dir, "registry");
  const core = new StudioCore(registry);
  try {
    const projectRoot = path.join(dir, "project");
    const project = core.projectManage({
      action: "create",
      name: "History Test",
      root: projectRoot,
    });
    // Create a minimal valid PNG asset file so we can test asset + note nodes together
    const sampleFile = path.join(projectRoot, "ref.txt");
    writeFileSync(sampleFile, "Character concept reference\n", "utf8");
    const rev = core.importPaths(project.id, [sampleFile], { name: "Concept" });
    let canvas = core.snapshot(project.id).canvases[0];
    let historyMap: CanvasHistoryMap = {};

    const applyCommand = (
      command: NonNullable<ReturnType<typeof buildAddNodesCommand>>,
    ) => {
      canvas = core.canvasPatch({
        projectId: project.id,
        canvasId: canvas.id,
        target: command.target,
        expectedRevision:
          command.target === "graph"
            ? canvas.graphRevision
            : canvas.layoutRevision,
        ops: command.redoOps,
      });
      historyMap = pushCanvasHistory(historyMap, canvas.id, command);
    };

    const runStep = (direction: "undo" | "redo") => {
      const command = peekCanvasHistory(historyMap, canvas.id, direction);
      assert.ok(command);
      canvas = core.canvasPatch({
        projectId: project.id,
        canvasId: canvas.id,
        target: command.target,
        expectedRevision:
          command.target === "graph"
            ? canvas.graphRevision
            : canvas.layoutRevision,
        ops: direction === "undo" ? command.undoOps : command.redoOps,
      });
      historyMap = commitCanvasHistoryStep(historyMap, canvas.id, direction);
    };

    // 1. Add asset node + note node
    const assetNode: StudioNode = {
      id: "n-asset",
      type: "asset",
      position: { x: 100, y: 120 },
      data: { title: "Concept", assetId: rev.assetId, revisionId: rev.id },
    };
    const noteNode: StudioNode = {
      id: "n-note",
      type: "note",
      position: { x: 420, y: 140 },
      data: { title: "Brief", text: "Initial text" },
    };
    applyCommand(buildAddNodesCommand([assetNode])!);
    applyCommand(buildAddNodesCommand([noteNode])!);

    // 2. Connect asset -> note
    const edge: StudioEdge = {
      id: "e-1",
      source: "n-asset",
      target: "n-note",
      kind: "reference",
    };
    applyCommand(buildConnectEdgeCommand(edge));

    // 3. Move note node (layout)
    const beforeMove = captureLayoutSnapshot(canvas);
    applyCommand(
      buildMoveNodesCommand(beforeMove, [
        { id: "n-note", position: { x: 520, y: 260 } },
      ])!,
    );

    // 4. Resize note node (layout)
    const beforeResize = captureLayoutSnapshot(canvas).find(
      (n) => n.id === "n-note",
    );
    applyCommand(
      buildResizeNodeCommand(beforeResize, "n-note", {
        width: 360,
        height: 280,
      })!,
    );

    // 5. Edit note title & text (graph)
    const currentNote = canvas.nodes.find((n) => n.id === "n-note")!;
    applyCommand(
      buildNoteEditCommand(currentNote, {
        title: "Updated Brief",
        text: "Revised text",
      })!,
    );

    // 6. Disconnect edge & delete both nodes via single remove batch
    const disconnectCmd = buildDisconnectEdgesCommand(canvas, ["e-1"]);
    assert.ok(disconnectCmd);
    // Instead test deleting both connected nodes directly so edge is restored atomically
    const removed = buildRemoveElementsCommand(canvas, ["n-asset", "n-note"]);
    assert.ok(removed.command);
    applyCommand(removed.command);
    assert.equal(canvas.nodes.length, 0);
    assert.equal(canvas.edges.length, 0);

    // Undo deletion -> restores both nodes (with custom size & moved position) AND edge atomically
    runStep("undo");
    assert.equal(canvas.nodes.length, 2);
    assert.equal(canvas.edges.length, 1);
    assert.equal(canvas.edges[0].id, "e-1");
    const restoredNote = canvas.nodes.find((n) => n.id === "n-note")!;
    assert.deepEqual(restoredNote.position, { x: 520, y: 260 });
    assert.equal(restoredNote.width, 360);
    assert.equal(restoredNote.height, 280);
    assert.equal(restoredNote.data.title, "Updated Brief");
    assert.equal(restoredNote.data.text, "Revised text");

    // Undo note edit -> restores original title & text
    runStep("undo");
    assert.equal(
      canvas.nodes.find((n) => n.id === "n-note")?.data.title,
      "Brief",
    );
    assert.equal(
      canvas.nodes.find((n) => n.id === "n-note")?.data.text,
      "Initial text",
    );

    // Undo resize -> restores default size
    runStep("undo");
    assert.equal(canvas.nodes.find((n) => n.id === "n-note")?.width, undefined);

    // Undo move -> restores original position
    runStep("undo");
    assert.deepEqual(canvas.nodes.find((n) => n.id === "n-note")?.position, {
      x: 420,
      y: 140,
    });

    // Undo connect -> removes edge
    runStep("undo");
    assert.equal(canvas.edges.length, 0);

    // Redo connect, move, resize, note edit, delete in strict forward order
    runStep("redo");
    assert.equal(canvas.edges.length, 1);
    runStep("redo");
    assert.deepEqual(canvas.nodes.find((n) => n.id === "n-note")?.position, {
      x: 520,
      y: 260,
    });
    runStep("redo");
    assert.equal(canvas.nodes.find((n) => n.id === "n-note")?.width, 360);
    runStep("redo");
    assert.equal(
      canvas.nodes.find((n) => n.id === "n-note")?.data.title,
      "Updated Brief",
    );
    runStep("redo");
    assert.equal(canvas.nodes.length, 0);
    assert.equal(canvas.edges.length, 0);

    // Simulate external client updating canvas -> 409 version conflict on stale undo
    const staleRevision = canvas.graphRevision;
    core.canvasPatch({
      projectId: project.id,
      canvasId: canvas.id,
      target: "graph",
      expectedRevision: staleRevision,
      ops: [
        {
          op: "add",
          node: {
            id: "external-note",
            type: "note",
            position: { x: 10, y: 10 },
            data: { title: "External", text: "Added by agent" },
          },
        },
      ],
    });
    const pendingUndo = peekCanvasHistory(historyMap, canvas.id, "undo")!;
    assert.throws(
      () =>
        core.canvasPatch({
          projectId: project.id,
          canvasId: canvas.id,
          target: pendingUndo.target,
          expectedRevision: staleRevision,
          ops: pendingUndo.undoOps,
        }),
      (error) => isCanvasConflictError(error),
    );
    // Stack remains intact when undo fails
    assert.equal(peekCanvasHistory(historyMap, canvas.id, "undo"), pendingUndo);
  } finally {
    rmSync(dir, { recursive: true, force: true });
  }
});
