import { test } from "node:test";
import assert from "node:assert/strict";
import { mkdtempSync, rmSync, writeFileSync } from "node:fs";
import os from "node:os";
import path from "node:path";
import { StudioCore } from "../src/server/core.js";
import { dispatch } from "../src/server/operations.js";
import {
  formatMcpToolText,
  shouldUseCompactMcpText,
} from "../src/server/mcp-format.js";
import { createStandaloneCharacterRun } from "../src/server/character-workflow.js";

const TINY_PNG = Buffer.from(
  "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAwMCAO+aM2cAAAAASUVORK5CYII=",
  "base64",
);

test("A3: 大型项目单画布投影与交接上下文响应字节降 ≥ 80%，asset_search 与 selection_context 100% 逐 ID 等价且不扫无关表", () => {
  const dir = mkdtempSync(path.join(os.tmpdir(), "studio-stage2-a3-"));
  const sqlLog: string[] = [];
  const core = new StudioCore(path.join(dir, "registry"), {
    onDbSql: (sql) => sqlLog.push(sql),
  });
  try {
    const project = core.projectManage({
      action: "create",
      name: "A3 大项目按需投影",
      root: path.join(dir, "project"),
    });

    // Populate 60 assets (some with multiple revisions & Unicode tags)
    const revIds: string[] = [];
    const assetIds: string[] = [];
    for (let i = 0; i < 60; i++) {
      const rev = core.importFiles(
        project.id,
        [
          {
            name: `asset_${i}.md`,
            bytes: Buffer.from(`# 文档 ${i}\n${"设计说明内容 ".repeat(120)}`),
          },
        ],
        { name: i % 5 === 0 ? `Boss_Ünicode_${i}` : `Prop_${i}` },
      );
      if (i % 10 === 0) {
        core.importFiles(
          project.id,
          [{ name: `asset_${i}_v2.md`, bytes: Buffer.from(`v2 ${i}`) }],
          { assetId: rev.assetId },
        );
      }
      core.assetManage({
        projectId: project.id,
        assetId: rev.assetId,
        expectedRevision: core
          .snapshot(project.id)
          .assets.find((a) => a.id === rev.assetId)!.revision,
        tags: i % 3 === 0 ? ["HeroTag", "地形"] : ["通用"],
      });
      revIds.push(rev.id);
      assetIds.push(rev.assetId);
    }
    const imgRev = core.importFiles(project.id, [
      { name: "char.png", bytes: TINY_PNG },
    ]);

    // Populate 8 canvases with nodes, plus 5 workflow runs and 12 tasks
    const canvases = [core.snapshot(project.id).canvases[0]];
    for (let c = 1; c < 8; c++) {
      canvases.push(
        core.canvasManage({
          projectId: project.id,
          action: "create",
          name: `画布_${c}`,
        }),
      );
    }
    for (let c = 0; c < canvases.length; c++) {
      const ops: Array<Record<string, unknown>> = [];
      for (let k = 0; k < 6; k++) {
        const idx = (c * 6 + k) % assetIds.length;
        ops.push({
          op: "add",
          node: {
            id: `c${c}_n${k}`,
            type: "asset",
            position: { x: k * 200, y: c * 150 },
            data: {
              title: `节点_${c}_${k}`,
              assetId: assetIds[idx],
              revisionId: revIds[idx],
            },
          },
        });
      }
      if (c === 0) {
        ops.push({
          op: "connect",
          edge: {
            id: "e_0_1",
            source: "c0_n0",
            target: "c0_n1",
            kind: "reference",
          },
        });
      }
      core.canvasPatch({
        projectId: project.id,
        canvasId: canvases[c].id,
        target: "graph",
        expectedRevision: 0,
        ops,
      });
    }
    for (let r = 0; r < 5; r++) {
      createStandaloneCharacterRun(core, {
        projectId: project.id,
        sourceImageRevisionId: imgRev.id,
        characterName: `角色_${r}`,
      });
    }
    for (let t = 0; t < 12; t++) {
      core.generationCreate({
        projectId: project.id,
        canvasId: canvases[1].id,
        expectedRevision: t + 1,
        kind: "image",
        name: `任务_${t}`,
        prompt: "详细生成提示词 ".repeat(40),
        inputNodeIds: ["c1_n0"],
        idempotencyKey: `a3-task-${t}`,
        position: { x: 100 + t * 50, y: 400 },
        settings: {},
      });
    }

    // 1. Byte reduction measurement: full snapshot vs single-canvas projection & selection_context
    type TestAsset = {
      id: string;
      name: string;
      tags: string[];
      archived?: boolean;
      revisions: unknown[];
      versionCount?: number;
      [key: string]: unknown;
    };
    const fullSnapshot = dispatch(core, "project_open", {
      projectId: project.id,
    }) as { assets: TestAsset[] };
    const fullBytes = Buffer.byteLength(JSON.stringify(fullSnapshot), "utf8");

    const canvasProjection = dispatch(core, "project_open", {
      projectId: project.id,
      sections: ["header", "canvas"],
      canvasId: canvases[0].id,
    }) as {
      canvases: Array<{ id: string }>;
      canvasHeaders: unknown[];
      counts: { runs: number };
    };
    const projBytes = Buffer.byteLength(
      JSON.stringify(canvasProjection),
      "utf8",
    );
    const projReduction = 1 - projBytes / fullBytes;
    assert.ok(
      projReduction >= 0.8,
      `expected >=80% reduction for single-canvas projection, got ${(projReduction * 100).toFixed(1)}% (${projBytes} vs ${fullBytes})`,
    );
    assert.equal(canvasProjection.canvases.length, 1);
    assert.equal(canvasProjection.canvases[0].id, canvases[0].id);
    assert.equal(canvasProjection.canvasHeaders.length, 8);
    assert.equal(canvasProjection.counts.runs, 5);

    const taskSummary = dispatch(core, "project_open", {
      projectId: project.id,
      sections: ["tasks"],
      taskSummaryOnly: true,
    }) as { tasks: Array<{ inputSnapshot?: unknown }> };
    assert.equal(taskSummary.tasks.length, 12);
    assert.equal(taskSummary.tasks[0].inputSnapshot, undefined);

    // 2. asset_search: 100% parity with full snapshot + ZERO scans of canvases/runs/tasks
    sqlLog.length = 0;
    const searchRes = dispatch(core, "asset_search", {
      projectId: project.id,
      query: "ünicode",
      cursor: 0,
      limit: 5,
    }) as { assets: TestAsset[]; cursor: number | null; total: number };
    const refList = fullSnapshot.assets.filter(
      (x) =>
        !x.archived &&
        `${x.name} ${x.tags.join(" ")}`.toLowerCase().includes("ünicode"),
    );
    const expectedSearch = {
      assets: refList.slice(0, 5).map(({ revisions, ...x }) => ({
        ...x,
        versionCount: revisions.length,
      })),
      cursor: 5 < refList.length ? 5 : null,
      total: refList.length,
    };
    assert.deepEqual(searchRes, expectedSearch);
    assert.ok(
      !sqlLog.some(
        (s) =>
          s.includes("FROM canvases") ||
          s.includes("FROM runs") ||
          s.includes("FROM tasks"),
      ),
      "asset_search must not scan canvases, runs, or tasks",
    );

    // Tag substring search parity
    const tagSearch = dispatch(core, "asset_search", {
      projectId: project.id,
      query: "herotag",
      cursor: 2,
      limit: 6,
    }) as { assets: TestAsset[]; total: number };
    const refTagList = fullSnapshot.assets.filter(
      (x) =>
        !x.archived &&
        `${x.name} ${x.tags.join(" ")}`.toLowerCase().includes("herotag"),
    );
    assert.deepEqual(
      tagSearch.assets.map((a) => [a.id, a.versionCount]),
      refTagList.slice(2, 8).map((a) => [a.id, a.revisions.length]),
    );
    assert.equal(tagSearch.total, refTagList.length);

    // 3. selection_context: >=80% smaller than full snapshot, zero full-table scans, 100% ID parity, handles mutated file
    sqlLog.length = 0;
    type SelectionContextResult = {
      inputSnapshot: {
        revisionIds: string[];
        items: Array<{ files: Array<{ sha256: string }> }>;
      };
      revisions: Array<{
        id: string;
        files: Array<{ relativePath: string; sha256: string }>;
      }>;
    };
    const ctx = dispatch(core, "selection_context", {
      projectId: project.id,
      canvasId: canvases[0].id,
      nodeIds: ["c0_n1"],
    }) as SelectionContextResult;
    const ctxBytes = Buffer.byteLength(JSON.stringify(ctx), "utf8");
    const ctxReduction = 1 - ctxBytes / fullBytes;
    assert.ok(
      ctxReduction >= 0.8,
      `expected >=80% reduction for selection_context, got ${(ctxReduction * 100).toFixed(1)}% (${ctxBytes} vs ${fullBytes})`,
    );
    assert.deepEqual(ctx.inputSnapshot.revisionIds, [revIds[0], revIds[1]]);
    assert.deepEqual(
      ctx.revisions.map((r) => r.id),
      [revIds[0], revIds[1]],
    );
    assert.ok(
      !sqlLog.some(
        (s) =>
          s === "SELECT data FROM canvases" || s === "SELECT data FROM runs",
      ),
      "selection_context must not load all canvases or runs",
    );

    // Mutate one referenced file on disk -> context freezes & refreshes ONLY affected revision
    const targetRevFile = path.join(
      project.root,
      ctx.revisions[0].files[0].relativePath,
    );
    writeFileSync(targetRevFile, "# 更新后的文档内容\n");
    const ctxAfterEdit = dispatch(core, "selection_context", {
      projectId: project.id,
      canvasId: canvases[0].id,
      nodeIds: ["c0_n1"],
    }) as SelectionContextResult;
    assert.notEqual(
      ctxAfterEdit.revisions[0].files[0].sha256,
      ctx.revisions[0].files[0].sha256,
    );
    assert.equal(
      ctxAfterEdit.revisions[0].files[0].sha256,
      ctxAfterEdit.inputSnapshot.items[0].files[0].sha256,
    );

    // 4. MCP compact text negotiation vs legacy default
    assert.equal(shouldUseCompactMcpText({}), false);
    assert.equal(shouldUseCompactMcpText({ args: { compact: true } }), true);
    assert.equal(
      shouldUseCompactMcpText({
        clientCapabilities: { experimental: { compactText: true } },
      }),
      true,
    );
    const fullText = formatMcpToolText("project_open", fullSnapshot, false);
    const compactText = formatMcpToolText("project_open", fullSnapshot, true);
    assert.equal(fullText, JSON.stringify(fullSnapshot));
    assert.ok(
      compactText.length < fullText.length * 0.05,
      `compact text should be tiny summary (${compactText.length} vs ${fullText.length})`,
    );
    const parsedCompact = JSON.parse(compactText);
    assert.equal(parsedCompact.projectId, project.id);
    assert.equal(parsedCompact.counts.assets, fullSnapshot.assets.length);
  } finally {
    core.close();
    rmSync(dir, { recursive: true, force: true });
  }
});
