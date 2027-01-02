import test from "node:test";
import assert from "node:assert/strict";
import { cpSync, existsSync, mkdtempSync, rmSync } from "node:fs";
import os from "node:os";
import path from "node:path";
import { StudioCore, StudioError } from "../src/server/core.js";
import {
  applyStarterTemplateToCanvas,
  createProjectFromStarterTemplate,
  getStarterTemplatePreview,
  listStarterTemplates,
} from "../src/server/starter-templates.js";
import { uiRequest } from "../src/server/ui.js";
import { dispatch } from "../src/server/operations.js";

function withTempCore(fn: (core: StudioCore, dir: string) => Promise<void> | void) {
  const dir = mkdtempSync(path.join(os.tmpdir(), "studio-starter-templates-"));
  const core = new StudioCore(path.join(dir, "studio-home"));
  return Promise.resolve()
    .then(() => fn(core, dir))
    .finally(async () => {
      await core.close();
      rmSync(dir, { recursive: true, force: true });
    });
}

test("listStarterTemplates returns >= 3 bilingual templates with valid sample previews", () => {
  const templates = listStarterTemplates();
  assert.ok(templates.length >= 3, "Expected at least 3 built-in templates");
  const ids = templates.map((t) => t.id);
  assert.ok(ids.includes("star-maker-demo"));
  assert.ok(ids.includes("character-quickstart"));
  assert.ok(ids.includes("scene-mood-planning"));

  for (const tpl of templates) {
    assert.ok(tpl.titles.en.trim().length > 0);
    assert.ok(tpl.titles["zh-CN"].trim().length > 0);
    assert.ok(tpl.descriptions.en.trim().length > 0);
    assert.ok(tpl.descriptions["zh-CN"].trim().length > 0);
    assert.ok(tpl.canvasCount >= 1);
    assert.ok(tpl.nodeCount >= 1);
    assert.ok(tpl.canvasNodeCount >= 1);
    assert.equal(tpl.previewUrl, `/api/templates/${tpl.id}/preview`);
    const preview = getStarterTemplatePreview(tpl.id);
    assert.equal(preview.mime, "image/png");
    assert.ok(existsSync(preview.filePath));
  }

  const inlined = listStarterTemplates({ inlinePreview: true });
  for (const tpl of inlined) {
    assert.ok(
      tpl.previewUrl.startsWith("data:image/png;base64,"),
      `Expected inline data URL for ${tpl.id}`,
    );
  }
});

test("createProjectFromStarterTemplate creates star-maker-demo in zh-CN and en with expected canvases, nodes, edges, and cover", async () => {
  await withTempCore((core) => {
    const zh = createProjectFromStarterTemplate(core, {
      templateId: "star-maker-demo",
      locale: "zh-CN",
    });
    assert.equal(zh.project.name, "星铸者 · 示例");
    assert.equal(zh.project.engine, "godot");
    assert.ok(zh.project.cover, "Expected project cover to be set");
    assert.equal(zh.snapshot.canvases.length, 2);
    assert.deepEqual(
      zh.snapshot.canvases.map((c) => c.name),
      ["角色探索", "场景规划"],
    );
    const c1 = zh.snapshot.canvases[0];
    assert.ok(c1.nodes.some((n) => n.type === "asset"));
    assert.ok(c1.nodes.some((n) => n.type === "note" && n.data.title === "制作方向"));
    assert.ok(c1.nodes.some((n) => n.type === "workflow"));
    assert.ok(c1.edges.some((e) => e.id === "e_ref"));
    assert.ok(c1.edges.length >= 2);
    assert.equal(zh.snapshot.canvases[1].nodes.length, 2);

    const en = createProjectFromStarterTemplate(core, {
      templateId: "star-maker-demo",
      locale: "en",
    });
    assert.equal(en.project.name, "Starforger · Demo");
    assert.deepEqual(
      en.snapshot.canvases.map((c) => c.name),
      ["Character Exploration", "Scene Planning"],
    );
    assert.ok(
      en.snapshot.canvases[0].nodes.some(
        (n) => n.type === "note" && n.data.title === "Production Direction",
      ),
    );
  });
});

test("repeated template project creation without root allocates unique suffixed directories without overwriting", async () => {
  await withTempCore((core) => {
    const first = createProjectFromStarterTemplate(core, {
      templateId: "character-quickstart",
      locale: "zh-CN",
    });
    const second = createProjectFromStarterTemplate(core, {
      templateId: "character-quickstart",
      locale: "zh-CN",
    });
    const third = createProjectFromStarterTemplate(core, {
      templateId: "character-quickstart",
      locale: "zh-CN",
    });

    assert.notEqual(first.project.id, second.project.id);
    assert.notEqual(second.project.id, third.project.id);
    assert.notEqual(first.project.root, second.project.root);
    assert.notEqual(second.project.root, third.project.root);
    assert.match(path.basename(second.project.root), /-2$/);
    assert.match(path.basename(third.project.root), /-3$/);

    // Original project data remains intact
    const firstSnap = core.snapshot(first.project.id);
    assert.equal(firstSnap.canvases[0].nodes.length, 5);
    assert.ok(
      firstSnap.assets.some((a) => a.kind === "model"),
      "character-quickstart should import preview-mesh.glb",
    );

    // Attempting to overwrite an already-registered custom root rejects with 409
    assert.throws(
      () =>
        createProjectFromStarterTemplate(core, {
          templateId: "scene-mood-planning",
          root: first.project.root,
          locale: "zh-CN",
        }),
      (err: unknown) =>
        err instanceof StudioError &&
        err.status === 409 &&
        err.code === "PROJECT_ROOT_ALREADY_REGISTERED",
    );
  });
});

test("applyStarterTemplateToCanvas populates empty canvas and enforces expectedRevision & non-empty guard", async () => {
  await withTempCore((core, dir) => {
    const project = core.projectManage({
      action: "create",
      name: "Blank Project",
      root: path.join(dir, "blank-proj"),
      engine: "unity",
    });
    const initialSnap = core.snapshot(project.id);
    const canvas = initialSnap.canvases[0];
    assert.equal(canvas.nodes.length, 0);

    // Wrong expectedRevision fails with 409
    assert.throws(
      () =>
        applyStarterTemplateToCanvas(core, {
          projectId: project.id,
          canvasId: canvas.id,
          templateId: "scene-mood-planning",
          expectedRevision: 99,
          locale: "en",
        }),
      (err: unknown) => err instanceof StudioError && err.status === 409,
    );

    // Valid apply populates canvas
    const applied = applyStarterTemplateToCanvas(core, {
      projectId: project.id,
      canvasId: canvas.id,
      templateId: "scene-mood-planning",
      expectedRevision: canvas.graphRevision,
      locale: "en",
    });
    assert.equal(applied.canvas.nodes.length, 4);
    assert.equal(applied.canvas.edges.length, 2);
    assert.ok(
      applied.canvas.nodes.some(
        (n) => n.type === "note" && n.data.title === "Atmosphere & Lighting",
      ),
    );

    // Applying again to a now non-empty canvas rejects with 409 CANVAS_NOT_EMPTY
    assert.throws(
      () =>
        applyStarterTemplateToCanvas(core, {
          projectId: project.id,
          canvasId: canvas.id,
          templateId: "character-quickstart",
          expectedRevision: applied.canvas.graphRevision,
          locale: "en",
        }),
      (err: unknown) =>
        err instanceof StudioError &&
        err.status === 409 &&
        err.code === "CANVAS_NOT_EMPTY",
    );
  });
});

test("starter templates work from a packaged/synced runtime root containing samples/", async () => {
  await withTempCore((core, dir) => {
    const fakeRuntime = path.join(dir, "packaged-runtime");
    cpSync(path.resolve("samples"), path.join(fakeRuntime, "samples"), {
      recursive: true,
    });

    const list = listStarterTemplates({
      runtimeRoot: fakeRuntime,
      inlinePreview: true,
    });
    assert.ok(list.length >= 3);
    assert.ok(list[0].previewUrl.startsWith("data:image/png;base64,"));

    const created = createProjectFromStarterTemplate(
      core,
      { templateId: "star-maker-demo", locale: "zh-CN" },
      { runtimeRoot: fakeRuntime },
    );
    assert.equal(created.snapshot.canvases.length, 2);
    assert.equal(created.snapshot.canvases[0].nodes.length, 4);
  });
});

test("uiRequest and project_manage dispatch support starter templates", async () => {
  await withTempCore(async (core) => {
    const listed = (await uiRequest(core, {
      path: "/api/templates",
      method: "GET",
    })) as { templates: Array<{ id: string; previewUrl: string }> };
    assert.ok(listed.templates.length >= 3);
    assert.ok(listed.templates[0].previewUrl.startsWith("data:image/png;base64,"));

    const created = (await uiRequest(core, {
      path: "/api/projects/from-template",
      method: "POST",
      body: { templateId: "scene-mood-planning", locale: "en" },
    })) as { project: { id: string; name: string } };
    assert.equal(created.project.name, "Scene Mood Planning");

    const blankCanvas = core.canvasManage({
      projectId: created.project.id,
      action: "create",
      name: "Blank Canvas",
    });
    const applied = (await uiRequest(core, {
      path: `/api/projects/${created.project.id}/canvases/${blankCanvas.id}/apply-template`,
      method: "POST",
      body: {
        templateId: "character-quickstart",
        expectedRevision: blankCanvas.graphRevision,
        locale: "en",
      },
    })) as { canvas: { nodes: unknown[] } };
    assert.equal(applied.canvas.nodes.length, 5);

    const viaTool = (await dispatch(core, "project_manage", {
      action: "create_from_template",
      templateId: "star-maker-demo",
      locale: "zh-CN",
    })) as { id: string; name: string };
    assert.equal(viaTool.name, "星铸者 · 示例");
  });
});
