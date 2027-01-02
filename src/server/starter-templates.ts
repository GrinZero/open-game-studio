import { existsSync, readFileSync, realpathSync, statSync } from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { z } from "zod";
import type {
  AssetRevision,
  Canvas,
  Engine,
  LocalizedText,
  Project,
  ProjectSnapshot,
  StarterTemplateLocale,
  StarterTemplateSummary,
} from "../shared/types.js";
import { safeDir, StudioCore, StudioError, within } from "./core.js";

const DEFAULT_RUNTIME_ROOT = path.resolve(
  path.dirname(fileURLToPath(import.meta.url)),
  "../..",
);

type SampleAssetKey = "reference" | "moodboard" | "brief" | "mesh";

interface SampleAssetSpec {
  key: SampleAssetKey;
  fileName: string;
  name: LocalizedText;
  sourceRef: LocalizedText;
}

interface TemplateNodeAssetSpec {
  kind: "asset";
  id: string;
  assetKey: SampleAssetKey;
  position: { x: number; y: number };
}

interface TemplateNodeNoteSpec {
  kind: "note";
  id: string;
  position: { x: number; y: number };
  title: LocalizedText;
  text: LocalizedText;
}

interface TemplateWorkflowSpec {
  kind: "instantiate";
  inputAssetKeys: SampleAssetKey[];
  position: { x: number; y: number };
}

interface TemplateEdgeSpec {
  id: string;
  source: string;
  target: string;
}

interface TemplateCanvasBlueprint {
  name: LocalizedText;
  nodes: Array<TemplateNodeAssetSpec | TemplateNodeNoteSpec>;
  edges: TemplateEdgeSpec[];
  workflows: TemplateWorkflowSpec[];
}

interface StarterTemplateDefinition {
  id: string;
  slug: string;
  titles: LocalizedText;
  descriptions: LocalizedText;
  tags: LocalizedText;
  defaultNames: LocalizedText;
  defaultCollection: LocalizedText;
  defaultEngine: Engine;
  previewFile: string;
  coverAssetKey: SampleAssetKey;
  assets: SampleAssetSpec[];
  canvases: TemplateCanvasBlueprint[];
}

const SAMPLE_ASSETS: Record<SampleAssetKey, SampleAssetSpec> = {
  reference: {
    key: "reference",
    fileName: "reference.png",
    name: {
      en: "Ranger · Silhouette Exploration",
      "zh-CN": "巡林者 · 造型探索",
    },
    sourceRef: {
      en: "Built-in starter illustration · Non-production sample",
      "zh-CN": "工作台原创示例插画 · 非生产资产",
    },
  },
  moodboard: {
    key: "moodboard",
    fileName: "moodboard.png",
    name: {
      en: "Forest Ruins · Mood Reference",
      "zh-CN": "森林遗迹 · 氛围参考",
    },
    sourceRef: {
      en: "Built-in starter illustration",
      "zh-CN": "工作台原创示例插画",
    },
  },
  brief: {
    key: "brief",
    fileName: "brief.md",
    name: {
      en: "Ranger · Character Brief",
      "zh-CN": "巡林者 · 角色目标",
    },
    sourceRef: {
      en: "Starter design document",
      "zh-CN": "示例设计文档",
    },
  },
  mesh: {
    key: "mesh",
    fileName: "preview-mesh.glb",
    name: {
      en: "Ranger · Base 3D Preview",
      "zh-CN": "巡林者 · 基础白模预览",
    },
    sourceRef: {
      en: "Built-in starter 3D preview mesh",
      "zh-CN": "工作台原创示例 3D 预览模型",
    },
  },
};

const STARTER_TEMPLATES: StarterTemplateDefinition[] = [
  {
    id: "star-maker-demo",
    slug: "star-maker",
    titles: {
      en: "Starforger · Full Demo",
      "zh-CN": "星铸者 · 示例",
    },
    descriptions: {
      en: "Multi-canvas showcase with character exploration, pre-wired production notes, workflow node, and scene planning.",
      "zh-CN":
        "包含「角色探索」与「场景规划」双画布、示例素材、制作便签、参考连线与角色工作流的完整演示。",
    },
    tags: {
      en: "Multi-canvas",
      "zh-CN": "双画布完整演示",
    },
    defaultNames: {
      en: "Starforger · Demo",
      "zh-CN": "星铸者 · 示例",
    },
    defaultCollection: {
      en: "Starter Experiments",
      "zh-CN": "创作实验",
    },
    defaultEngine: "godot",
    previewFile: "reference.png",
    coverAssetKey: "reference",
    assets: [
      SAMPLE_ASSETS.reference,
      SAMPLE_ASSETS.moodboard,
      SAMPLE_ASSETS.brief,
    ],
    canvases: [
      {
        name: {
          en: "Character Exploration",
          "zh-CN": "角色探索",
        },
        nodes: [
          {
            kind: "asset",
            id: "n_reference",
            assetKey: "reference",
            position: { x: 65, y: 70 },
          },
          {
            kind: "asset",
            id: "n_brief",
            assetKey: "brief",
            position: { x: 65, y: 365 },
          },
          {
            kind: "note",
            id: "n_note",
            position: { x: 350, y: 75 },
            title: {
              en: "Production Direction",
              "zh-CN": "制作方向",
            },
            text: {
              en: "RANGER\n\nKeep the hood, short cloak, and waist lantern.\nPrioritize silhouette readability with restrained materials.\n\nNext step: confirm target brief, then build multi-view turnarounds.",
              "zh-CN":
                "巡林者 / RANGER\n\n保留兜帽、短披风与灯笼。\n轮廓优先，材质保持克制。\n\n下一步：确认目标，再制作多视图。",
            },
          },
        ],
        edges: [
          {
            id: "e_ref",
            source: "n_reference",
            target: "n_note",
          },
        ],
        workflows: [
          {
            kind: "instantiate",
            inputAssetKeys: ["reference"],
            position: { x: 635, y: 75 },
          },
        ],
      },
      {
        name: {
          en: "Scene Planning",
          "zh-CN": "场景规划",
        },
        nodes: [
          {
            kind: "asset",
            id: "n_mood",
            assetKey: "moodboard",
            position: { x: 80, y: 90 },
          },
          {
            kind: "asset",
            id: "n_ranger_shared",
            assetKey: "reference",
            position: { x: 370, y: 100 },
          },
        ],
        edges: [],
        workflows: [],
      },
    ],
  },
  {
    id: "character-quickstart",
    slug: "character-quickstart",
    titles: {
      en: "Character Production Quickstart",
      "zh-CN": "角色制作快速起步",
    },
    descriptions: {
      en: "Single-canvas character pipeline with concept art, design brief, 3D base mesh preview, notes, and a ready workflow node.",
      "zh-CN":
        "单画布角色制作流水线，预置角色参考图、设计文档、3D 白模预览、制作便签与角色工作流节点。",
    },
    tags: {
      en: "Character Pipeline",
      "zh-CN": "角色流水线",
    },
    defaultNames: {
      en: "Character Quickstart",
      "zh-CN": "角色制作快速起步",
    },
    defaultCollection: {
      en: "Starter Experiments",
      "zh-CN": "创作实验",
    },
    defaultEngine: "godot",
    previewFile: "reference.png",
    coverAssetKey: "reference",
    assets: [SAMPLE_ASSETS.reference, SAMPLE_ASSETS.brief, SAMPLE_ASSETS.mesh],
    canvases: [
      {
        name: {
          en: "Character Pipeline",
          "zh-CN": "角色制作",
        },
        nodes: [
          {
            kind: "asset",
            id: "n_char_ref",
            assetKey: "reference",
            position: { x: 60, y: 70 },
          },
          {
            kind: "asset",
            id: "n_char_brief",
            assetKey: "brief",
            position: { x: 60, y: 360 },
          },
          {
            kind: "asset",
            id: "n_char_mesh",
            assetKey: "mesh",
            position: { x: 350, y: 360 },
          },
          {
            kind: "note",
            id: "n_char_note",
            position: { x: 350, y: 70 },
            title: {
              en: "Pipeline Checklist",
              "zh-CN": "角色制作清单",
            },
            text: {
              en: "1. Verify silhouette and proportions from the reference art.\n2. Check polycount & rig constraints in the brief.\n3. Review the 3D preview mesh and launch the character workflow.",
              "zh-CN":
                "1. 对照参考图确认角色轮廓与比例。\n2. 在设计文档中核对网格与骨骼约束。\n3. 预览 3D 白模并启动右侧角色制作工作流。",
            },
          },
        ],
        edges: [
          {
            id: "e_char_ref_note",
            source: "n_char_ref",
            target: "n_char_note",
          },
          {
            id: "e_char_brief_note",
            source: "n_char_brief",
            target: "n_char_note",
          },
        ],
        workflows: [
          {
            kind: "instantiate",
            inputAssetKeys: ["reference"],
            position: { x: 640, y: 70 },
          },
        ],
      },
    ],
  },
  {
    id: "scene-mood-planning",
    slug: "scene-mood-planning",
    titles: {
      en: "Scene & Mood Planning",
      "zh-CN": "场景氛围规划",
    },
    descriptions: {
      en: "Moodboard-first layout connecting environment lighting references, character scale reference, and art direction notes.",
      "zh-CN":
        "以氛围板为核心的场景规划画布，串联环境光照参考、角色比例对照与美术方向便签。",
    },
    tags: {
      en: "Environment & Mood",
      "zh-CN": "场景氛围",
    },
    defaultNames: {
      en: "Scene Mood Planning",
      "zh-CN": "场景氛围规划",
    },
    defaultCollection: {
      en: "Starter Experiments",
      "zh-CN": "创作实验",
    },
    defaultEngine: "unity",
    previewFile: "moodboard.png",
    coverAssetKey: "moodboard",
    assets: [
      SAMPLE_ASSETS.moodboard,
      SAMPLE_ASSETS.reference,
      SAMPLE_ASSETS.brief,
    ],
    canvases: [
      {
        name: {
          en: "Scene Planning",
          "zh-CN": "场景规划",
        },
        nodes: [
          {
            kind: "asset",
            id: "n_scene_mood",
            assetKey: "moodboard",
            position: { x: 65, y: 70 },
          },
          {
            kind: "asset",
            id: "n_scene_char",
            assetKey: "reference",
            position: { x: 65, y: 365 },
          },
          {
            kind: "asset",
            id: "n_scene_brief",
            assetKey: "brief",
            position: { x: 360, y: 365 },
          },
          {
            kind: "note",
            id: "n_scene_note",
            position: { x: 360, y: 70 },
            title: {
              en: "Atmosphere & Lighting",
              "zh-CN": "氛围与光照规划",
            },
            text: {
              en: "PALETTE: Deep teal shadows, mossy gray-green stone, warm lantern gold.\n\nFocus on foreground/midground depth separation so the ranger silhouette reads cleanly against the ruins.",
              "zh-CN":
                "主色调：深青暗部、灰绿苔藓遗迹与暖金灯笼光。\n\n重点拉开前景与中景层次，确保巡林者轮廓在森林遗迹背景中清晰可辨。",
            },
          },
        ],
        edges: [
          {
            id: "e_scene_mood_note",
            source: "n_scene_mood",
            target: "n_scene_note",
          },
          {
            id: "e_scene_char_note",
            source: "n_scene_char",
            target: "n_scene_note",
          },
        ],
        workflows: [],
      },
    ],
  },
];

const localeSchema = z.enum(["en", "zh-CN"]).default("zh-CN");
const engineSchema = z.enum(["godot", "unity", "unreal", "other"]);

export function resolveSamplesDir(runtimeRoot = DEFAULT_RUNTIME_ROOT): string {
  const root = path.resolve(runtimeRoot);
  const samplesDir = path.join(root, "samples");
  if (!existsSync(samplesDir) || !statSync(samplesDir).isDirectory()) {
    throw new StudioError(
      500,
      `内置示例素材目录缺失：${samplesDir}`,
      "STARTER_SAMPLES_MISSING",
    );
  }
  return within(root, samplesDir);
}

function readSampleBytes(
  fileName: string,
  runtimeRoot = DEFAULT_RUNTIME_ROOT,
): Buffer {
  const samplesDir = resolveSamplesDir(runtimeRoot);
  const candidate = path.join(samplesDir, fileName);
  if (!existsSync(candidate)) {
    throw new StudioError(
      500,
      `内置示例素材缺失：${fileName}`,
      "STARTER_SAMPLE_MISSING",
    );
  }
  const safePath = within(samplesDir, candidate);
  return readFileSync(safePath);
}

function findTemplate(templateId: string): StarterTemplateDefinition {
  const tpl = STARTER_TEMPLATES.find((item) => item.id === templateId);
  if (!tpl) {
    throw new StudioError(
      404,
      `未找到内置模板：${templateId}`,
      "STARTER_TEMPLATE_NOT_FOUND",
    );
  }
  return tpl;
}

function countCanvasNodes(blueprint: TemplateCanvasBlueprint): number {
  return blueprint.nodes.length + blueprint.workflows.length;
}

export function listStarterTemplates(options?: {
  runtimeRoot?: string;
  inlinePreview?: boolean;
}): StarterTemplateSummary[] {
  const runtimeRoot = options?.runtimeRoot ?? DEFAULT_RUNTIME_ROOT;
  return STARTER_TEMPLATES.map((tpl) => {
    const nodeCount = tpl.canvases.reduce(
      (sum, canvas) => sum + countCanvasNodes(canvas),
      0,
    );
    const canvasNodeCount = countCanvasNodes(tpl.canvases[0]);
    let previewUrl = `/api/templates/${tpl.id}/preview`;
    if (options?.inlinePreview) {
      try {
        const bytes = readSampleBytes(tpl.previewFile, runtimeRoot);
        previewUrl = `data:image/png;base64,${bytes.toString("base64")}`;
      } catch {
        // Fall back to HTTP preview URL if sample file cannot be inlined.
      }
    }
    return {
      id: tpl.id,
      titles: tpl.titles,
      descriptions: tpl.descriptions,
      tags: tpl.tags,
      defaultNames: tpl.defaultNames,
      defaultCollection: tpl.defaultCollection,
      defaultEngine: tpl.defaultEngine,
      canvasCount: tpl.canvases.length,
      nodeCount,
      canvasNodeCount,
      previewFile: tpl.previewFile,
      previewUrl,
    };
  });
}

export function getStarterTemplatePreview(
  templateId: string,
  runtimeRoot = DEFAULT_RUNTIME_ROOT,
): { filePath: string; mime: string } {
  const tpl = findTemplate(templateId);
  const samplesDir = resolveSamplesDir(runtimeRoot);
  const candidate = path.join(samplesDir, tpl.previewFile);
  if (!existsSync(candidate)) {
    throw new StudioError(
      404,
      `模板预览图缺失：${tpl.previewFile}`,
      "STARTER_PREVIEW_MISSING",
    );
  }
  return {
    filePath: within(samplesDir, candidate),
    mime: "image/png",
  };
}

function slugifyFolderName(raw: string, fallback: string): string {
  const cleaned = raw
    .trim()
    .toLowerCase()
    .replace(/[^a-z0-9\u4e00-\u9fa5_-]+/g, "-")
    .replace(/-+/g, "-")
    .replace(/^-|-$/g, "");
  return cleaned || fallback;
}

export function resolveUniqueStarterProjectRoot(
  core: StudioCore,
  templateId: string,
  customName?: string,
): string {
  const tpl = findTemplate(templateId);
  const starterBase = safeDir(
    core.configDir,
    path.join(core.configDir, "starter-projects"),
  );
  const baseSlug = slugifyFolderName(customName || tpl.slug, tpl.slug);
  const existingRoots = new Set(core.listProjects().map((p) => p.root));

  for (let suffix = 1; suffix <= 10000; suffix++) {
    const folderName = suffix === 1 ? baseSlug : `${baseSlug}-${suffix}`;
    const candidate = path.join(starterBase, folderName);
    if (existsSync(candidate)) continue;
    const resolvedCandidate = path.resolve(candidate);
    if (existingRoots.has(resolvedCandidate)) continue;
    return safeDir(starterBase, resolvedCandidate);
  }
  throw new StudioError(
    500,
    "无法分配唯一的默认模板目录",
    "STARTER_ROOT_EXHAUSTED",
  );
}

function buildCanvasPatchOps(
  blueprint: TemplateCanvasBlueprint,
  imported: Map<SampleAssetKey, AssetRevision>,
  locale: StarterTemplateLocale,
  assetLookup: Map<SampleAssetKey, SampleAssetSpec>,
): unknown[] {
  const ops: unknown[] = [];
  for (const node of blueprint.nodes) {
    if (node.kind === "asset") {
      const rev = imported.get(node.assetKey);
      const spec = assetLookup.get(node.assetKey);
      if (!rev || !spec) {
        throw new StudioError(500, `缺少模板素材：${node.assetKey}`);
      }
      ops.push({
        op: "add",
        node: {
          id: node.id,
          type: "asset",
          position: node.position,
          data: {
            title: spec.name[locale],
            assetId: rev.assetId,
            revisionId: rev.id,
          },
        },
      });
    } else {
      ops.push({
        op: "add",
        node: {
          id: node.id,
          type: "note",
          position: node.position,
          data: {
            title: node.title[locale],
            text: node.text[locale],
          },
        },
      });
    }
  }
  for (const edge of blueprint.edges) {
    ops.push({
      op: "connect",
      edge: {
        id: edge.id,
        source: edge.source,
        target: edge.target,
        kind: "reference",
      },
    });
  }
  for (const wf of blueprint.workflows) {
    const inputRevisionIds = wf.inputAssetKeys.map((key) => {
      const rev = imported.get(key);
      if (!rev) throw new StudioError(500, `缺少工作流输入素材：${key}`);
      return rev.id;
    });
    ops.push({
      op: "instantiate",
      inputRevisionIds,
      position: wf.position,
    });
  }
  return ops;
}

const createFromTemplateSchema = z.object({
  templateId: z.string().min(1).max(100),
  name: z.string().trim().min(1).max(120).optional(),
  root: z.string().trim().min(1).max(4096).optional(),
  engine: engineSchema.optional(),
  collection: z.string().max(120).optional(),
  locale: localeSchema.optional(),
});

export function createProjectFromStarterTemplate(
  core: StudioCore,
  input: unknown,
  options?: { runtimeRoot?: string },
): { project: Project; snapshot: ProjectSnapshot; templateId: string } {
  const parsed = createFromTemplateSchema.parse(input);
  const locale: StarterTemplateLocale = parsed.locale ?? "zh-CN";
  const tpl = findTemplate(parsed.templateId);
  const runtimeRoot = options?.runtimeRoot ?? DEFAULT_RUNTIME_ROOT;

  let targetRoot: string;
  if (parsed.root) {
    if (!path.isAbsolute(parsed.root)) {
      throw new StudioError(400, "请提供项目的绝对目录");
    }
    if (existsSync(parsed.root)) {
      if (!statSync(parsed.root).isDirectory()) {
        throw new StudioError(409, "项目路径已被文件占用，请选择文件夹");
      }
      const resolvedExisting = realpathSync(parsed.root);
      if (core.listProjects().some((p) => p.root === resolvedExisting)) {
        throw new StudioError(
          409,
          locale === "en"
            ? "This folder is already registered as an existing project. Choose another folder or leave empty for an automatic path."
            : "该目录已登记为现有项目，请选择其他目录或留空自动生成。",
          "PROJECT_ROOT_ALREADY_REGISTERED",
        );
      }
    }
    targetRoot = parsed.root;
  } else {
    targetRoot = resolveUniqueStarterProjectRoot(core, tpl.id, parsed.name);
  }

  const projectName = parsed.name || tpl.defaultNames[locale];
  const projectEngine: Engine = parsed.engine || tpl.defaultEngine;
  const projectCollection =
    parsed.collection !== undefined
      ? parsed.collection
      : tpl.defaultCollection[locale];

  const project = core.projectManage({
    action: "create",
    name: projectName,
    root: targetRoot,
    engine: projectEngine,
    collection: projectCollection,
  });

  const imported = new Map<SampleAssetKey, AssetRevision>();
  const assetLookup = new Map<SampleAssetKey, SampleAssetSpec>();
  for (const spec of tpl.assets) {
    assetLookup.set(spec.key, spec);
    const bytes = readSampleBytes(spec.fileName, runtimeRoot);
    const revision = core.importFiles(
      project.id,
      [{ name: spec.fileName, bytes }],
      {
        name: spec.name[locale],
        sourceRef: spec.sourceRef[locale],
      },
    );
    imported.set(spec.key, revision);
  }

  const coverRev = imported.get(tpl.coverAssetKey);
  if (coverRev) {
    core.projectManage({
      action: "update",
      projectId: project.id,
      cover: { revisionId: coverRev.id, fileIndex: 0 },
    });
  }

  const initialSnapshot = core.snapshot(project.id);
  const firstCanvas = initialSnapshot.canvases[0];
  if (!firstCanvas) {
    throw new StudioError(500, "项目缺少默认画布");
  }

  for (let i = 0; i < tpl.canvases.length; i++) {
    const blueprint = tpl.canvases[i];
    const desiredName = blueprint.name[locale];
    let targetCanvas: Canvas;
    if (i === 0) {
      targetCanvas =
        firstCanvas.name === desiredName
          ? firstCanvas
          : core.canvasManage({
              projectId: project.id,
              action: "update",
              canvasId: firstCanvas.id,
              name: desiredName,
              expectedRevision: firstCanvas.graphRevision,
            });
    } else {
      targetCanvas = core.canvasManage({
        projectId: project.id,
        action: "create",
        name: desiredName,
      });
    }
    const ops = buildCanvasPatchOps(blueprint, imported, locale, assetLookup);
    if (ops.length > 0) {
      core.canvasPatch({
        projectId: project.id,
        canvasId: targetCanvas.id,
        target: "graph",
        expectedRevision: targetCanvas.graphRevision,
        ops,
      });
    }
  }

  const finalSnapshot = core.snapshot(project.id);
  return {
    project: finalSnapshot.project,
    snapshot: finalSnapshot,
    templateId: tpl.id,
  };
}

const applyTemplateToCanvasSchema = z.object({
  projectId: z.string().min(1).max(100),
  canvasId: z.string().min(1).max(100),
  templateId: z.string().min(1).max(100),
  expectedRevision: z.number().int().nonnegative(),
  locale: localeSchema.optional(),
});

export function applyStarterTemplateToCanvas(
  core: StudioCore,
  input: unknown,
  options?: { runtimeRoot?: string },
): { canvas: Canvas; snapshot: ProjectSnapshot; templateId: string } {
  const parsed = applyTemplateToCanvasSchema.parse(input);
  const locale: StarterTemplateLocale = parsed.locale ?? "zh-CN";
  const tpl = findTemplate(parsed.templateId);
  const runtimeRoot = options?.runtimeRoot ?? DEFAULT_RUNTIME_ROOT;

  const currentCanvas = core.openCanvas(parsed.projectId, parsed.canvasId);
  if (currentCanvas.graphRevision !== parsed.expectedRevision) {
    throw new StudioError(
      409,
      locale === "en"
        ? `Version conflict: canvas is at revision ${currentCanvas.graphRevision}, expected ${parsed.expectedRevision}. Please refresh and try again.`
        : `版本冲突：当前版本 ${currentCanvas.graphRevision}，请求版本 ${parsed.expectedRevision}。请刷新后重试。`,
      "CANVAS_REVISION_CONFLICT",
    );
  }
  if (currentCanvas.nodes.length > 0) {
    throw new StudioError(
      409,
      locale === "en"
        ? "Cannot apply a starter template to a non-empty canvas. Create a new blank canvas first."
        : "当前画布已有节点，无法直接覆盖应用模板。请先新建空白画布。",
      "CANVAS_NOT_EMPTY",
    );
  }

  const blueprint = tpl.canvases[0];
  const neededKeys = new Set<SampleAssetKey>();
  for (const node of blueprint.nodes) {
    if (node.kind === "asset") neededKeys.add(node.assetKey);
  }
  for (const wf of blueprint.workflows) {
    for (const key of wf.inputAssetKeys) neededKeys.add(key);
  }

  const imported = new Map<SampleAssetKey, AssetRevision>();
  const assetLookup = new Map<SampleAssetKey, SampleAssetSpec>();
  for (const key of neededKeys) {
    const spec = SAMPLE_ASSETS[key];
    assetLookup.set(key, spec);
    const bytes = readSampleBytes(spec.fileName, runtimeRoot);
    const revision = core.importFiles(
      parsed.projectId,
      [{ name: spec.fileName, bytes }],
      {
        name: spec.name[locale],
        sourceRef: spec.sourceRef[locale],
      },
    );
    imported.set(key, revision);
  }

  const ops = buildCanvasPatchOps(blueprint, imported, locale, assetLookup);
  const updatedCanvas = core.canvasPatch({
    projectId: parsed.projectId,
    canvasId: parsed.canvasId,
    target: "graph",
    expectedRevision: parsed.expectedRevision,
    ops,
  });

  const finalSnapshot = core.snapshot(parsed.projectId);
  return {
    canvas: updatedCanvas,
    snapshot: finalSnapshot,
    templateId: tpl.id,
  };
}
