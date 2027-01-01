import { randomUUID } from "node:crypto";
import {
  resolveWorkbenchTarget,
  targetQuery,
  workbenchViews,
} from "../shared/workbench-target.js";
import { studioBuild } from "../shared/build.js";
import { z } from "zod";
import { StudioCore, StudioError } from "./core.js";
import { workspaceProject } from "./workspace-project.js";
import {
  generationCapabilities,
  startGeneration,
  controlGeneration,
} from "./generation.js";
import {
  isKnownDagNodeKey,
  type CharacterDagNode,
} from "../shared/character-dag.js";
import {
  claimDagNode,
  failDagNode,
  reportDagNodeProgress,
  submitDagNodeOutput,
  advanceDagNode,
  advanceCharacterDagNodeSync,
  autoAdvanceToNextGate,
  autoAdvanceCharacterDagSync,
  selectDagCandidate,
  importCharakitArchive,
  listClaimableDagNodes,
} from "./character-workflow.js";
const id = z.string().min(1).max(100);
export const tools = {
  studio_open: {
    description:
      "打开 Open Game Studio 工作台。自动匹配当前会话工作区；调用时请传当前会话的绝对工作目录 workspaceRoot，或显式 projectId；可传 view、canvasId、nodeId、assetId/revisionId、runId + nodeKey（DAG）或 stepKey（阶段）、taskId 精确定位。返回 navigationStatus=requested 仅表示已发出打开目标，须验证实际界面。",
    schema: z.object({
      projectId: id.optional(),
      canvasId: id.optional(),
      view: z.enum(workbenchViews).optional(),
      nodeId: id.optional(),
      assetId: id.optional(),
      revisionId: id.optional(),
      runId: id.optional(),
      nodeKey: id.optional(),
      stepKey: id.optional(),
      taskId: id.optional(),
      workspaceRoot: z.string().max(4096).optional(),
      workspaceRoots: z.array(z.string().max(4096)).max(32).optional(),
      compact: z.boolean().optional(),
    }),
  },
  project_manage: {
    description:
      "创建、关联、更新或重定位本地项目。封面使用项目内图片的固定版本与文件索引，null 移除封面。移除登记不会删除外部文件。",
    schema: z.object({
      action: z.enum(["create", "link", "update", "relocate"]),
      projectId: id.optional(),
      name: z.string().optional(),
      root: z.string().optional(),
      engine: z.enum(["godot", "unity", "unreal", "other"]).optional(),
      collection: z.string().optional(),
      archived: z.boolean().optional(),
      cover: z
        .object({
          revisionId: id,
          fileIndex: z.number().int().nonnegative(),
        })
        .nullable()
        .optional(),
    }),
  },
  project_open: {
    description:
      "读取显式指定项目的快照，或按 sections（header/canvas/assets/tasks/runs/reviews/exports/history）与 canvasId 按需投影，避免大项目全量拉取。",
    schema: z.object({
      projectId: id,
      sections: z
        .array(
          z.enum([
            "header",
            "canvas",
            "assets",
            "tasks",
            "runs",
            "reviews",
            "exports",
            "history",
          ]),
        )
        .optional(),
      canvasId: id.optional(),
      includeRevisions: z.boolean().optional(),
      taskSummaryOnly: z.boolean().optional(),
      compact: z.boolean().optional(),
    }),
  },
  asset_search: {
    description: "检索项目资源，分页返回摘要，latest 不代表工作流已采用版本。",
    schema: z.object({
      projectId: id,
      query: z.string().default(""),
      kind: z.string().optional(),
      cursor: z.number().int().min(0).default(0),
      limit: z.number().int().min(1).max(100).default(30),
      compact: z.boolean().optional(),
    }),
  },
  document_save: {
    description:
      "创建或编辑 Markdown 文档，保存不可变版本并更新指定画布节点，其他画布保留原版本。",
    schema: z.object({
      projectId: id,
      canvasId: id,
      nodeId: id.optional(),
      expectedRevision: z.number().int(),
      assetId: id.optional(),
      expectedLatestRevisionId: id.optional(),
      name: z.string().min(1).max(120),
      text: z.string().max(300000),
      position: z.object({ x: z.number(), y: z.number() }).optional(),
    }),
  },
  generation_capabilities: {
    description: "查询工作台资源制作的本机 Codex 执行入口。",
    schema: z.object({}),
  },
  generation_create: {
    description:
      "创建图片、视频、模型、骨架动画或音频任务，冻结参考版本和参数并添加画布节点。尚不提交生成。",
    schema: z.object({
      projectId: id,
      canvasId: id,
      expectedRevision: z.number().int(),
      kind: z.enum(["image", "video", "model", "animation", "audio"]),
      name: z.string().min(1).max(120),
      prompt: z.string().min(1).max(30000),
      inputNodeIds: z.array(id).default([]),
      idempotencyKey: id,
      position: z.object({ x: z.number(), y: z.number() }),
      settings: z
        .object({
          aspectRatio: z.enum(["1:1", "16:9", "9:16", "4:3"]).optional(),
          duration: z.number().int().min(1).max(60).optional(),
          animation: z.string().max(100).optional(),
          transparent: z.boolean().optional(),
        })
        .default({}),
    }),
  },
  generation_get: {
    description: "读取持久资源任务、冻结输入与实际参考路径。",
    schema: z.object({ projectId: id, taskId: id }),
  },
  generation_start: {
    description:
      "一次性启动草稿任务，通过本机 Codex 和已配置生成工具制作。重启和重复点击不重复提交。",
    schema: z.object({
      projectId: id,
      taskId: id,
      expectedRevision: z.number().int(),
    }),
  },
  generation_control: {
    description: "停止本地制作，保留任务和产物；远端已提交工作需按原 ID 查询。",
    schema: z.object({
      projectId: id,
      taskId: id,
      expectedRevision: z.number().int(),
      action: z.enum(["cancel", "interrupt"]),
    }),
  },
  generation_adopt: {
    description:
      "采用已导入的固定资源版本作为真实任务结果，用于中断恢复或人工制作。验证类型与完整性，动画验证骨架与动作。",
    schema: z.object({
      projectId: id,
      taskId: id,
      expectedRevision: z.number().int(),
      revisionId: id,
    }),
  },
  generation_complete: {
    description:
      "将真实制作结果验证入库并回填原画布节点。动画必须有骨架和动画片段。",
    schema: z.object({
      projectId: id,
      taskId: id,
      expectedRevision: z.number().int(),
      fileRefs: z.array(z.string()).min(1).max(12),
      summary: z.string().max(30000).default(""),
    }),
  },
  asset_import: {
    description:
      "从已登记项目范围导入文件，或为指定资源创建不可变新版本。外部文件先通过 UI 上传或复制进项目。",
    schema: z.object({
      projectId: id,
      fileRefs: z.array(z.string()).min(1).max(12),
      assetId: id.optional(),
      name: z.string().optional(),
      parentRevisionIds: z.array(id).optional(),
      runId: id.optional(),
    }),
  },
  asset_manage: {
    description: "更新资源名称、标签或回收状态；不删除版本和引用。",
    schema: z.object({
      projectId: id,
      assetId: id,
      expectedRevision: z.number().int(),
      name: z.string().optional(),
      tags: z.array(z.string()).optional(),
      archived: z.boolean().optional(),
    }),
  },
  asset_inspect: {
    description: "读取资源的全部版本和跨画布使用位置。",
    schema: z.object({
      projectId: id,
      assetId: id,
      compact: z.boolean().optional(),
    }),
  },
  canvas_open: {
    description: "读取画布语义、布局、视口和独立版本号。",
    schema: z.object({
      projectId: id,
      canvasId: id,
      compact: z.boolean().optional(),
    }),
  },
  canvas_manage: {
    description:
      "创建、复制、改名或归档画布；复制保留资源引用，不复制可执行制作历史。",
    schema: z.object({
      projectId: id,
      action: z.enum(["create", "update", "duplicate"]),
      canvasId: id.optional(),
      name: z.string().optional(),
      archived: z.boolean().optional(),
      expectedRevision: z.number().int().optional(),
    }),
  },
  canvas_patch: {
    description:
      "提交 CAS 画布变更。reference 连线绑定上游固定版本与便签输入；instantiate 支持 inputNodeIds 或 inputRevisionIds。graph 支持 add/remove/note/connect/disconnect/instantiate；note 可更新 title 或 text，省略字段保留原值；layout 支持 move/resize/viewport；resize 使用 id、width（160–4000）、height（120–4000），宽高同时为 null 恢复默认。不执行生成。",
    schema: z.object({
      projectId: id,
      canvasId: id,
      target: z.enum(["graph", "layout"]),
      expectedRevision: z.number().int(),
      ops: z.array(z.record(z.unknown())),
    }),
  },
  workflow_prepare: {
    description:
      "解析制作分组的上游连线，冻结资产版本、文档和便签输入，返回 inputSnapshot、执行方式、能力、费用与 graphRevision。使用人工导入路线。",
    schema: z.object({ projectId: id, canvasId: id, instanceId: id }),
  },
  workflow_start: {
    description: "幂等启动已准备的角色制作计划，返回持久运行与下一阶段。",
    schema: z.object({
      projectId: id,
      planId: id,
      expectedRevision: z.number().int(),
      idempotencyKey: z.string(),
    }),
  },
  workflow_get: {
    description: "读取运行快照、待处理步骤及审核历史。",
    schema: z.object({
      projectId: id,
      runId: id,
      compact: z.boolean().optional(),
    }),
  },
  workflow_decide: {
    description:
      "采用审核输入中明确指定的版本，或记录具体返修意见。Agent 只能在用户已有授权的范围内设置 actor=delegated_agent。",
    schema: z.object({
      projectId: id,
      runId: id,
      stepKey: z.enum(["appearance", "deformation"]),
      revisionId: id,
      expectedRevision: z.number().int(),
      decision: z.enum(["accept", "request_changes"]),
      comment: z.string().default(""),
      actor: z.enum(["user", "delegated_agent"]).default("user"),
    }),
  },
  workflow_submit_artifact: {
    description:
      "将已导入的不可变资源版本提交给人工或 Agent 阶段。检查所需文件类型，Blend 可编辑性需实际制作工具验证。",
    schema: z.object({
      projectId: id,
      runId: id,
      stepKey: id,
      revisionIds: z.array(id),
      expectedRevision: z.number().int(),
      agentId: z.string().min(1).max(120).optional(),
      attemptId: z.string().min(1).max(120).optional(),
      leaseGeneration: z.number().int().positive().optional(),
      note: z.string().max(4000).optional(),
      metrics: z
        .record(z.union([z.string(), z.number(), z.boolean()]))
        .optional(),
      payload: z.record(z.unknown()).optional(),
    }),
  },
  job_control: {
    description:
      "取消本地运行、从明确阶段建立局部重跑，或执行角色工作流 DAG 的认领(claim)/进度(progress)/失败(fail)/推进(advance)/候选切换(select_candidate)/导入(import_charakit)。",
    schema: z.object({
      projectId: id,
      runId: id,
      action: z.enum([
        "cancel",
        "rerun",
        "claim_dag_node",
        "progress_dag_node",
        "fail_dag_node",
        "advance_dag_node",
        "auto_advance_dag",
        "select_candidate",
        "import_charakit",
      ]),
      expectedRevision: z.number().int().optional(),
      fromStep: id.optional(),
      inputRevisionIds: z.array(id).optional(),
      idempotencyKey: z.string().optional(),
      nodeKey: z.string().optional(),
      agentId: z.string().optional(),
      agentName: z.string().optional(),
      attemptId: z.string().min(1).max(120).optional(),
      leaseGeneration: z.number().int().positive().optional(),
      leaseSeconds: z.number().int().min(15).max(3600).optional(),
      extendLeaseSeconds: z.number().int().min(15).max(3600).optional(),
      progress: z.number().optional(),
      message: z.string().optional(),
      error: z.string().max(2000).optional(),
      executor: z.enum(["local", "codex"]).optional(),
      source: z.enum(["head", "body"]).optional(),
      candidateId: z.string().optional(),
      archivePath: z.string().optional(),
    }),
  },
  export_bundle: {
    description:
      "导出固定资源版本和 manifest；校验文件完整性，引擎验收保持 not_verified。运行导出必须满足当前变形审核。",
    schema: z.object({
      projectId: id,
      revisionIds: z.array(id),
      runId: id.optional(),
      expectedRevision: z.number().int().optional(),
      idempotencyKey: z.string(),
    }),
  },
  selection_context: {
    description:
      "获取明确选择集的项目、画布、资源固定版本及制作上下文；不自动发起 Agent 任务。",
    schema: z.object({
      projectId: id,
      canvasId: id,
      nodeIds: z.array(id),
      compact: z.boolean().optional(),
    }),
  },
} as const;
export type ToolName = keyof typeof tools;
export function dispatch(
  core: StudioCore,
  name: string,
  args: unknown,
): unknown {
  if (!Object.hasOwn(tools, name)) throw new StudioError(404, "工具不存在");
  switch (name as ToolName) {
    case "studio_open": {
      const a = tools.studio_open.schema.parse(args);
      const roots = a.workspaceRoot
        ? [a.workspaceRoot]
        : a.workspaceRoots || [];
      if (roots.length && !a.projectId) {
        core.discoverWorkspaces(roots);
      }
      const projects = core.listProjects();
      const projectId = a.projectId || workspaceProject(projects, roots);
      const project = projectId ? core.snapshot(projectId) : undefined;
      const targetKeys = [
        "canvasId",
        "nodeId",
        "assetId",
        "revisionId",
        "runId",
        "nodeKey",
        "stepKey",
        "taskId",
        "view",
      ] as const;
      const hasTarget = targetKeys.some((key) => a[key]);
      if (hasTarget && !project)
        throw new StudioError(400, "打开目标需要明确项目或匹配的工作区");
      let target;
      try {
        target = project ? resolveWorkbenchTarget(project, a) : undefined;
      } catch (error) {
        throw new StudioError(
          400,
          error instanceof Error ? error.message : String(error),
        );
      }
      const query = targetQuery(target || {});
      return {
        schemaVersion: 1,
        build: studioBuild,
        workspaceRoot: a.workspaceRoot,
        projects,
        project,
        ...target,
        target,
        navigationId: randomUUID(),
        navigationStatus: "requested",
        url: `http://127.0.0.1:${process.env.PORT || 4310}${query.size ? `/?${query}` : ""}`,
        capabilities: {
          webUI: true,
          mcpTools: true,
          embeddedApp: "registered",
          canvasInputs: true,
          provider: false,
          engine: "not_verified",
        },
      };
    }
    case "project_manage":
      return core.projectManage(tools.project_manage.schema.parse(args));
    case "project_open": {
      const a = tools.project_open.schema.parse(args);
      return core.projectProjection(a.projectId, {
        sections: a.sections,
        canvasId: a.canvasId,
        includeRevisions: a.includeRevisions,
        taskSummaryOnly: a.taskSummaryOnly,
      });
    }
    case "asset_search": {
      const a = tools.asset_search.schema.parse(args);
      return core.searchAssets(a.projectId, {
        query: a.query,
        kind: a.kind,
        cursor: a.cursor,
        limit: a.limit,
      });
    }
    case "document_save":
      return core.documentSave(tools.document_save.schema.parse(args));
    case "generation_capabilities":
      tools.generation_capabilities.schema.parse(args);
      return generationCapabilities();
    case "generation_create":
      return core.generationCreate(tools.generation_create.schema.parse(args));
    case "generation_get": {
      const a = tools.generation_get.schema.parse(args);
      return core.generationGet(a.projectId, a.taskId);
    }
    case "generation_start":
      return startGeneration(core, tools.generation_start.schema.parse(args));
    case "generation_control":
      return controlGeneration(
        core,
        tools.generation_control.schema.parse(args),
      );
    case "generation_adopt":
      return core.generationAdopt(tools.generation_adopt.schema.parse(args));
    case "generation_complete": {
      const a = tools.generation_complete.schema.parse(args);
      return core.generationComplete(
        a.projectId,
        a.taskId,
        a.expectedRevision,
        a.fileRefs,
        a.summary,
      );
    }
    case "asset_import": {
      const a = tools.asset_import.schema.parse(args);
      return core.importPaths(a.projectId, a.fileRefs, a);
    }
    case "asset_manage":
      return core.assetManage(tools.asset_manage.schema.parse(args));
    case "asset_inspect": {
      const a = tools.asset_inspect.schema.parse(args);
      return core.inspectAsset(a.projectId, a.assetId);
    }
    case "canvas_open": {
      const a = tools.canvas_open.schema.parse(args);
      return core.openCanvas(a.projectId, a.canvasId);
    }
    case "canvas_manage":
      return core.canvasManage(tools.canvas_manage.schema.parse(args));
    case "canvas_patch":
      return core.canvasPatch(tools.canvas_patch.schema.parse(args));
    case "workflow_prepare":
      return core.prepare(tools.workflow_prepare.schema.parse(args));
    case "workflow_start":
      return core.start(tools.workflow_start.schema.parse(args));
    case "workflow_get": {
      const a = tools.workflow_get.schema.parse(args);
      const { run: r, reviews } = core.getWorkflowRunWithReviews(
        a.projectId,
        a.runId,
      );
      return {
        run: r,
        executionInputs: core.runInputs(a.projectId, r),
        reviews,
        nextAction: r.steps.find((s) => s.status.startsWith("awaiting_")),
        claimableDagNodes: listClaimableDagNodes(core, {
          projectId: a.projectId,
          runId: r.id,
        }).nodes.map((x: { node: CharacterDagNode }) => x.node),
      };
    }
    case "workflow_decide":
      return core.decide(tools.workflow_decide.schema.parse(args));
    case "workflow_submit_artifact": {
      const a = tools.workflow_submit_artifact.schema.parse(args);
      const snap = core.snapshot(a.projectId);
      const targetRun = snap.runs.find((r) => r.id === a.runId);
      const isDagNodeKey = targetRun?.dag
        ? targetRun.dag.some((n) => n.key === a.stepKey)
        : isKnownDagNodeKey(a.stepKey);
      if (isDagNodeKey) {
        return submitDagNodeOutput(core, {
          projectId: a.projectId,
          runId: a.runId,
          nodeKey: a.stepKey,
          revisionIds: a.revisionIds,
          expectedRevision: a.expectedRevision,
          agentId: a.agentId,
          attemptId: a.attemptId,
          leaseGeneration: a.leaseGeneration,
          note: a.note,
          metrics: a.metrics,
          payload: a.payload,
        });
      }
      return core.submit(a);
    }
    case "job_control": {
      const a = tools.job_control.schema.parse(args);
      if (a.action === "cancel")
        return core.cancel(
          a.projectId,
          a.runId,
          z.number().int().parse(a.expectedRevision),
        );
      if (a.action === "rerun") return core.rerun(a);
      if (a.action === "claim_dag_node") return claimDagNode(core, a);
      if (a.action === "progress_dag_node")
        return reportDagNodeProgress(core, a);
      if (a.action === "fail_dag_node") return failDagNode(core, a);
      if (a.action === "advance_dag_node") {
        const snap = core.snapshot(a.projectId);
        const target = snap.runs.find((r) => r.id === a.runId);
        if (target && target.templateId === "monster_vnext") {
          return advanceDagNode(core, a);
        }
        return advanceCharacterDagNodeSync(core, a);
      }
      if (a.action === "auto_advance_dag") {
        const snap = core.snapshot(a.projectId);
        const target = snap.runs.find((r) => r.id === a.runId);
        if (target && target.templateId === "monster_vnext") {
          return autoAdvanceToNextGate(core, a);
        }
        return autoAdvanceCharacterDagSync(core, a);
      }
      if (a.action === "select_candidate") return selectDagCandidate(core, a);
      if (a.action === "import_charakit") return importCharakitArchive(core, a);
      return core.rerun(a);
    }
    case "export_bundle":
      return core.exportBundle(tools.export_bundle.schema.parse(args));
    case "selection_context": {
      const a = tools.selection_context.schema.parse(args);
      return core.context(a.projectId, a.canvasId, a.nodeIds);
    }
  }
}
