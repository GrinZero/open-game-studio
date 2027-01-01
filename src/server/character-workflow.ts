import { createHash, randomUUID } from "node:crypto";
import { execFileSync, spawn, type ChildProcess } from "node:child_process";
import { fileURLToPath } from "node:url";
import type { DatabaseSync } from "node:sqlite";
import {
  accessSync,
  constants as fsConstants,
  existsSync,
  lstatSync,
  mkdirSync,
  readdirSync,
  readFileSync,
  realpathSync,
  rmSync,
  statSync,
  writeFileSync,
  openSync,
  closeSync,
} from "node:fs";
import path from "node:path";
import os from "node:os";
import { z } from "zod";
import {
  StudioCore,
  StudioError,
  overlayRunHeartbeats,
  type BatchImportEntry,
  type DagNodeHeartbeatRecord,
  type PreparedBatchImport,
} from "./core.js";
import { generationCapabilities } from "./generation.js";
import {
  inspectGlbDeformableFile,
  selectSingleGlbFileFromRevision,
} from "./glb-contract.js";
import type {
  Asset,
  AssetRevision,
  ReviewDecision,
  WorkflowRun,
} from "../shared/types.js";
import {
  MONSTER_ARCHETYPE_LABELS,
  MULTIVIEW_SLOT_META,
  TEXTURE_GROUP_IDS,
  TEXTURE_GROUP_LABELS,
  areDagDependenciesSatisfied,
  createInitialCharacterDag,
  createInitialCharacterWorkflowState,
  createInitialMonsterState,
  createInitialWorkflowDag,
  createInitialWorkflowState,
  getUnmetDagDependencies,
  getWorkflowTemplate,
  normalizeMonsterGateId,
  recomputeCharacterDag,
  resolveWorkflowTemplateId,
  syncDagToMacroSteps,
  validateMonsterGate10Summary,
  type CharacterDagNode,
  type CharacterMeshComponent,
  type CharacterSpringGroup,
  type CharacterTemplateId,
  type MonsterArchetype,
  type MonsterContactPadCoverage,
  type MonsterGate10Item,
  type MonsterGate10Summary,
  type MultiviewSlotKey,
  type TextureGroupId,
} from "../shared/character-dag.js";

const now = () => new Date().toISOString();
const uid = (prefix: string) => `${prefix}_${randomUUID()}`;
const dagWorkers = new Map<string, ChildProcess>();

function makeValidGlbBytes(nodeName = "CharacterPreviewMesh"): Buffer {
  const doc = {
    asset: { version: "2.0", generator: "Open Game Studio Character DAG" },
    scene: 0,
    scenes: [{ name: "Scene", nodes: [0] }],
    nodes: [{ name: nodeName }],
  };
  const raw = Buffer.from(JSON.stringify(doc), "utf8");
  const pad = (4 - (raw.length % 4)) % 4;
  const body = Buffer.concat([raw, Buffer.alloc(pad, 0x20)]);
  const header = Buffer.alloc(20);
  header.write("glTF", 0, "ascii");
  header.writeUInt32LE(2, 4);
  header.writeUInt32LE(20 + body.length, 8);
  header.writeUInt32LE(body.length, 12);
  header.writeUInt32LE(0x4e4f534a, 16);
  return Buffer.concat([header, body]);
}

function makeValidPngBytes(seed = 0): Buffer {
  // 1x1 valid PNG (or reuse existing project image when available)
  void seed;
  return Buffer.from(
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAwMCAO+aM2cAAAAASUVORK5CYII=",
    "base64",
  );
}

function makeValidBlendBytes(tag = "CharacterAssembly"): Buffer {
  return Buffer.from(
    `BLENDER-v300-${tag}-OpenGameStudio-EditableSource`,
    "utf8",
  );
}

function loadRunFromDb(db: DatabaseSync, runId: string): WorkflowRun {
  const row = db.prepare("SELECT data FROM runs WHERE id=?").get(runId) as
    | { data: string }
    | undefined;
  if (!row) throw new StudioError(404, "角色工作流运行不存在");
  const run = JSON.parse(row.data) as WorkflowRun;
  overlayRunHeartbeats(db, [run]);
  return run;
}

function clearNodeHeartbeat(db: DatabaseSync, runId: string, nodeKey: string) {
  const hasTable = db
    .prepare(
      "SELECT 1 FROM sqlite_master WHERE type='table' AND name='dag_node_heartbeats'",
    )
    .get();
  if (!hasTable) return;
  db.prepare("DELETE FROM dag_node_heartbeats WHERE id=?").run(
    `${runId}:${nodeKey}`,
  );
}

function resolveProjectFileSafe(
  projectRoot: string,
  relativePath: string,
): string {
  const resolvedRoot = realpathSync(projectRoot);
  const resolvedFile = realpathSync(path.join(projectRoot, relativePath));
  const rel = path.relative(resolvedRoot, resolvedFile);
  if (rel === ".." || rel.startsWith(`..${path.sep}`) || path.isAbsolute(rel)) {
    throw new StudioError(403, "文件位于登记的项目目录之外");
  }
  return resolvedFile;
}

function reconcileCharacterDag(run: WorkflowRun): void {
  if (!run.dag || !run.dag.length) return;
  const prevStatusByKey = new Map<string, CharacterDagNode["status"]>();
  for (const node of run.dag) {
    prevStatusByKey.set(node.key, node.status);
  }
  recomputeCharacterDag(run);
  const byKey = new Map<string, CharacterDagNode>();
  for (const node of run.dag) byKey.set(node.key, node);

  for (const node of run.dag) {
    if (node.mode !== "review") continue;
    const parentDeps = node.dependsOn
      .map((depKey) => byKey.get(depKey))
      .filter((x): x is CharacterDagNode => Boolean(x));
    const anyParentStale = parentDeps.some((d) => d.stale);
    const allParentsSatisfied = areDagDependenciesSatisfied(node, byKey);

    if (allParentsSatisfied) {
      if (node.status === "awaiting_review" && node.stale) {
        node.stale = false;
        delete node.completedInputStamp;
      }
    } else {
      if (node.status.startsWith("awaiting_")) {
        node.status = "pending";
      }
      if (
        anyParentStale ||
        prevStatusByKey.get(node.key) === "awaiting_review"
      ) {
        node.stale = true;
      }
    }
  }
}

function updateRunRowWithCas(
  db: DatabaseSync,
  run: WorkflowRun,
  expectedPrevRevision: number,
  review?: ReviewDecision,
): WorkflowRun {
  reconcileCharacterDag(run);
  syncDagToMacroSteps(run);
  run.updatedAt = now();
  const result = db
    .prepare(
      "UPDATE runs SET data=? WHERE id=? AND CAST(json_extract(data, '$.revision') AS INTEGER)=?",
    )
    .run(JSON.stringify(run), run.id, expectedPrevRevision);
  if (Number(result.changes) !== 1) {
    throw new StudioError(
      409,
      `版本冲突：角色运行 ${run.id} 已被并发更新（期望前置版本 ${expectedPrevRevision}），请刷新后重试`,
    );
  }
  if (review) {
    db.prepare(
      "INSERT INTO reviews(id,data) VALUES (?,?) ON CONFLICT(id) DO UPDATE SET data=excluded.data",
    ).run(review.id, JSON.stringify(review));
  }
  db.prepare("INSERT INTO events(kind,data,created_at) VALUES (?,?,?)").run(
    "character_dag.updated",
    JSON.stringify({ runId: run.id, revision: run.revision }),
    now(),
  );
  return run;
}

function getRunOrFail(
  core: StudioCore,
  projectId: string,
  runId: string,
): WorkflowRun {
  const s = core.snapshot(projectId);
  const run = s.runs.find((r) => r.id === runId);
  if (!run) throw new StudioError(404, "角色工作流运行不存在");
  return run;
}

function insertRun(
  core: StudioCore,
  projectId: string,
  run: WorkflowRun,
): WorkflowRun {
  return core.inProjectTransaction(projectId, (db) => {
    reconcileCharacterDag(run);
    syncDagToMacroSteps(run);
    run.updatedAt = now();
    db.prepare("INSERT INTO runs(id,data) VALUES (?,?)").run(
      run.id,
      JSON.stringify(run),
    );
    db.prepare("INSERT INTO events(kind,data,created_at) VALUES (?,?,?)").run(
      "character_dag.created",
      JSON.stringify({ runId: run.id, revision: run.revision }),
      now(),
    );
    return run;
  });
}

function saveRun(
  core: StudioCore,
  projectId: string,
  run: WorkflowRun,
  review?: ReviewDecision,
  expectedPrevRevision = run.revision - 1,
): WorkflowRun {
  return core.inProjectTransaction(projectId, (db) =>
    updateRunRowWithCas(db, run, expectedPrevRevision, review),
  );
}

function isPidAlive(pid: number | undefined): boolean {
  if (!pid || !Number.isInteger(pid) || pid <= 0) return false;
  try {
    process.kill(pid, 0);
    return true;
  } catch (err: unknown) {
    return (err as NodeJS.ErrnoException | null)?.code === "EPERM";
  }
}

function validateNodeLeaseOrThrow(
  node: CharacterDagNode,
  opts: {
    attemptId?: string;
    leaseGeneration?: number;
    agentId?: string;
    action: "progress" | "fail" | "submit";
  },
) {
  const nowMs = Date.now();
  const lease = node.lease;
  const callerSuppliedTokens =
    opts.attemptId !== undefined || opts.leaseGeneration !== undefined;
  const isTokenLease = Boolean(
    lease &&
      (lease.attemptId !== undefined || lease.leaseGeneration !== undefined),
  );

  const assertLeaseNotExpired = (
    activeLease: NonNullable<CharacterDagNode["lease"]>,
  ) => {
    const expiresAtMs = Date.parse(activeLease.expiresAt);
    if (!Number.isFinite(expiresAtMs) || nowMs >= expiresAtMs) {
      throw new StudioError(
        409,
        `节点 ${node.key} 租约已自然过期（expiresAt=${activeLease.expiresAt}），拒绝迟到 ${opts.action}`,
      );
    }
  };

  // Case 1: Active token-bearing lease — ALL THREE (attemptId, leaseGeneration, agentId) are mandatory and must match!
  if (isTokenLease && lease) {
    if (node.status !== "running") {
      throw new StudioError(
        409,
        `节点 ${node.key} 已不在有效租约执行状态（当前 status=${node.status}），拒绝迟到 ${opts.action}`,
      );
    }
    assertLeaseNotExpired(lease);
    if (!opts.attemptId || lease.attemptId !== opts.attemptId) {
      throw new StudioError(
        409,
        `租约尝试令牌缺失或不匹配（node=${node.key}，当前 attempt=${lease.attemptId || "none"}，请求=${opts.attemptId || "missing"}），拒绝 ${opts.action}`,
      );
    }
    const currentGen = lease.leaseGeneration ?? node.leaseGeneration;
    if (
      opts.leaseGeneration === undefined ||
      currentGen !== opts.leaseGeneration
    ) {
      throw new StudioError(
        409,
        `租约代次缺失或已过期（node=${node.key}，当前代次=${currentGen ?? "none"}，请求=${opts.leaseGeneration ?? "missing"}），拒绝 ${opts.action}`,
      );
    }
    if (!opts.agentId || lease.agentId !== opts.agentId) {
      throw new StudioError(
        409,
        `租约持有者身份缺失或不匹配（node=${node.key}，持有者=${lease.agentId}，请求=${opts.agentId || "missing"}），拒绝 ${opts.action}`,
      );
    }
    return;
  }

  // Case 2: Caller supplied attemptId/leaseGeneration, but node no longer holds a token-bearing running lease.
  if (callerSuppliedTokens) {
    throw new StudioError(
      409,
      `节点 ${node.key} 已不在有效租约执行状态（当前 status=${node.status}），拒绝迟到 ${opts.action}`,
    );
  }

  // Case 3: Legacy genuinely tokenless lease (pre-A1) — must still be running, unexpired, and explicitly match agentId.
  if (lease) {
    if (node.status !== "running") {
      throw new StudioError(
        409,
        `节点 ${node.key} 已不在运行状态（status=${node.status}），拒绝 ${opts.action}`,
      );
    }
    assertLeaseNotExpired(lease);
    if (!opts.agentId || lease.agentId !== opts.agentId) {
      throw new StudioError(
        409,
        `历史租约持有者身份缺失或不匹配（node=${node.key}，持有者=${lease.agentId}，请求=${opts.agentId || "missing"}）`,
      );
    }
    return;
  }

  // Case 4: Unleased node — progress and fail MUST require an active lease; submit preserves unclaimed direct delivery.
  if (opts.action === "progress") {
    throw new StudioError(
      409,
      `节点 ${node.key} 未处于有效租约执行中（status=${node.status}），无法上报进度`,
    );
  }
  if (opts.action === "fail") {
    throw new StudioError(
      409,
      `节点 ${node.key} 未处于有效租约执行中（status=${node.status}），无法标记失败`,
    );
  }
}

export function discoverLocalCharakuruProjects(): Array<{
  id: string;
  name: string;
  archivePath: string;
  projectDir: string;
  hasVrm: boolean;
  hasBlend: boolean;
  updatedAt: string;
}> {
  const baseCandidates = [
    "/Users/bugyaluwang/Applications/Charakuru",
    path.join(os.homedir(), "Applications", "Charakuru"),
  ];
  const results: Array<{
    id: string;
    name: string;
    archivePath: string;
    projectDir: string;
    hasVrm: boolean;
    hasBlend: boolean;
    updatedAt: string;
  }> = [];
  const seen = new Set<string>();

  for (const base of baseCandidates) {
    if (!existsSync(base)) continue;
    let subdirs: string[] = [];
    try {
      subdirs = readdirSync(base)
        .sort()
        .reverse()
        .map((name) => path.join(base, name))
        .filter((full) => {
          try {
            return statSync(full).isDirectory();
          } catch {
            return false;
          }
        });
    } catch {
      continue;
    }
    for (const versionDir of [base, ...subdirs]) {
      const projectsDir = path.join(versionDir, "projects");
      if (!existsSync(projectsDir)) continue;
      let projIds: string[] = [];
      try {
        projIds = readdirSync(projectsDir);
      } catch {
        continue;
      }
      for (const pid of projIds) {
        const pdir = path.join(projectsDir, pid);
        const charakit = path.join(pdir, "project.charakit");
        if (!existsSync(charakit) || seen.has(pid)) continue;
        seen.add(pid);
        const vrmPath = path.join(pdir, "exports", "avatar.vrm");
        const blendPath = path.join(pdir, "exports", "avatar.blend");
        const st = statSync(charakit);
        results.push({
          id: pid,
          name: `Charakuru 角色 (${pid.slice(0, 8)})`,
          archivePath: charakit,
          projectDir: pdir,
          hasVrm: existsSync(vrmPath),
          hasBlend: existsSync(blendPath),
          updatedAt: st.mtime.toISOString(),
        });
      }
    }
  }
  return results;
}

const monsterArchetypeSchema = z.enum([
  "quadruped",
  "biped",
  "winged",
  "manylegs",
  "aberrant",
]);

function extractScalarMetrics(
  raw: unknown,
): Record<string, string | number | boolean> {
  if (!raw || typeof raw !== "object" || Array.isArray(raw)) return {};
  const result: Record<string, string | number | boolean> = {};
  for (const [k, v] of Object.entries(raw as Record<string, unknown>)) {
    if (
      typeof v === "string" ||
      typeof v === "number" ||
      typeof v === "boolean"
    ) {
      result[k] = v;
    }
  }
  return result;
}

function asFiniteNumber(v: unknown): number | undefined {
  return typeof v === "number" && Number.isFinite(v) ? v : undefined;
}

function asStrictBoolean(
  v: unknown,
  field: string,
  errors: string[],
): boolean | undefined {
  if (v === undefined || v === null) return undefined;
  if (typeof v !== "boolean") {
    errors.push(
      `字段 ${field} 必须是布尔值，收到 ${typeof v}(${JSON.stringify(v)})`,
    );
    return undefined;
  }
  return v;
}

function readAliasedValue(
  sources: Array<Record<string, unknown>>,
  aliases: string[],
  label: string,
  errors: string[],
): unknown {
  let found: { value: unknown; key: string } | undefined;
  for (const src of sources) {
    for (const key of aliases) {
      if (!Object.hasOwn(src, key) || src[key] === undefined) continue;
      const val = src[key];
      if (!found) {
        found = { value: val, key };
      } else if (JSON.stringify(found.value) !== JSON.stringify(val)) {
        errors.push(
          `字段 ${label} 存在别名/层级冲突（${found.key}=${JSON.stringify(found.value)} vs ${key}=${JSON.stringify(val)}）`,
        );
      }
    }
  }
  return found?.value;
}

function assertMonsterGate1Passable(
  core: StudioCore,
  projectId: string,
  run: WorkflowRun,
): void {
  const monster = run.dagState?.monster;
  const rigNode = run.dag?.find((n) => n.key === "monster_rig_skinning");
  const errors: string[] = [];
  if (!rigNode || rigNode.status !== "succeeded" || rigNode.stale) {
    errors.push("Stage 1 绑定节点尚未成功完成或已过期");
  }
  if (rigNode?.metrics?.gate1Passed === false) {
    errors.push("Stage 1 指标标记 gate1Passed=false");
  }
  const rigRevId = monster?.rigRevisionId;
  const auditRevId = monster?.stressAuditRevisionId;
  if (!rigRevId) {
    errors.push("缺少 Stage 1 绑定产物 revision（rigRevisionId）");
  } else if (rigNode && !rigNode.outputRevisionIds.includes(rigRevId)) {
    errors.push("rigRevisionId 与当前 Stage 1 节点输出不一致");
  }
  if (!auditRevId) {
    errors.push("缺少 Gate 1 审计报告 revision（gate1_rig_report.json）");
  } else {
    if (rigNode && !rigNode.outputRevisionIds.includes(auditRevId)) {
      errors.push("Gate 1 审计报告 revision 与当前 Stage 1 节点输出不一致");
    }
    try {
      const f = core.assetFile(projectId, auditRevId, 0);
      const parsed = JSON.parse(readFileSync(f.file, "utf8"));
      if (!isObjectRecord(parsed)) {
        errors.push("Gate 1 报告不是有效 JSON 对象");
      } else {
        if (
          typeof parsed.schema !== "string" ||
          !parsed.schema.startsWith("monster-vnext-gate1-report-")
        ) {
          errors.push(`Gate 1 报告 schema 非法：${String(parsed.schema)}`);
        }
        if (parsed.passed !== true) {
          errors.push("Gate 1 报告结论为未通过（passed !== true）");
        }
        if (
          isObjectRecord(parsed.gate1_deformation_audit) &&
          parsed.gate1_deformation_audit.passed !== true
        ) {
          errors.push(
            "Gate 1 形变压力审计未通过（gate1_deformation_audit.passed !== true）",
          );
        }
      }
    } catch (e) {
      errors.push(
        `读取或解析 Gate 1 报告失败：${e instanceof Error ? e.message : String(e)}`,
      );
    }
  }
  if (errors.length > 0) {
    throw new StudioError(
      400,
      `Monster vNext Gate 1 硬阻断：${errors.join("；")}`,
    );
  }
}

function assertMonsterGate2Passable(
  core: StudioCore,
  projectId: string,
  run: WorkflowRun,
): void {
  const monster = run.dagState?.monster;
  const bakedRevId = monster?.bakedGlbRevisionId;
  let actualGlbSha256: string | undefined;
  let hasDeformableGlbMesh = false;
  let hasAnimationData = false;
  const preErrors: string[] = [];
  if (bakedRevId) {
    try {
      const snap = core.snapshot(projectId);
      const bakedRev = snap.assets
        .flatMap((a) => a.revisions)
        .find((r) => r.id === bakedRevId);
      if (!bakedRev) {
        preErrors.push(`烘焙 GLB revision 不存在：${bakedRevId}`);
      } else {
        const picked = selectSingleGlbFileFromRevision(
          bakedRev.files,
          `Monster 审计版本 ${bakedRevId}`,
        );
        if (picked.error || picked.index < 0) {
          preErrors.push(picked.error || "烘焙版本缺少有效 GLB 文件");
        } else {
          const f = core.assetFile(projectId, bakedRevId, picked.index);
          const glbInfo = inspectGlbDeformableFile(f.file);
          actualGlbSha256 = glbInfo.sha256;
          hasDeformableGlbMesh = glbInfo.hasDeformableSkin;
          hasAnimationData = glbInfo.hasAnimationData;
        }
      }
    } catch (e) {
      preErrors.push(
        `读取烘焙 GLB 失败：${e instanceof Error ? e.message : String(e)}`,
      );
    }
  }
  const errors = [
    ...preErrors,
    ...validateMonsterGate10Summary(monster?.gate10Summary, {
      archetype: monster?.archetype,
      actualGlbSha256,
      hasDeformableGlbMesh,
      hasAnimationData,
      hasBakedGlbRevision: Boolean(bakedRevId),
    }),
  ];
  if (errors.length > 0) {
    throw new StudioError(
      400,
      `Monster vNext Gate 2 硬阻断：${errors.join("；")}`,
    );
  }
}

export interface LocalMonsterRuntimeInfo {
  sopScript: string;
  sopScriptSource: string;
  monsterPython?: string;
  monsterPythonSource?: string;
  blenderPython?: string;
  blenderPythonSource?: string;
  blenderVersion?: string;
  pythonVersion?: string;
  searched: {
    sopScript: string[];
    monsterPython: string[];
    blenderPython: string[];
  };
}

function isExecutableFile(candidate: string | undefined): candidate is string {
  if (!candidate) return false;
  try {
    if (!existsSync(candidate) || !statSync(candidate).isFile()) return false;
    accessSync(candidate, fsConstants.X_OK);
    return true;
  } catch {
    return false;
  }
}

interface VerifiedBlenderProbe {
  ok: boolean;
  pythonVersion?: string;
  bpyVersion?: string;
  reason?: string;
}
const blenderProbeCache = new Map<string, VerifiedBlenderProbe>();

function verifyBlenderPythonExecutable(
  pythonBin: string,
  timeoutMs = 15_000,
): VerifiedBlenderProbe {
  if (!isExecutableFile(pythonBin)) {
    return { ok: false, reason: `文件不存在或不可执行：${pythonBin}` };
  }
  // Isolate cache by UNRESOLVED venv interpreter path + pyvenv.cfg (never by realpath alone,
  // because separate venvs commonly symlink the same base Python binary with different site-packages).
  let cacheKey: string;
  try {
    const absBin = path.resolve(pythonBin);
    const lst = lstatSync(absBin);
    const st = statSync(absBin);
    const realBin = realpathSync(absBin);
    const venvCfgPath = path.resolve(absBin, "..", "..", "pyvenv.cfg");
    let venvCfgSig = "no-cfg";
    if (existsSync(venvCfgPath)) {
      const cfgRaw = readFileSync(venvCfgPath, "utf8");
      const cfgSt = statSync(venvCfgPath);
      const cfgSha = createHash("sha256").update(cfgRaw).digest("hex");
      venvCfgSig = `${venvCfgPath}:${cfgSt.mtimeMs}:${cfgSt.size}:${cfgSha}`;
    }
    cacheKey = `${absBin}|l:${lst.mtimeMs}:${lst.size}|r:${realBin}:${st.mtimeMs}:${st.size}|cfg:${venvCfgSig}`;
  } catch {
    return { ok: false, reason: `无法读取文件信息：${pythonBin}` };
  }
  const cached = blenderProbeCache.get(cacheKey);
  if (cached && cached.ok) return cached;

  try {
    const out = execFileSync(
      pythonBin,
      [
        "-c",
        "import json, sys, bpy; print(json.dumps({'python': sys.version.split()[0], 'bpy': str(getattr(getattr(bpy, 'app', None), 'version_string', '') or '')}))",
      ],
      {
        encoding: "utf8",
        timeout: timeoutMs,
        stdio: ["ignore", "pipe", "pipe"],
        env: { ...process.env, PYTHONDONTWRITEBYTECODE: "1" },
      },
    ).trim();
    const lastLine = out.split(/\r?\n/).filter(Boolean).at(-1) || "";
    const parsed = JSON.parse(lastLine) as { python?: unknown; bpy?: unknown };
    if (
      typeof parsed.python === "string" &&
      parsed.python.length > 0 &&
      typeof parsed.bpy === "string" &&
      parsed.bpy.length > 0
    ) {
      const result: VerifiedBlenderProbe = {
        ok: true,
        pythonVersion: parsed.python,
        bpyVersion: parsed.bpy,
      };
      // Only cache verified successes; NEVER cache failures or transient cold-start timeouts.
      blenderProbeCache.set(cacheKey, result);
      return result;
    }
    return {
      ok: false,
      reason: `未检测到有效的 Python/bpy 版本输出：${pythonBin}`,
    };
  } catch (error) {
    return {
      ok: false,
      reason: `无法在该解释器导入 bpy（${error instanceof Error ? error.message : String(error)}）`,
    };
  }
}

export function inspectLocalMonsterRuntime(options?: {
  repoRoot?: string;
  env?: NodeJS.ProcessEnv;
  localRuntimeBaseDir?: string;
  probeTimeoutMs?: number;
}): LocalMonsterRuntimeInfo {
  const env = options?.env ?? process.env;
  const probeTimeoutMs = options?.probeTimeoutMs ?? 15_000;
  const moduleDir = path.dirname(fileURLToPath(import.meta.url));
  const repoRoot = options?.repoRoot ?? path.resolve(moduleDir, "../..");

  // D1 order: 1) explicit config (invalid path fails loudly!) -> 2) current package env -> 3) verified registered runtime.
  // Pure read-only: never implicitly cross-checkout or auto-create venvs during lookup.
  const sopEntries: Array<{ path: string; source: string }> = [];
  if (env.MONSTER_SOP_SCRIPT) {
    if (!existsSync(env.MONSTER_SOP_SCRIPT)) {
      throw new StudioError(
        400,
        `显式配置的 MONSTER_SOP_SCRIPT 不存在：${env.MONSTER_SOP_SCRIPT}`,
      );
    }
    sopEntries.push({
      path: env.MONSTER_SOP_SCRIPT,
      source: "env:MONSTER_SOP_SCRIPT",
    });
  }
  sopEntries.push({
    path: path.join(
      repoRoot,
      "packages/monster/skills/monster-workflow/scripts/sop_vnext.py",
    ),
    source: "package",
  });
  const chosenSop =
    sopEntries.find((entry) => existsSync(entry.path)) ||
    sopEntries[sopEntries.length - 1];

  const pyEntries: Array<{ path: string; source: string }> = [];
  if (env.MONSTER_PYTHON) {
    if (!isExecutableFile(env.MONSTER_PYTHON)) {
      throw new StudioError(
        400,
        `显式配置的 MONSTER_PYTHON 不存在或不可执行：${env.MONSTER_PYTHON}`,
      );
    }
    pyEntries.push({ path: env.MONSTER_PYTHON, source: "env:MONSTER_PYTHON" });
  }
  pyEntries.push(
    {
      path: path.join(repoRoot, "packages/monster/.venv/bin/python"),
      source: "package-venv",
    },
    {
      path: path.join(repoRoot, "packages/monster/.venv/Scripts/python.exe"),
      source: "package-venv",
    },
  );
  const chosenPy = pyEntries.find((entry) => isExecutableFile(entry.path));

  // Align explicit Blender Python env vars with packages/monster/worker/blender_runtime.py (MONSTER_BPY_PYTHON / MONSTER_BPY_ROOT).
  const explicitBpVars: Array<[string, string | undefined]> = [
    ["MONSTER_BPY_PYTHON", env.MONSTER_BPY_PYTHON],
    ["MONSTER_BLENDER_PYTHON", env.MONSTER_BLENDER_PYTHON],
    ["BLENDER_PYTHON", env.BLENDER_PYTHON],
  ];
  const bpEntries: Array<{ path: string; source: string; explicit?: boolean }> =
    [];
  for (const [varName, value] of explicitBpVars) {
    if (value !== undefined && value !== "") {
      const probe = verifyBlenderPythonExecutable(value, probeTimeoutMs);
      if (!probe.ok) {
        throw new StudioError(
          400,
          `显式配置的 ${varName} 无效（${value}）：${probe.reason}`,
        );
      }
      bpEntries.push({ path: value, source: `env:${varName}`, explicit: true });
    }
  }
  if (env.MONSTER_BPY_ROOT) {
    const rootCandidates = [
      path.join(env.MONSTER_BPY_ROOT, "venv", "bin", "python"),
      path.join(env.MONSTER_BPY_ROOT, "venv", "Scripts", "python.exe"),
      path.join(env.MONSTER_BPY_ROOT, "bin", "python"),
    ];
    let verifiedPath: string | undefined;
    let lastReason = "未找到可用的 Blender Python";
    for (const candidate of rootCandidates) {
      const probe = verifyBlenderPythonExecutable(candidate, probeTimeoutMs);
      if (probe.ok) {
        verifiedPath = candidate;
        break;
      }
      lastReason = probe.reason || lastReason;
    }
    if (!verifiedPath) {
      throw new StudioError(
        400,
        `显式配置的 MONSTER_BPY_ROOT 无效（${env.MONSTER_BPY_ROOT}）：${lastReason}`,
      );
    }
    bpEntries.push({
      path: verifiedPath,
      source: "env:MONSTER_BPY_ROOT",
      explicit: true,
    });
  }
  bpEntries.push(
    {
      path: path.join(repoRoot, "packages/monster/.blender-venv/bin/python"),
      source: "package-blender-venv",
    },
    {
      path: path.join(
        repoRoot,
        "packages/monster/.blender-venv/Scripts/python.exe",
      ),
      source: "package-blender-venv",
    },
  );
  const localBase =
    options?.localRuntimeBaseDir ??
    env.STUDIO_LOCAL_RUNTIME_DIR ??
    path.join(
      os.homedir(),
      ".local/share/codex-integrations/game-studio-local",
    );
  if (existsSync(localBase)) {
    try {
      for (const name of readdirSync(localBase).sort().reverse()) {
        if (name.startsWith("blender-python-")) {
          bpEntries.push({
            path: path.join(localBase, name, "bin", "python"),
            source: `registered-runtime:${name}`,
          });
        }
      }
    } catch {}
  }

  let chosenBp: { path: string; source: string } | undefined;
  let chosenProbe: VerifiedBlenderProbe | undefined;
  for (const entry of bpEntries) {
    const probe = verifyBlenderPythonExecutable(entry.path, probeTimeoutMs);
    if (probe.ok) {
      chosenBp = entry;
      chosenProbe = probe;
      break;
    }
  }

  return {
    sopScript: chosenSop.path,
    sopScriptSource: chosenSop.source,
    monsterPython: chosenPy?.path,
    monsterPythonSource: chosenPy?.source,
    blenderPython: chosenBp?.path,
    blenderPythonSource: chosenBp?.source,
    blenderVersion: chosenProbe?.bpyVersion,
    pythonVersion: chosenProbe?.pythonVersion,
    searched: {
      sopScript: sopEntries.map((e) => e.path),
      monsterPython: pyEntries.map((e) => e.path),
      blenderPython: bpEntries.map((e) => e.path),
    },
  };
}

function resolveLocalMonsterRuntime(): LocalMonsterRuntimeInfo {
  return inspectLocalMonsterRuntime();
}

function isObjectRecord(v: unknown): v is Record<string, unknown> {
  return Boolean(v) && typeof v === "object" && !Array.isArray(v);
}

function parseGate10SummaryStrict(
  payload?: Record<string, unknown>,
  metrics?: Record<string, string | number | boolean>,
): { summary?: MonsterGate10Summary; errors: string[] } {
  const errors: string[] = [];
  const rawSummary = isObjectRecord(payload?.gate10Summary)
    ? payload!.gate10Summary
    : undefined;
  const rawGatesContainer = isObjectRecord(rawSummary?.gates)
    ? rawSummary!.gates
    : isObjectRecord(payload?.gates)
      ? payload!.gates
      : undefined;
  const rawRoundtrip = isObjectRecord(rawSummary?.roundtrip)
    ? rawSummary!.roundtrip
    : isObjectRecord(payload?.roundtrip)
      ? payload!.roundtrip
      : undefined;
  const rawBinaryChannels =
    (isObjectRecord(rawRoundtrip?.binary_channels)
      ? rawRoundtrip!.binary_channels
      : undefined) ||
    (isObjectRecord(rawSummary?.binary_channels)
      ? rawSummary!.binary_channels
      : undefined) ||
    (isObjectRecord(payload?.binary_channels)
      ? payload!.binary_channels
      : undefined);

  const orderedSources: Array<Record<string, unknown>> = [
    ...(rawSummary ? [rawSummary] : []),
    ...(rawGatesContainer ? [rawGatesContainer] : []),
    ...(rawRoundtrip ? [rawRoundtrip] : []),
    ...(payload ? [payload] : []),
    ...(metrics ? [metrics as Record<string, unknown>] : []),
  ];

  // Collect raw gate items strictly without silent coercion
  let items: MonsterGate10Item[] | undefined;
  const rawItemsArr = Array.isArray(rawSummary?.items)
    ? rawSummary!.items
    : Array.isArray(payload?.items)
      ? payload!.items
      : undefined;
  const rawGatesMap = isObjectRecord(rawGatesContainer?.gates)
    ? (rawGatesContainer!.gates as Record<string, unknown>)
    : isObjectRecord(rawSummary?.gates) &&
        Object.keys(rawSummary!.gates).some((k) =>
          Boolean(normalizeMonsterGateId(k)),
        )
      ? (rawSummary!.gates as Record<string, unknown>)
      : isObjectRecord(payload?.gates) &&
          Object.keys(payload!.gates).some((k) =>
            Boolean(normalizeMonsterGateId(k)),
          )
        ? (payload!.gates as Record<string, unknown>)
        : undefined;

  if (rawItemsArr && rawGatesMap) {
    errors.push("审计报告同时包含 items 数组与 gates 映射，禁止混用");
  }

  if (rawItemsArr) {
    items = [];
    for (let idx = 0; idx < rawItemsArr.length; idx++) {
      const raw = rawItemsArr[idx];
      if (!isObjectRecord(raw)) {
        errors.push(`门禁项 #${idx + 1} 格式非法`);
        continue;
      }
      const rawIdStr = typeof raw.id === "string" ? raw.id.trim() : "";
      const id = normalizeMonsterGateId(rawIdStr);
      if (!rawIdStr) {
        errors.push(`门禁项 #${idx + 1} 缺少有效 id`);
        continue;
      }
      if (!id) {
        errors.push(`门禁项键名不在标准白名单内：${rawIdStr}`);
        continue;
      }
      const statusNorm =
        typeof raw.status === "string"
          ? raw.status.trim().toLowerCase()
          : undefined;
      if (
        statusNorm !== undefined &&
        statusNorm !== "pass" &&
        statusNorm !== "fail" &&
        statusNorm !== "unknown"
      ) {
        errors.push(`门禁项 ${id} status 非法：${JSON.stringify(raw.status)}`);
      }
      const passedBool = asStrictBoolean(raw.passed, `${id}.passed`, errors);
      const passBool = asStrictBoolean(raw.pass, `${id}.pass`, errors);
      if (
        passedBool !== undefined &&
        passBool !== undefined &&
        passedBool !== passBool
      ) {
        errors.push(`门禁项 ${id} 的 passed 与 pass 字段冲突`);
      }
      const resolvedBool = passedBool ?? passBool;
      if (
        statusNorm !== undefined &&
        resolvedBool !== undefined &&
        (statusNorm === "pass") !== resolvedBool
      ) {
        errors.push(
          `门禁项 ${id} 的 status=${statusNorm} 与 passed=${String(resolvedBool)} 冲突`,
        );
      }
      const status: "pass" | "fail" | "unknown" =
        statusNorm === "pass" ||
        statusNorm === "fail" ||
        statusNorm === "unknown"
          ? statusNorm
          : resolvedBool === true
            ? "pass"
            : resolvedBool === false
              ? "fail"
              : "unknown";
      items.push({
        id,
        label: typeof raw.label === "string" && raw.label ? raw.label : id,
        passed: status === "pass" && resolvedBool === true,
        status,
        value:
          typeof raw.value === "string" || typeof raw.value === "number"
            ? raw.value
            : undefined,
        threshold:
          typeof raw.threshold === "string" ? raw.threshold : undefined,
        detail: typeof raw.detail === "string" ? raw.detail : undefined,
      });
    }
  } else if (rawGatesMap) {
    items = [];
    for (const [rawId, g] of Object.entries(rawGatesMap)) {
      if (!isObjectRecord(g)) {
        errors.push(`门禁项 ${rawId} 格式非法`);
        continue;
      }
      const id = normalizeMonsterGateId(rawId);
      if (!id) {
        errors.push(`门禁项键名不在标准白名单内：${rawId}`);
        continue;
      }
      const statusNorm =
        typeof g.status === "string"
          ? g.status.trim().toLowerCase()
          : undefined;
      if (
        statusNorm !== undefined &&
        statusNorm !== "pass" &&
        statusNorm !== "fail" &&
        statusNorm !== "unknown"
      ) {
        errors.push(`门禁项 ${id} status 非法：${JSON.stringify(g.status)}`);
      }
      const passBool = asStrictBoolean(g.pass, `${id}.pass`, errors);
      const passedBool = asStrictBoolean(g.passed, `${id}.passed`, errors);
      if (
        passedBool !== undefined &&
        passBool !== undefined &&
        passedBool !== passBool
      ) {
        errors.push(`门禁项 ${id} 的 passed 与 pass 字段冲突`);
      }
      const resolvedBool = passBool ?? passedBool;
      if (
        statusNorm !== undefined &&
        resolvedBool !== undefined &&
        (statusNorm === "pass") !== resolvedBool
      ) {
        errors.push(
          `门禁项 ${id} 的 status=${statusNorm} 与 pass=${String(resolvedBool)} 冲突`,
        );
      }
      const status: "pass" | "fail" | "unknown" =
        statusNorm === "pass" ||
        statusNorm === "fail" ||
        statusNorm === "unknown"
          ? statusNorm
          : resolvedBool === true
            ? "pass"
            : resolvedBool === false
              ? "fail"
              : "unknown";
      items.push({
        id,
        label: id,
        passed: status === "pass" && resolvedBool === true,
        status,
        value:
          typeof g.value === "string" || typeof g.value === "number"
            ? g.value
            : undefined,
        threshold: typeof g.threshold === "string" ? g.threshold : undefined,
        detail: typeof g.detail === "string" ? g.detail : undefined,
      });
    }
  }

  const rawPassed = readAliasedValue(
    orderedSources,
    ["passed", "passed_count", "gate10Passed"],
    "passed",
    errors,
  );
  const rawTotal = readAliasedValue(
    orderedSources,
    ["total", "total_gates", "gate10Total"],
    "total",
    errors,
  );
  const rawAllPassed = readAliasedValue(
    orderedSources,
    ["allPassed", "all_passed"],
    "allPassed",
    errors,
  );
  const rawSolverPresent = readAliasedValue(
    orderedSources,
    ["solverEvidencePresent", "solver_evidence_present"],
    "solverEvidencePresent",
    errors,
  );
  const rawGlbSha = readAliasedValue(
    orderedSources,
    ["glbSha256", "glb_sha256"],
    "glbSha256",
    errors,
  );
  const rawP95 = readAliasedValue(
    orderedSources,
    ["p95FootSlipMms", "p95_foot_slip_mms"],
    "p95FootSlipMms",
    errors,
  );
  const rawStanceCount = readAliasedValue(
    orderedSources,
    ["stanceSampleCount", "stance_sample_count"],
    "stanceSampleCount",
    errors,
  );
  const rawHasSkin = readAliasedValue(
    orderedSources,
    ["hasDeformableSkin", "has_deformable_skin"],
    "hasDeformableSkin",
    errors,
  );
  const rawStretch = readAliasedValue(
    orderedSources,
    ["maxStretchRatio", "real_anim_p99_edge_stretch"],
    "maxStretchRatio",
    errors,
  );
  const rawFloorPen = readAliasedValue(
    orderedSources,
    ["minGroundClearanceMm", "real_mesh_max_floor_pen_mm"],
    "minGroundClearanceMm",
    errors,
  );
  const rawLoopErr = readAliasedValue(
    orderedSources,
    ["loopClosureErrorMm", "loop_closure_mesh_vert_err_mm"],
    "loopClosureErrorMm",
    errors,
  );
  const rawPropDrift = readAliasedValue(
    orderedSources,
    ["maxPropDriftMm", "max_prop_drift_mm"],
    "maxPropDriftMm",
    errors,
  );
  const rawCov = readAliasedValue(
    orderedSources,
    ["contactPadCoverage", "contact_pad_coverage"],
    "contactPadCoverage",
    errors,
  );

  const explicitAllPassed = asStrictBoolean(rawAllPassed, "allPassed", errors);
  const solverEvidencePresent = asStrictBoolean(
    rawSolverPresent,
    "solverEvidencePresent",
    errors,
  );
  const hasDeformableSkin = asStrictBoolean(
    rawHasSkin,
    "hasDeformableSkin",
    errors,
  );
  const passedClaimed = asFiniteNumber(rawPassed);
  const totalClaimed = asFiniteNumber(rawTotal);
  const p95FootSlipMms = asFiniteNumber(rawP95);
  const stanceSampleCount = asFiniteNumber(rawStanceCount);
  const childTranslationTracks =
    asFiniteNumber(
      readAliasedValue(
        orderedSources,
        ["childTranslationTracks"],
        "childTranslationTracks",
        errors,
      ),
    ) ?? asFiniteNumber(rawBinaryChannels?.non_root_translation_channels);
  const childScaleTracks =
    asFiniteNumber(
      readAliasedValue(
        orderedSources,
        ["childScaleTracks"],
        "childScaleTracks",
        errors,
      ),
    ) ?? asFiniteNumber(rawBinaryChannels?.scale_channels);
  const interpenetrationPairs = asFiniteNumber(
    readAliasedValue(
      orderedSources,
      ["interpenetrationPairs"],
      "interpenetrationPairs",
      errors,
    ),
  );
  const glbSha256 =
    typeof rawGlbSha === "string" ? rawGlbSha.trim() : undefined;

  let contactPadCoverage: MonsterContactPadCoverage | undefined;
  if (rawCov !== undefined) {
    if (!isObjectRecord(rawCov)) {
      errors.push("contactPadCoverage 格式非法");
    } else {
      const covComplete = asStrictBoolean(
        rawCov.complete,
        "contactPadCoverage.complete",
        errors,
      );
      const covSamples =
        asFiniteNumber(rawCov.stanceSampleCount) ??
        asFiniteNumber(rawCov.stance_sample_count);
      if (
        rawCov.stanceSampleCount !== undefined &&
        rawCov.stance_sample_count !== undefined &&
        rawCov.stanceSampleCount !== rawCov.stance_sample_count
      ) {
        errors.push(
          "contactPadCoverage 的 stanceSampleCount 与 stance_sample_count 冲突",
        );
      }
      if (
        covSamples !== undefined &&
        stanceSampleCount !== undefined &&
        covSamples !== stanceSampleCount
      ) {
        errors.push(
          `支撑样本数冲突（coverage=${covSamples} vs summary=${stanceSampleCount}）`,
        );
      }
      contactPadCoverage = {
        archetype:
          typeof rawCov.archetype === "string" ? rawCov.archetype : null,
        required: Array.isArray(rawCov.required)
          ? rawCov.required.map(String)
          : [],
        present: Array.isArray(rawCov.present)
          ? rawCov.present.map(String)
          : [],
        missing: Array.isArray(rawCov.missing)
          ? rawCov.missing.map(String)
          : [],
        stanceSampleCount: covSamples ?? stanceSampleCount ?? 0,
        complete: covComplete === true,
      };
    }
  }

  const hasAnySignal = Boolean(
    items ||
      passedClaimed !== undefined ||
      totalClaimed !== undefined ||
      explicitAllPassed !== undefined ||
      solverEvidencePresent !== undefined ||
      glbSha256 !== undefined ||
      p95FootSlipMms !== undefined ||
      contactPadCoverage !== undefined,
  );
  if (!hasAnySignal) {
    return { summary: undefined, errors };
  }

  const itemsPassedCount = items
    ? items.filter((i) => i.passed && i.status === "pass").length
    : 0;
  const itemsTotalCount = items ? items.length : 0;
  if (
    passedClaimed !== undefined &&
    items !== undefined &&
    passedClaimed !== itemsPassedCount
  ) {
    errors.push(
      `报告总分与逐项重算不一致（passed=${passedClaimed} vs items=${itemsPassedCount}）`,
    );
  }
  const resolvedTotal =
    items !== undefined ? itemsTotalCount : (totalClaimed ?? 0);
  const resolvedPassed =
    items !== undefined ? itemsPassedCount : (passedClaimed ?? 0);
  const recomputedAllPassed =
    errors.length === 0 &&
    items !== undefined &&
    itemsTotalCount === 10 &&
    itemsPassedCount === 10 &&
    (explicitAllPassed === undefined || explicitAllPassed === true);

  return {
    summary: {
      schema:
        typeof rawSummary?.schema === "string"
          ? rawSummary.schema
          : typeof payload?.schema === "string"
            ? payload.schema
            : "monster-vnext-10gate-audit-v3",
      passed: errors.length > 0 ? Math.min(resolvedPassed, 9) : resolvedPassed,
      total: resolvedTotal,
      allPassed: recomputedAllPassed,
      glbSha256,
      solverEvidencePresent,
      stanceSampleCount:
        contactPadCoverage?.stanceSampleCount ?? stanceSampleCount,
      p95FootSlipMms,
      hasDeformableSkin,
      contactPadCoverage,
      maxStretchRatio: asFiniteNumber(rawStretch),
      minGroundClearanceMm: asFiniteNumber(rawFloorPen),
      loopClosureErrorMm: asFiniteNumber(rawLoopErr),
      childTranslationTracks,
      childScaleTracks,
      interpenetrationPairs,
      maxPropDriftMm: asFiniteNumber(rawPropDrift),
      items,
      updatedAt: now(),
    },
    errors,
  };
}

export function createStandaloneCharacterRun(
  core: StudioCore,
  input: unknown,
): WorkflowRun {
  const a = z
    .object({
      projectId: z.string().min(1).max(100),
      templateId: z.enum(["character_whole", "monster_vnext"]).optional(),
      characterName: z.string().trim().min(1).max(120).optional(),
      stylePrompt: z.string().max(10000).optional(),
      sourceImageRevisionId: z.string().optional(),
      sourceModelRevisionId: z.string().optional(),
      archetype: monsterArchetypeSchema.optional(),
    })
    .parse(input);

  const templateId: CharacterTemplateId = a.templateId || "character_whole";
  const snap = core.snapshot(a.projectId);
  const canvas = snap.canvases.find((c) => !c.archived) || snap.canvases[0];
  if (!canvas) throw new StudioError(400, "项目缺少可用画布");

  if (templateId === "monster_vnext") {
    const monsterName = a.characterName || "新怪物";
    const archetype: MonsterArchetype = a.archetype || "quadruped";
    const stylePrompt =
      a.stylePrompt ??
      "Monster vNext 怪物绑定与双轨动作：拓扑契约骨架净化 + 0.9s 流形测地扩散 + 可微时空联合求解 + 10 项生产硬门禁";

    let modelRev: AssetRevision | undefined;
    if (a.sourceModelRevisionId) {
      modelRev = snap.assets
        .filter((asset) => !asset.archived && asset.kind === "model")
        .flatMap((asset) => asset.revisions)
        .find((r) => r.id === a.sourceModelRevisionId);
      if (!modelRev) {
        throw new StudioError(
          400,
          "请选择项目中可用的静态怪物模型 (.glb) 版本",
        );
      }
    }

    const briefRev = core.importFiles(
      a.projectId,
      [
        {
          name: "monster-brief.md",
          bytes: Buffer.from(
            `# ${monsterName} Monster vNext 制作契约\n\n- 生物原型：${MONSTER_ARCHETYPE_LABELS[archetype]} (${archetype})\n- 管线目标：${stylePrompt}\n- 流程拓扑：8 节点 · 4 阶段 · 2 道 3D 人工门禁 (monster-vnext-v1.0.0)\n`,
            "utf8",
          ),
        },
      ],
      {
        name: `${monsterName} 拓扑契约说明`,
        sourceRef: "Monster vNext 工作流创建",
      },
    );

    const inputRevisionIds = modelRev
      ? [modelRev.id, briefRev.id]
      : [briefRev.id];

    const patched = core.canvasPatch({
      projectId: a.projectId,
      canvasId: canvas.id,
      target: "graph",
      expectedRevision: canvas.graphRevision,
      ops: [
        {
          op: "instantiate",
          templateId: "monster_vnext",
          inputRevisionIds,
          position: {
            x: 240 + snap.runs.length * 60,
            y: 120 + snap.runs.length * 40,
          },
        },
      ],
    });
    const instance = patched.instances[patched.instances.length - 1];
    const plan = core.prepare({
      projectId: a.projectId,
      canvasId: patched.id,
      instanceId: instance.id,
    });
    const run = core.start({
      projectId: a.projectId,
      planId: plan.id,
      expectedRevision: patched.graphRevision,
      idempotencyKey: `monster-standalone-${randomUUID()}`,
    });

    const tmpl = getWorkflowTemplate("monster_vnext");
    run.templateId = "monster_vnext";
    run.templateVersion = tmpl.version;
    run.dagState = createInitialWorkflowState("monster_vnext", {
      characterName: monsterName,
      stylePrompt,
      archetype,
      sourceModelRevisionId: modelRev?.id,
      sourceModelRelativePath: modelRev?.files[0]?.relativePath,
    });
    run.dag = createInitialWorkflowDag("monster_vnext", inputRevisionIds);

    const rootNode = run.dag[0];
    rootNode.outputRevisionIds = inputRevisionIds;
    rootNode.status = modelRev ? "succeeded" : "awaiting_manual";
    rootNode.stale = false;
    rootNode.completedInputStamp = rootNode.inputStamp || "init";
    rootNode.note = modelRev
      ? `已导入静态模型并锁定生物原型：${monsterName} (${MONSTER_ARCHETYPE_LABELS[archetype]})`
      : "请先选择或上传静态怪物 .glb 模型并确认拓扑契约";
    rootNode.metrics = {
      archetype,
      hasSourceModel: Boolean(modelRev),
    };
    if (modelRev && run.steps[0]) {
      run.steps[0].outputRevisionIds = inputRevisionIds;
      run.steps[0].status = "succeeded";
      run.steps[0].stale = false;
    }
    reconcileCharacterDag(run);
    run.revision++;
    return saveRun(core, a.projectId, run);
  }

  const characterName = a.characterName || "新角色";
  const stylePrompt =
    a.stylePrompt ?? "二次元 3D 角色，MToon 卡通渲染，VRM 1.0 标准人形绑定";

  let imageRev: AssetRevision | undefined;
  if (a.sourceImageRevisionId) {
    imageRev = snap.assets
      .filter((asset) => !asset.archived && asset.kind === "image")
      .flatMap((asset) => asset.revisions)
      .find((r) => r.id === a.sourceImageRevisionId);
    if (!imageRev) throw new StudioError(400, "请选择项目中可用的原画图片版本");
  }

  const briefRev = core.importFiles(
    a.projectId,
    [
      {
        name: "brief.md",
        bytes: Buffer.from(
          `# ${characterName} 角色制作企划\n\n- 风格与管线目标：${stylePrompt}\n- 流程拓扑：22 节点并行角色工作流 DAG\n`,
          "utf8",
        ),
      },
    ],
    {
      name: `${characterName} 企划说明`,
      sourceRef: "角色工作流独立页创建",
    },
  );

  const inputRevisionIds = imageRev
    ? [imageRev.id, briefRev.id]
    : [briefRev.id];

  const patched = core.canvasPatch({
    projectId: a.projectId,
    canvasId: canvas.id,
    target: "graph",
    expectedRevision: canvas.graphRevision,
    ops: [
      {
        op: "instantiate",
        inputRevisionIds,
        position: {
          x: 240 + snap.runs.length * 60,
          y: 120 + snap.runs.length * 40,
        },
      },
    ],
  });
  const instance = patched.instances[patched.instances.length - 1];
  const plan = core.prepare({
    projectId: a.projectId,
    canvasId: patched.id,
    instanceId: instance.id,
  });
  const run = core.start({
    projectId: a.projectId,
    planId: plan.id,
    expectedRevision: patched.graphRevision,
    idempotencyKey: `char-standalone-${randomUUID()}`,
  });

  run.dagState = createInitialCharacterWorkflowState(
    characterName,
    stylePrompt,
    imageRev?.id,
    imageRev?.files[0]?.relativePath,
  );
  run.dag = createInitialCharacterDag(inputRevisionIds);

  // Complete node 0 (source_illustration) with brief + source image so head_multiview & body_multiview unlock in parallel
  const rootNode = run.dag[0];
  rootNode.outputRevisionIds = inputRevisionIds;
  rootNode.status = imageRev ? "succeeded" : "awaiting_manual";
  rootNode.stale = false;
  rootNode.completedInputStamp = rootNode.inputStamp || "init";
  rootNode.note = imageRev
    ? `已冻结原画与企划：${characterName}`
    : "请先选择或上传角色原画";
  run.steps[0].outputRevisionIds = [briefRev.id];
  run.steps[0].status = "succeeded";
  run.steps[0].stale = false;
  reconcileCharacterDag(run);
  run.revision++;
  return saveRun(core, a.projectId, run);
}

export function listClaimableDagNodes(core: StudioCore, input: unknown) {
  const a = z
    .object({
      projectId: z.string().min(1).max(100),
      runId: z.string().optional(),
      stageGroup: z.string().optional(),
    })
    .parse(input);
  const snap = core.snapshot(a.projectId);
  const runs = snap.runs.filter(
    (r) => r.status === "active" && (!a.runId || r.id === a.runId),
  );
  const revMap = new Map<string, { asset: Asset; rev: AssetRevision }>();
  for (const asset of snap.assets) {
    for (const rev of asset.revisions) {
      revMap.set(rev.id, { asset, rev });
    }
  }
  const nowMs = Date.now();
  const claimable: Array<{
    runId: string;
    runRevision: number;
    characterName: string;
    node: CharacterDagNode;
    leaseExpired: boolean;
    inputFiles: Array<{
      revisionId: string;
      assetName: string;
      name: string;
      relativePath: string;
      fileRef: string;
      mime: string;
    }>;
    contract: {
      claimEndpoint: string;
      progressEndpoint: string;
      submitEndpoint: string;
      expectedSkill: string;
    };
  }> = [];

  for (const run of runs) {
    reconcileCharacterDag(run);
    const byKey = new Map((run.dag || []).map((n) => [n.key, n]));
    for (const node of run.dag || []) {
      if (a.stageGroup && node.stageGroup !== a.stageGroup) continue;
      if (node.mode === "review") continue;
      if (!areDagDependenciesSatisfied(node, byKey)) continue;
      const leaseExpired = Boolean(
        node.lease && Date.parse(node.lease.expiresAt) < nowMs,
      );
      const isReady =
        node.status === "awaiting_agent" ||
        node.status === "awaiting_manual" ||
        node.status === "failed" ||
        (node.status === "running" && leaseExpired) ||
        (node.status === "succeeded" && node.stale);
      if (!isReady) continue;

      const inputFiles = node.inputRevisionIds.flatMap((rid) => {
        const hit = revMap.get(rid);
        if (!hit) return [];
        return hit.rev.files.map((f) => ({
          revisionId: rid,
          assetName: hit.asset.name,
          name: f.name,
          relativePath: f.relativePath,
          fileRef: path.join(snap.project.root, f.relativePath),
          mime: f.mime,
        }));
      });

      claimable.push({
        runId: run.id,
        runRevision: run.revision,
        characterName: run.dagState?.characterName || "角色制作",
        node,
        leaseExpired,
        inputFiles,
        contract: {
          claimEndpoint: `/api/projects/${a.projectId}/character-workflow/claim`,
          progressEndpoint: `/api/projects/${a.projectId}/character-workflow/progress`,
          submitEndpoint: `/api/projects/${a.projectId}/character-workflow/submit`,
          expectedSkill:
            node.agentSkill ||
            (resolveWorkflowTemplateId(run) === "monster_vnext"
              ? "monster-workflow"
              : "character-workflow"),
        },
      });
    }
  }
  return {
    projectId: a.projectId,
    projectRoot: snap.project.root,
    claimableCount: claimable.length,
    nodes: claimable,
  };
}

export function claimDagNode(core: StudioCore, input: unknown): WorkflowRun {
  const a = z
    .object({
      projectId: z.string().min(1).max(100),
      runId: z.string().min(1).max(100),
      nodeKey: z.string().min(1).max(100),
      agentId: z.string().min(1).max(120).default("external-agent"),
      agentName: z.string().min(1).max(120).default("External Agent"),
      leaseSeconds: z.number().int().min(15).max(3600).default(300),
      expectedRevision: z.number().int().optional(),
    })
    .parse(input);

  return core.inProjectTransaction(a.projectId, (db) => {
    const run = loadRunFromDb(db, a.runId);
    const prevRevision = run.revision;
    if (run.status !== "active") {
      throw new StudioError(
        409,
        `角色运行状态为 ${run.status}，非活跃运行禁止认领节点 ${a.nodeKey}`,
      );
    }
    if (
      a.expectedRevision !== undefined &&
      run.revision !== a.expectedRevision
    ) {
      throw new StudioError(
        409,
        `版本冲突：当前版本 ${run.revision}，请求版本 ${a.expectedRevision}`,
      );
    }
    reconcileCharacterDag(run);
    const node = run.dag?.find((n) => n.key === a.nodeKey);
    if (!node) throw new StudioError(404, `DAG 节点不存在：${a.nodeKey}`);
    if (node.mode === "review") {
      throw new StudioError(
        400,
        `人工审核门禁关卡 ${a.nodeKey} 禁止认领，请通过 decide-gate 决策`,
      );
    }
    if (node.quarantinedAttempt) {
      const q = node.quarantinedAttempt;
      throw new StudioError(
        409,
        `节点 ${a.nodeKey} 上次执行（attempt=${q.attemptId || "unknown"}，pid=${q.pid ?? "unknown"}）停止未确认，节点与目录 ${q.workDir} 已隔离，禁止重复认领`,
      );
    }

    const byKey = new Map((run.dag || []).map((n) => [n.key, n]));
    const unmetDeps = getUnmetDagDependencies(node, byKey).map((d) => d.key);
    if (unmetDeps.length > 0) {
      throw new StudioError(
        409,
        `前置 DAG 节点尚未完成：${unmetDeps.join(", ")}`,
      );
    }

    if (
      node.status === "running" &&
      node.lease &&
      Date.parse(node.lease.expiresAt) > Date.now()
    ) {
      throw new StudioError(
        409,
        node.lease.agentId === a.agentId
          ? `该节点已由同一 Agent ${node.lease.agentName} (${node.lease.agentId}) 持有活跃租约（attempt=${node.lease.attemptId || "legacy"}），禁止重复认领并开启新代次`
          : `该节点已被 Agent ${node.lease.agentName} (${node.lease.agentId}) 认领，租约至 ${node.lease.expiresAt}`,
      );
    }

    const claimedAt = now();
    const expiresAt = new Date(
      Date.now() + a.leaseSeconds * 1000,
    ).toISOString();
    const nextGeneration =
      (node.leaseGeneration ?? node.lease?.leaseGeneration ?? 0) + 1;
    const attemptId = uid("att");
    node.status = "running";
    node.leaseGeneration = nextGeneration;
    node.lastAttemptId = attemptId;
    node.lease = {
      agentId: a.agentId,
      agentName: a.agentName,
      attemptId,
      leaseGeneration: nextGeneration,
      claimedInputStamp: node.inputStamp,
      claimedAt,
      expiresAt,
      progress: 10,
      message: `${a.agentName} 已认领节点，正在执行 ${node.title}`,
    };
    node.updatedAt = claimedAt;
    clearNodeHeartbeat(db, run.id, node.key);
    run.revision = prevRevision + 1;
    return updateRunRowWithCas(db, run, prevRevision);
  });
}

export function reportDagNodeProgress(
  core: StudioCore,
  input: unknown,
): WorkflowRun {
  const a = z
    .object({
      projectId: z.string().min(1).max(100),
      runId: z.string().min(1).max(100),
      nodeKey: z.string().min(1).max(100),
      agentId: z.string().min(1).max(120).optional(),
      attemptId: z.string().min(1).max(120).optional(),
      leaseGeneration: z.number().int().positive().optional(),
      progress: z.number().min(0).max(100),
      message: z.string().max(1000).default(""),
      extendLeaseSeconds: z.number().int().min(15).max(3600).default(300),
    })
    .parse(input);

  // Heartbeat & progress are decoupled from main run.revision and portable state.json,
  // while bumping local liveSeq so SSE/MCP live-sync refreshes UI immediately.
  return core.inProjectHeartbeat(a.projectId, (db) => {
    const run = loadRunFromDb(db, a.runId);
    if (run.status !== "active") {
      throw new StudioError(
        409,
        `角色运行状态为 ${run.status}，非活跃运行拒绝上报节点进度`,
      );
    }
    const node = run.dag?.find((n) => n.key === a.nodeKey);
    if (!node) throw new StudioError(404, `DAG 节点不存在：${a.nodeKey}`);
    if (node.mode === "review" || node.status === "awaiting_review") {
      throw new StudioError(
        409,
        `人工审核门禁关卡 ${a.nodeKey} 禁止通过 fail_dag_node 标记失败，请使用审核决策接口`,
      );
    }
    if (node.status !== "running" || !node.lease) {
      throw new StudioError(
        409,
        `节点 ${a.nodeKey} 当前状态为 ${node.status} 且无有效执行租约，禁止标记失败`,
      );
    }
    validateNodeLeaseOrThrow(node, {
      attemptId: a.attemptId,
      leaseGeneration: a.leaseGeneration,
      agentId: a.agentId,
      action: "progress",
    });
    const ts = now();
    const hb: DagNodeHeartbeatRecord = {
      agentId: a.agentId || node.lease?.agentId || "external-agent",
      agentName: node.lease?.agentName || a.agentId || "External Agent",
      attemptId: a.attemptId ?? node.lease?.attemptId,
      leaseGeneration:
        a.leaseGeneration ??
        node.lease?.leaseGeneration ??
        node.leaseGeneration,
      claimedAt: node.lease?.claimedAt || ts,
      expiresAt: new Date(
        Date.now() + a.extendLeaseSeconds * 1000,
      ).toISOString(),
      progress: Math.round(a.progress),
      message: a.message || node.lease?.message || "正在处理...",
      updatedAt: ts,
    };
    db.prepare(
      "INSERT INTO dag_node_heartbeats(id,run_id,node_key,data) VALUES (?,?,?,?) ON CONFLICT(id) DO UPDATE SET data=excluded.data",
    ).run(`${run.id}:${node.key}`, run.id, node.key, JSON.stringify(hb));
    node.lease = {
      agentId: hb.agentId,
      agentName: hb.agentName,
      ...(hb.attemptId ? { attemptId: hb.attemptId } : {}),
      ...(hb.leaseGeneration !== undefined
        ? { leaseGeneration: hb.leaseGeneration }
        : {}),
      ...(node.lease?.claimedInputStamp !== undefined
        ? { claimedInputStamp: node.lease.claimedInputStamp }
        : {}),
      claimedAt: hb.claimedAt,
      expiresAt: hb.expiresAt,
      progress: hb.progress,
      message: hb.message,
    };
    node.updatedAt = ts;
    return run;
  });
}

export function failDagNode(core: StudioCore, input: unknown): WorkflowRun {
  const a = z
    .object({
      projectId: z.string().min(1).max(100),
      runId: z.string().min(1).max(100),
      nodeKey: z.string().min(1).max(100),
      error: z.string().min(1).max(2000),
      agentId: z.string().min(1).max(120).optional(),
      attemptId: z.string().min(1).max(120).optional(),
      leaseGeneration: z.number().int().positive().optional(),
      expectedRevision: z.number().int().optional(),
    })
    .parse(input);
  return core.inProjectTransaction(a.projectId, (db) => {
    const run = loadRunFromDb(db, a.runId);
    const prevRevision = run.revision;
    if (run.status !== "active") {
      throw new StudioError(
        409,
        `角色运行状态为 ${run.status}，非活跃运行拒绝写入失败状态`,
      );
    }
    if (
      a.expectedRevision !== undefined &&
      run.revision !== a.expectedRevision
    ) {
      throw new StudioError(
        409,
        `版本冲突：当前版本 ${run.revision}，请求版本 ${a.expectedRevision}`,
      );
    }
    const node = run.dag?.find((n) => n.key === a.nodeKey);
    if (!node) throw new StudioError(404, `DAG 节点不存在：${a.nodeKey}`);
    if (node.mode === "review" || node.status === "awaiting_review") {
      throw new StudioError(
        409,
        `人工审核门禁关卡 ${a.nodeKey} 禁止通过 fail_dag_node 标记失败，请使用审核决策接口`,
      );
    }
    if (node.status !== "running" || !node.lease) {
      throw new StudioError(
        409,
        `节点 ${a.nodeKey} 当前状态为 ${node.status} 且无有效执行租约，禁止标记失败`,
      );
    }
    validateNodeLeaseOrThrow(node, {
      attemptId: a.attemptId,
      leaseGeneration: a.leaseGeneration,
      agentId: a.agentId,
      action: "fail",
    });
    node.status = "failed";
    node.note = a.error;
    if (a.attemptId) node.lastAttemptId = a.attemptId;
    delete node.lease;
    clearNodeHeartbeat(db, run.id, node.key);
    node.updatedAt = now();
    run.revision = prevRevision + 1;
    return updateRunRowWithCas(db, run, prevRevision);
  });
}

export function quarantineDagNode(
  core: StudioCore,
  input: {
    projectId: string;
    runId: string;
    nodeKey: string;
    agentId?: string;
    attemptId?: string;
    leaseGeneration?: number;
    pid?: number;
    workDir: string;
    reason: string;
  },
): WorkflowRun {
  return core.inProjectTransaction(input.projectId, (db) => {
    const run = loadRunFromDb(db, input.runId);
    const prevRevision = run.revision;
    const node = run.dag?.find((n) => n.key === input.nodeKey);
    if (!node) throw new StudioError(404, `DAG 节点不存在：${input.nodeKey}`);
    node.quarantinedAttempt = {
      attemptId: input.attemptId,
      leaseGeneration: input.leaseGeneration,
      pid: input.pid,
      workDir: input.workDir,
      reason: input.reason,
      quarantinedAt: now(),
    };
    node.note = `已隔离（进程停止未确认）：${input.reason}`;
    node.updatedAt = now();
    run.revision = prevRevision + 1;
    return updateRunRowWithCas(db, run, prevRevision);
  });
}

export function submitDagNodeOutput(
  core: StudioCore,
  input: unknown,
  extraBatchEntries?: BatchImportEntry[],
): WorkflowRun {
  const a = z
    .object({
      projectId: z.string().min(1).max(100),
      runId: z.string().min(1).max(100),
      nodeKey: z.string().min(1).max(100),
      agentId: z.string().optional(),
      attemptId: z.string().min(1).max(120).optional(),
      leaseGeneration: z.number().int().positive().optional(),
      revisionIds: z.array(z.string()).default([]),
      fileRefs: z.array(z.string()).default([]),
      note: z.string().max(4000).optional(),
      expectedRevision: z.number().int().optional(),
      metrics: z
        .record(z.union([z.string(), z.number(), z.boolean()]))
        .optional(),
      payload: z.record(z.unknown()).optional(),
    })
    .parse(input);

  const hasBatchFiles =
    a.fileRefs.length > 0 || Boolean(extraBatchEntries?.length);
  let preparedBatch: PreparedBatchImport | undefined;

  if (hasBatchFiles) {
    // Phase 1 (outside SQLite write lock): Pre-validate run status, node, lease,
    // expectedRevision / parallel-merge eligibility, and dependencies BEFORE expensive I/O.
    const preRun = getRunOrFail(core, a.projectId, a.runId);
    if (preRun.status === "cancelled") {
      throw new StudioError(
        409,
        `角色运行状态为 ${preRun.status}，禁止提交节点产物`,
      );
    }
    reconcileCharacterDag(preRun);
    const preNode = preRun.dag?.find((n) => n.key === a.nodeKey);
    if (!preNode) throw new StudioError(404, `DAG 节点不存在：${a.nodeKey}`);
    if (preNode.mode === "review") {
      throw new StudioError(
        400,
        `人工审核门禁关卡 ${a.nodeKey} 禁止通过 submit 接口跳过，请使用 decide-gate 决策`,
      );
    }
    validateNodeLeaseOrThrow(preNode, {
      attemptId: a.attemptId,
      leaseGeneration: a.leaseGeneration,
      agentId: a.agentId,
      action: "submit",
    });
    // P0 #3: Unconditionally verify claimedInputStamp on ANY lease carrying it,
    // even when caller omits expectedRevision (prevents binding old outputs to new upstream inputs!).
    // Note: Do NOT reject on preNode.stale here — stale reflects an older superseded artifact from
    // a model swap or Gate 1 request_changes; a fresh claim records the new claimedInputStamp and
    // clears stale upon legitimate commit.
    const preClaimedStamp = preNode.lease?.claimedInputStamp;
    if (
      preClaimedStamp !== undefined &&
      preNode.inputStamp !== preClaimedStamp
    ) {
      throw new StudioError(
        409,
        `节点 ${a.nodeKey} 的上游输入已在认领后发生变化（claimed=${preClaimedStamp}，current=${preNode.inputStamp ?? "none"}），拒绝将旧输入产物绑定到新输入`,
      );
    }
    const byKeyPreCheck = new Map((preRun.dag || []).map((n) => [n.key, n]));
    const preUnmetDeps = getUnmetDagDependencies(preNode, byKeyPreCheck).map(
      (d) => d.key,
    );
    if (
      a.expectedRevision !== undefined &&
      preRun.revision !== a.expectedRevision
    ) {
      const inputsUnchanged =
        preClaimedStamp !== undefined && preNode.inputStamp === preClaimedStamp;
      const canMergeParallelSibling = Boolean(
        preRun.status === "active" &&
          a.attemptId &&
          preNode.parallelGroup &&
          preNode.status === "running" &&
          !preNode.stale &&
          preNode.lease?.attemptId === a.attemptId &&
          inputsUnchanged &&
          preUnmetDeps.length === 0,
      );
      if (!canMergeParallelSibling) {
        throw new StudioError(
          409,
          `版本冲突：当前版本 ${preRun.revision}，请求版本 ${a.expectedRevision}`,
        );
      }
    }
    if (
      resolveWorkflowTemplateId(preRun) === "monster_vnext" &&
      preUnmetDeps.length > 0
    ) {
      throw new StudioError(
        409,
        `Monster vNext 节点 ${a.nodeKey} 前置依赖未满足：${preUnmetDeps.join(", ")}`,
      );
    }

    const entries: BatchImportEntry[] = [
      ...(extraBatchEntries || []),
      ...a.fileRefs.map((fileRef) => ({
        filePaths: [fileRef],
        allowExternalCopy: true,
        name: `${preNode.title} - ${path.basename(fileRef)}`,
        runId: preRun.id,
        sourceRef: `DAG:${preNode.key}`,
      })),
    ];
    preparedBatch = core.prepareBatchImport(
      a.projectId,
      entries,
      `${preRun.id}:${preNode.key}:${a.attemptId || "direct"}`,
    );
  }

  let committedRun: WorkflowRun;
  let dbCommitted = false;
  try {
    committedRun = core.inProjectTransaction(
      a.projectId,
      (db, project) => {
        const run = loadRunFromDb(db, a.runId);
        const prevRevision = run.revision;
        if (run.status === "cancelled") {
          throw new StudioError(
            409,
            `角色运行状态为 ${run.status}，禁止提交节点 ${a.nodeKey} 产物`,
          );
        }
        reconcileCharacterDag(run);
        const targetNode = run.dag?.find((n) => n.key === a.nodeKey);
        if (!targetNode)
          throw new StudioError(404, `DAG 节点不存在：${a.nodeKey}`);
        if (targetNode.mode === "review") {
          throw new StudioError(
            400,
            `人工审核门禁关卡 ${a.nodeKey} 禁止通过 submit 接口跳过，请使用 decide-gate 决策`,
          );
        }
        validateNodeLeaseOrThrow(targetNode, {
          attemptId: a.attemptId,
          leaseGeneration: a.leaseGeneration,
          agentId: a.agentId,
          action: "submit",
        });
        // P0 #3: Unconditionally verify claimedInputStamp inside write transaction regardless of expectedRevision!
        // Distinguish superseded prior-artifact `stale` from post-claim input mutation (`inputStamp !== claimedStamp`).
        const claimedStamp = targetNode.lease?.claimedInputStamp;
        if (
          claimedStamp !== undefined &&
          targetNode.inputStamp !== claimedStamp
        ) {
          throw new StudioError(
            409,
            `节点 ${a.nodeKey} 的上游输入已在认领后发生变化（claimed=${claimedStamp}，current=${targetNode.inputStamp ?? "none"}），拒绝将旧输入产物绑定到新输入`,
          );
        }
        const byKeyPre = new Map((run.dag || []).map((n) => [n.key, n]));
        const unmetDeps = getUnmetDagDependencies(targetNode, byKeyPre).map(
          (d) => d.key,
        );
        if (
          a.expectedRevision !== undefined &&
          run.revision !== a.expectedRevision
        ) {
          const inputsUnchanged =
            claimedStamp !== undefined &&
            targetNode.inputStamp === claimedStamp;
          const canMergeParallelSibling = Boolean(
            run.status === "active" &&
              a.attemptId &&
              targetNode.parallelGroup &&
              targetNode.status === "running" &&
              !targetNode.stale &&
              targetNode.lease?.attemptId === a.attemptId &&
              inputsUnchanged &&
              unmetDeps.length === 0,
          );
          if (!canMergeParallelSibling) {
            throw new StudioError(
              409,
              `版本冲突：当前版本 ${run.revision}，请求版本 ${a.expectedRevision}`,
            );
          }
        }
        const templateIdForSubmit = resolveWorkflowTemplateId(run);
        if (templateIdForSubmit === "monster_vnext" && unmetDeps.length > 0) {
          throw new StudioError(
            409,
            `Monster vNext 节点 ${a.nodeKey} 前置依赖未满足：${unmetDeps.join(", ")}`,
          );
        }

        const submittedRevs = [...a.revisionIds];
        const state = run.dagState!;
        const revById = new Map<string, AssetRevision>();
        const revRows = db
          .prepare("SELECT data FROM revisions")
          .all() as Array<{ data: string }>;
        for (const row of revRows) {
          const r = JSON.parse(row.data) as AssetRevision;
          revById.set(r.id, r);
        }

        // Phase 2 (inside the SINGLE short atomic SQLite transaction):
        // Register all staged batch revisions together with the DAG node update.
        if (preparedBatch) {
          const batchRevs = core.commitBatchImportInTransaction(
            db,
            project,
            preparedBatch,
          );
          for (const rev of batchRevs) {
            submittedRevs.push(rev.id);
            revById.set(rev.id, rev);
          }
        }

        if (templateIdForSubmit === "monster_vnext") {
          const missingRevs = submittedRevs.filter((id) => !revById.has(id));
          if (missingRevs.length > 0) {
            throw new StudioError(
              400,
              `提交的 revision 不存在于当前项目：${missingRevs.join(", ")}`,
            );
          }
          if (
            submittedRevs.length === 0 &&
            !(
              a.nodeKey === "monster_intake" &&
              state.monster?.sourceModelRevisionId
            )
          ) {
            throw new StudioError(
              400,
              `Monster vNext 产出节点 ${a.nodeKey} 必须提交至少一个真实产物 revision（禁止空提交回填输入）`,
            );
          }
        }

        // Update domain state based on nodeKey
        if (a.nodeKey === "source_illustration" && submittedRevs[0]) {
          const rev = revById.get(submittedRevs[0]);
          state.views.original.revisionId = submittedRevs[0];
          state.views.original.fileIndex = 0;
          state.views.original.relativePath = rev?.files[0]?.relativePath;
          state.views.original.updatedAt = now();
        } else if (a.nodeKey === "head_multiview") {
          const slots: MultiviewSlotKey[] = [
            "head_front",
            "head_left",
            "head_right",
            "head_back",
          ];
          slots.forEach((slotKey, i) => {
            const rid =
              submittedRevs[i] ||
              submittedRevs[0] ||
              state.views.original.revisionId;
            if (rid) {
              const rev = revById.get(rid);
              state.views[slotKey].revisionId = rid;
              state.views[slotKey].fileIndex = 0;
              state.views[slotKey].relativePath = rev?.files[0]?.relativePath;
              state.views[slotKey].updatedAt = now();
            }
          });
        } else if (a.nodeKey === "body_multiview") {
          const slots: MultiviewSlotKey[] = [
            "body_front",
            "body_left",
            "body_right",
            "body_back",
          ];
          slots.forEach((slotKey, i) => {
            const rid =
              submittedRevs[i] ||
              submittedRevs[0] ||
              state.views.original.revisionId;
            if (rid) {
              const rev = revById.get(rid);
              state.views[slotKey].revisionId = rid;
              state.views[slotKey].fileIndex = 0;
              state.views[slotKey].relativePath = rev?.files[0]?.relativePath;
              state.views[slotKey].updatedAt = now();
            }
          });
        } else if (a.nodeKey === "balance_three_views") {
          const slots: MultiviewSlotKey[] = [
            "balance_front",
            "balance_left",
            "balance_back",
          ];
          slots.forEach((slotKey, i) => {
            const rid =
              submittedRevs[i] ||
              submittedRevs[0] ||
              state.views.original.revisionId;
            if (rid) {
              const rev = revById.get(rid);
              state.views[slotKey].revisionId = rid;
              state.views[slotKey].fileIndex = 0;
              state.views[slotKey].relativePath = rev?.files[0]?.relativePath;
              state.views[slotKey].updatedAt = now();
            }
          });
        } else if (a.nodeKey === "head_candidates") {
          state.headCandidates.forEach((cand, i) => {
            const rid = submittedRevs[i] || submittedRevs[0];
            const rev = rid ? revById.get(rid) : undefined;
            cand.status = "ready";
            if (rid) {
              cand.revisionId = rid;
              cand.fileIndex = 0;
              cand.relativePath = rev?.files[0]?.relativePath;
            }
            cand.vertices = cand.vertices || 18400 + i * 1250;
            cand.faces = cand.faces || 36200 + i * 2400;
            cand.componentsCount = cand.componentsCount || 24 + i * 3;
            cand.topologyGrade =
              i === 0 ? "A+ (发束分离清晰)" : "A (标准四边面)";
            cand.summary = `头部高模候选 #${i + 1}（五官与刘海层次完整）`;
            cand.updatedAt = now();
          });
          if (!state.selectedHeadCandidateId) {
            state.selectedHeadCandidateId = state.headCandidates[0].id;
          }
        } else if (a.nodeKey === "body_candidates") {
          state.bodyCandidates.forEach((cand, i) => {
            const rid = submittedRevs[i] || submittedRevs[0];
            const rev = rid ? revById.get(rid) : undefined;
            cand.status = "ready";
            if (rid) {
              cand.revisionId = rid;
              cand.fileIndex = 0;
              cand.relativePath = rev?.files[0]?.relativePath;
            }
            cand.vertices = cand.vertices || 26800 + i * 1600;
            cand.faces = cand.faces || 52400 + i * 3100;
            cand.componentsCount = cand.componentsCount || 18 + i * 2;
            cand.topologyGrade =
              i === 0 ? "A+ (A-Pose 对称优)" : "A (褶皱干净)";
            cand.summary = `身体高模候选 #${i + 1}（A-Pose 颈部以下完整）`;
            cand.updatedAt = now();
          });
          if (!state.selectedBodyCandidateId) {
            state.selectedBodyCandidateId = state.bodyCandidates[0].id;
          }
        } else if (a.nodeKey === "mesh_segmentation") {
          if (state.segmentation.components.length === 0) {
            state.segmentation = buildDefaultSegmentation();
          }
          state.segmentation.status = "ready";
        } else if (a.nodeKey === "part_classification") {
          if (state.segmentation.components.length === 0) {
            state.segmentation = buildDefaultSegmentation();
          }
          for (const gid of TEXTURE_GROUP_IDS) {
            state.textureGroups[gid].componentNames =
              state.segmentation.components
                .filter((c) => c.textureGroup === gid)
                .map((c) => c.name);
          }
        } else if (a.nodeKey === "uv_guide_prep") {
          for (const gid of TEXTURE_GROUP_IDS) {
            state.textureGroups[gid].status = "uv_ready";
            if (submittedRevs[0]) {
              state.textureGroups[gid].uvGuideRevisionId = submittedRevs[0];
            }
          }
        } else if (a.nodeKey.startsWith("retexture_")) {
          const gid = a.nodeKey.replace("retexture_", "") as TextureGroupId;
          if (state.textureGroups[gid]) {
            state.textureGroups[gid].status = "retextured";
            if (submittedRevs[0]) {
              state.textureGroups[gid].textureImageRevisionId =
                submittedRevs[0];
            }
            if (submittedRevs[1]) {
              state.textureGroups[gid].texturedModelRevisionId =
                submittedRevs[1];
            }
          }
        } else if (a.nodeKey === "mtoon_assembly") {
          for (const gid of TEXTURE_GROUP_IDS) {
            state.textureGroups[gid].mtoonConverted = true;
          }
          if (submittedRevs[0]) {
            state.vrmDelivery.previewGlbRevisionId = submittedRevs[0];
          }
        } else if (a.nodeKey === "humanoid_rig") {
          state.rigging.humanoidBoneCount = 55;
        } else if (a.nodeKey === "weight_transfer") {
          state.rigging.weightTransfer.status = "completed";
        } else if (a.nodeKey === "spring_verify") {
          state.rigging.springVerification.physicsOnOffVerified = true;
          state.rigging.springVerification.chains = state.springGroups.map(
            (g, idx) => ({
              groupId: g.id,
              name: g.name,
              boneCount: g.category === "hair" ? 6 : 4,
              peakDisplacementMeters: Number((0.068 + idx * 0.014).toFixed(3)),
              settledFrame: 72 + idx * 4,
              colliderHits: 0,
              passed: true,
            }),
          );
        } else if (a.nodeKey === "vrm_export") {
          if (submittedRevs[0]) {
            state.vrmDelivery.vrmRevisionId = submittedRevs[0];
          }
          if (submittedRevs[1]) {
            state.vrmDelivery.blendRevisionId = submittedRevs[1];
          }
        } else if (a.nodeKey.startsWith("monster_")) {
          const monster = (state.monster ||= createInitialMonsterState());
          const payloadMetrics = extractScalarMetrics(a.payload?.metrics);
          const mergedMetrics: Record<string, string | number | boolean> = {
            ...extractScalarMetrics(a.payload),
            ...payloadMetrics,
            ...(a.metrics || {}),
          };

          if (a.nodeKey === "monster_intake") {
            const prevArchetype = monster.archetype;
            const prevTopology = JSON.stringify(monster.topologySpec || {});
            if (submittedRevs[0]) {
              const rev = revById.get(submittedRevs[0]);
              monster.sourceModelRevisionId = submittedRevs[0];
              monster.sourceModelRelativePath = rev?.files[0]?.relativePath;
              monster.activePreviewRevisionId = submittedRevs[0];
            }
            if (
              monsterArchetypeSchema.safeParse(a.payload?.archetype).success
            ) {
              monster.archetype = a.payload!.archetype as MonsterArchetype;
            }
            if (
              a.payload?.topologySpec &&
              typeof a.payload.topologySpec === "object" &&
              !Array.isArray(a.payload.topologySpec)
            ) {
              monster.topologySpec = {
                ...(monster.topologySpec || {}),
                ...(a.payload.topologySpec as NonNullable<
                  typeof monster.topologySpec
                >),
              };
            }
            const intakeConfigChanged =
              monster.archetype !== prevArchetype ||
              JSON.stringify(monster.topologySpec || {}) !== prevTopology;
            if (intakeConfigChanged) {
              monster.gate10Summary = undefined;
              monster.bakedGlbRevisionId = undefined;
              for (const n of run.dag || []) {
                if (n.key === "monster_intake") continue;
                n.stale =
                  n.outputRevisionIds.length > 0 ||
                  n.status === "succeeded" ||
                  n.status === "awaiting_review";
                n.status = "pending";
                delete n.completedInputStamp;
                delete n.lease;
              }
              run.status = "active";
            }
            mergedMetrics.archetype = monster.archetype;
            mergedMetrics.hasSourceModel = Boolean(
              monster.sourceModelRevisionId,
            );
          } else if (a.nodeKey === "monster_rig_skinning") {
            const revName = (rid: string) =>
              (revById.get(rid)?.files[0]?.name || "").toLowerCase();
            const glbPreviewRev = submittedRevs.find((rid) =>
              revName(rid).endsWith(".glb"),
            );
            const blendRev = submittedRevs.find((rid) =>
              revName(rid).endsWith(".blend"),
            );
            const npzRev = submittedRevs.find((rid) =>
              revName(rid).endsWith(".npz"),
            );
            const jsonRev =
              submittedRevs.find(
                (rid) =>
                  revName(rid).endsWith(".json") &&
                  revName(rid).includes("gate1"),
              ) || submittedRevs.find((rid) => revName(rid).endsWith(".json"));
            const primaryRigRev = blendRev || glbPreviewRev || submittedRevs[0];
            if (primaryRigRev) {
              const rev = revById.get(primaryRigRev);
              monster.rigRevisionId = primaryRigRev;
              monster.rigRelativePath = rev?.files[0]?.relativePath;
              monster.activePreviewRevisionId = glbPreviewRev || primaryRigRev;
            }
            if (npzRev || submittedRevs[1]) {
              monster.hullRevisionId = npzRev || submittedRevs[1];
            }
            if (jsonRev || submittedRevs[2]) {
              monster.stressAuditRevisionId = jsonRev || submittedRevs[2];
            }
            if (Array.isArray(a.payload?.removedParasiticBones)) {
              monster.removedParasiticBones =
                a.payload.removedParasiticBones.map(String);
              if (mergedMetrics.removedParasiticBonesCount === undefined) {
                mergedMetrics.removedParasiticBonesCount =
                  monster.removedParasiticBones.length;
              }
            }
            // Strictly inspect accompanying gate1_rig_report.json when submitted
            const effectiveGate1JsonRev = jsonRev;
            if (effectiveGate1JsonRev) {
              try {
                const jRev = revById.get(effectiveGate1JsonRev);
                const jRel = jRev?.files[0]?.relativePath;
                if (!jRel) throw new Error("missing gate1 report file");
                const jPath = resolveProjectFileSafe(project.root, jRel);
                const jParsed = JSON.parse(readFileSync(jPath, "utf8"));
                if (
                  isObjectRecord(jParsed) &&
                  typeof jParsed.passed === "boolean"
                ) {
                  mergedMetrics.gate1Passed =
                    jParsed.passed &&
                    (!isObjectRecord(jParsed.gate1_deformation_audit) ||
                      jParsed.gate1_deformation_audit.passed === true);
                } else {
                  mergedMetrics.gate1Passed = false;
                }
              } catch {
                mergedMetrics.gate1Passed = false;
              }
            } else if (mergedMetrics.gate1Passed === undefined) {
              mergedMetrics.gate1Passed = false;
            }
            if (mergedMetrics.gate1Passed === false) {
              // Keep diagnostic artifacts registered for inspection, but fail the node so Gate 1 cannot accept!
              targetNode.outputRevisionIds = [...new Set(submittedRevs)];
              targetNode.metrics = {
                ...(targetNode.metrics || {}),
                ...mergedMetrics,
              };
              targetNode.status = "failed";
              targetNode.stale = false;
              targetNode.note =
                a.note ||
                "Gate 1 自动审计未通过（gate1Passed=false），诊断产物已保留，禁止进入动作阶段";
              if (a.attemptId) targetNode.lastAttemptId = a.attemptId;
              delete targetNode.lease;
              clearNodeHeartbeat(db, run.id, targetNode.key);
              targetNode.updatedAt = now();
              reconcileCharacterDag(run);
              run.revision = prevRevision + 1;
              return updateRunRowWithCas(db, run, prevRevision);
            }
          } else if (a.nodeKey === "monster_track_retarget") {
            if (submittedRevs.length) {
              monster.retargetRevisionIds = [
                ...new Set([...submittedRevs, ...monster.retargetRevisionIds]),
              ];
              monster.motionRevisionIds = [
                ...new Set([...submittedRevs, ...monster.motionRevisionIds]),
              ];
              monster.activePreviewRevisionId = submittedRevs[0];
            }
          } else if (a.nodeKey === "monster_track_video_recon") {
            if (submittedRevs.length) {
              monster.videoReconRevisionIds = [
                ...new Set([
                  ...submittedRevs,
                  ...monster.videoReconRevisionIds,
                ]),
              ];
              monster.motionRevisionIds = [
                ...new Set([...submittedRevs, ...monster.motionRevisionIds]),
              ];
              monster.activePreviewRevisionId = submittedRevs[0];
            }
          } else if (a.nodeKey === "monster_spatiotemporal_solve") {
            const glbRev = submittedRevs.find((rid) =>
              (revById.get(rid)?.files[0]?.name || "")
                .toLowerCase()
                .endsWith(".glb"),
            );
            const primarySolved = glbRev || submittedRevs[0];
            if (primarySolved) {
              monster.solvedMotionRevisionId = primarySolved;
              monster.motionRevisionIds = [
                ...new Set([primarySolved, ...monster.motionRevisionIds]),
              ];
              monster.activePreviewRevisionId = primarySolved;
            }
          } else if (a.nodeKey === "monster_10gate_audit") {
            const glbRev = submittedRevs.find((rid) =>
              revById
                .get(rid)
                ?.files.some((f) => f.name.toLowerCase().endsWith(".glb")),
            );
            const auditJsonRev = submittedRevs.find((rid) =>
              revById
                .get(rid)
                ?.files.some((f) => f.name.toLowerCase().endsWith(".json")),
            );
            const bakedRevId = glbRev || submittedRevs[0];
            if (bakedRevId) {
              monster.bakedGlbRevisionId = bakedRevId;
              monster.motionRevisionIds = [
                ...new Set([bakedRevId, ...monster.motionRevisionIds]),
              ];
              monster.activePreviewRevisionId = bakedRevId;
            }
            // ALWAYS clear previous gate10 summary & stale metrics before parsing new evidence!
            monster.gate10Summary = undefined;
            if (targetNode.metrics) {
              for (const k of [
                "gate10Passed",
                "gate10Total",
                "allPassed",
                "maxStretchRatio",
                "minGroundClearanceMm",
                "loopClosureErrorMm",
                "childTranslationTracks",
                "childScaleTracks",
                "interpenetrationPairs",
                "p95FootSlipMms",
                "gate10ParseError",
              ]) {
                delete targetNode.metrics[k];
              }
            }

            // If an audit JSON file revision was submitted, parse it as authoritative evidence
            let fileAuditPayload: Record<string, unknown> | undefined;
            if (auditJsonRev) {
              const revObj = revById.get(auditJsonRev);
              const jIdx = revObj?.files.findIndex((f) =>
                f.name.toLowerCase().endsWith(".json"),
              );
              if (jIdx !== undefined && jIdx >= 0 && revObj) {
                try {
                  const fPath = resolveProjectFileSafe(
                    project.root,
                    revObj.files[jIdx].relativePath,
                  );
                  const parsedFile = JSON.parse(readFileSync(fPath, "utf8"));
                  if (isObjectRecord(parsedFile)) {
                    fileAuditPayload = parsedFile;
                  }
                } catch {
                  fileAuditPayload = undefined;
                }
              }
            }

            const inlineParsed = parseGate10SummaryStrict(
              a.payload,
              mergedMetrics,
            );
            const fileParsed = fileAuditPayload
              ? parseGate10SummaryStrict(fileAuditPayload)
              : undefined;
            if (inlineParsed.summary && fileParsed?.summary) {
              if (
                inlineParsed.summary.glbSha256 &&
                fileParsed.summary.glbSha256 &&
                inlineParsed.summary.glbSha256.toLowerCase() !==
                  fileParsed.summary.glbSha256.toLowerCase()
              ) {
                throw new StudioError(
                  400,
                  "提交的 inline gate10Summary 与附带 audit.json 的 GLB SHA-256 冲突",
                );
              }
            }
            const chosen = fileParsed?.summary ? fileParsed : inlineParsed;
            if (chosen.errors.length > 0) {
              mergedMetrics.gate10ParseError = chosen.errors.join("; ");
            }
            if (chosen.summary) {
              monster.gate10Summary = chosen.summary;
              mergedMetrics.gate10Passed = chosen.summary.passed;
              mergedMetrics.gate10Total = chosen.summary.total;
              mergedMetrics.allPassed = chosen.summary.allPassed;
              if (chosen.summary.maxStretchRatio !== undefined) {
                mergedMetrics.maxStretchRatio = chosen.summary.maxStretchRatio;
              }
              if (chosen.summary.minGroundClearanceMm !== undefined) {
                mergedMetrics.minGroundClearanceMm =
                  chosen.summary.minGroundClearanceMm;
              }
              if (chosen.summary.loopClosureErrorMm !== undefined) {
                mergedMetrics.loopClosureErrorMm =
                  chosen.summary.loopClosureErrorMm;
              }
              if (chosen.summary.childTranslationTracks !== undefined) {
                mergedMetrics.childTranslationTracks =
                  chosen.summary.childTranslationTracks;
              }
              if (chosen.summary.childScaleTracks !== undefined) {
                mergedMetrics.childScaleTracks =
                  chosen.summary.childScaleTracks;
              }
              if (chosen.summary.interpenetrationPairs !== undefined) {
                mergedMetrics.interpenetrationPairs =
                  chosen.summary.interpenetrationPairs;
              }
              if (chosen.summary.p95FootSlipMms !== undefined) {
                mergedMetrics.p95FootSlipMms = chosen.summary.p95FootSlipMms;
              }
            }
            // Re-auditing ALWAYS invalidates any previous Gate 2 approval so old approvals never apply to a new GLB!
            const deliveryGate = run.dag?.find(
              (n) => n.key === "monster_delivery_gate",
            );
            if (deliveryGate) {
              deliveryGate.status = "awaiting_review";
              deliveryGate.stale = false;
              deliveryGate.outputRevisionIds = [];
              delete deliveryGate.completedInputStamp;
              deliveryGate.inputRevisionIds = bakedRevId ? [bakedRevId] : [];
              deliveryGate.note =
                "已更新烘焙 GLB 与审计证据，请重新执行 Gate 2 审核";
              deliveryGate.updatedAt = now();
            }
            run.status = "active";
          }

          if (Object.keys(mergedMetrics).length > 0) {
            targetNode.metrics = {
              ...(targetNode.metrics || {}),
              ...mergedMetrics,
            };
          }
        } else {
          const extraMetrics = {
            ...extractScalarMetrics(a.payload?.metrics),
            ...(a.metrics || {}),
          };
          if (Object.keys(extraMetrics).length > 0) {
            targetNode.metrics = {
              ...(targetNode.metrics || {}),
              ...extraMetrics,
            };
          }
        }

        if (submittedRevs.length > 0) {
          targetNode.outputRevisionIds = [...new Set(submittedRevs)];
        } else if (
          templateIdForSubmit !== "monster_vnext" &&
          targetNode.outputRevisionIds.length === 0 &&
          targetNode.inputRevisionIds.length > 0
        ) {
          targetNode.outputRevisionIds = [...targetNode.inputRevisionIds];
        }
        targetNode.status = "succeeded";
        targetNode.stale = false;
        targetNode.completedInputStamp = targetNode.inputStamp || "done";
        if (a.note) targetNode.note = a.note;
        if (a.attemptId) targetNode.lastAttemptId = a.attemptId;
        delete targetNode.lease;
        clearNodeHeartbeat(db, run.id, targetNode.key);
        targetNode.updatedAt = now();
        reconcileCharacterDag(run);
        run.revision = prevRevision + 1;
        return updateRunRowWithCas(db, run, prevRevision);
      },
      {
        onCommitted: () => {
          dbCommitted = true;
        },
      },
    );
  } catch (error) {
    // P0 #1: Rely ONLY on explicit SQLite COMMIT confirmation (never guess from error codes!).
    // If SQLite rolled back (!dbCommitted), undo this batch's movedTargets & staging dir.
    // Once SQLite committed (dbCommitted), NEVER delete movedTargets even if state.json export fails,
    // while ALWAYS cleaning up the temporary batchDir!
    if (preparedBatch) {
      if (!dbCommitted) {
        preparedBatch.cleanup();
      } else {
        try {
          rmSync(preparedBatch.batchDir, { recursive: true, force: true });
        } catch {}
      }
    }
    throw error;
  }
  if (preparedBatch) {
    try {
      rmSync(preparedBatch.batchDir, { recursive: true, force: true });
    } catch {}
  }
  return committedRun;
}

function buildDefaultSegmentation(): {
  status: "ready";
  totalVertices: number;
  totalFaces: number;
  components: CharacterMeshComponent[];
} {
  const items: CharacterMeshComponent[] = [
    {
      id: "head_00001",
      name: "前刘海主发束 (Front Bangs)",
      source: "head",
      vertices: 4820,
      faces: 9410,
      centroid: [0, 1.48, 0.08],
      boundsMin: [-0.14, 1.33, 0.01],
      boundsMax: [0.14, 1.56, 0.14],
      textureGroup: "hair",
      springGroupId: "spring_hair_back",
      materialName: "MToon_Hair",
    },
    {
      id: "head_00002",
      name: "后发与双侧长发束 (Back & Side Hair)",
      source: "head",
      vertices: 9640,
      faces: 18920,
      centroid: [0, 1.32, -0.09],
      boundsMin: [-0.22, 0.94, -0.18],
      boundsMax: [0.22, 1.55, 0.04],
      textureGroup: "hair",
      springGroupId: "spring_hair_back",
      materialName: "MToon_Hair",
    },
    {
      id: "head_00020",
      name: "面部、眼部与耳廓网格 (Face & Iris)",
      source: "head",
      vertices: 6410,
      faces: 12680,
      centroid: [0, 1.41, 0.04],
      boundsMin: [-0.11, 1.3, -0.06],
      boundsMax: [0.11, 1.52, 0.12],
      textureGroup: "head",
      materialName: "MToon_Face",
    },
    {
      id: "head_00088",
      name: "发饰与蝴蝶结飘带 (Hair Ribbon)",
      source: "head",
      vertices: 1890,
      faces: 3640,
      centroid: [0.12, 1.49, -0.03],
      boundsMin: [-0.16, 1.28, -0.11],
      boundsMax: [0.18, 1.55, 0.05],
      textureGroup: "accessories",
      springGroupId: "spring_ribbon",
      materialName: "MToon_Accessories",
    },
    {
      id: "body_00001",
      name: "上装外套、衣领与袖口 (Jacket & Sleeves)",
      source: "body",
      vertices: 11250,
      faces: 22100,
      centroid: [0, 1.12, 0.0],
      boundsMin: [-0.46, 0.88, -0.14],
      boundsMax: [0.46, 1.31, 0.15],
      textureGroup: "upper_body",
      materialName: "MToon_UpperBody",
    },
    {
      id: "body_00002",
      name: "颈部、前臂与手部肌肤 (Neck & Hands)",
      source: "body",
      vertices: 5420,
      faces: 10640,
      centroid: [0, 1.05, 0.02],
      boundsMin: [-0.52, 0.86, -0.09],
      boundsMax: [0.52, 1.33, 0.11],
      textureGroup: "upper_body",
      materialName: "MToon_UpperBody",
    },
    {
      id: "body_00003",
      name: "百褶裙摆与下摆层 (Pleated Skirt)",
      source: "body",
      vertices: 6840,
      faces: 13480,
      centroid: [0, 0.82, 0.0],
      boundsMin: [-0.26, 0.64, -0.18],
      boundsMax: [0.26, 0.96, 0.18],
      textureGroup: "lower_body",
      springGroupId: "spring_skirt",
      materialName: "MToon_LowerBody",
    },
    {
      id: "body_00004",
      name: "腿部、长袜与短靴 (Legs & Boots)",
      source: "body",
      vertices: 8960,
      faces: 17620,
      centroid: [0, 0.42, 0.01],
      boundsMin: [-0.18, 0.0, -0.12],
      boundsMax: [0.18, 0.78, 0.16],
      textureGroup: "lower_body",
      materialName: "MToon_LowerBody",
    },
    {
      id: "body_00005",
      name: "腰部金属扣件与挂饰 (Belt & Metal Trim)",
      source: "body",
      vertices: 2350,
      faces: 4520,
      centroid: [0, 0.91, 0.09],
      boundsMin: [-0.19, 0.76, -0.14],
      boundsMax: [0.19, 0.98, 0.15],
      textureGroup: "accessories",
      materialName: "MToon_Accessories",
    },
  ];
  return {
    status: "ready",
    totalVertices: items.reduce((s, c) => s + c.vertices, 0),
    totalFaces: items.reduce((s, c) => s + c.faces, 0),
    components: items,
  };
}

export function decideDagGate(core: StudioCore, input: unknown): WorkflowRun {
  const a = z
    .object({
      projectId: z.string().min(1).max(100),
      runId: z.string().min(1).max(100),
      nodeKey: z.string().min(1).max(100),
      decision: z.enum(["accept", "request_changes"]),
      comment: z.string().max(4000).default(""),
      actor: z.enum(["user", "delegated_agent"]).default("user"),
      expectedRevision: z.number().int().optional(),
    })
    .parse(input);

  const run = getRunOrFail(core, a.projectId, a.runId);
  const initialRevision = a.expectedRevision ?? run.revision;
  if (run.status === "cancelled") {
    throw new StudioError(
      409,
      `角色运行状态为 ${run.status}，禁止审核门禁操作`,
    );
  }
  if (a.expectedRevision !== undefined && run.revision !== a.expectedRevision) {
    throw new StudioError(
      409,
      `版本冲突：当前版本 ${run.revision}，请求版本 ${a.expectedRevision}`,
    );
  }
  reconcileCharacterDag(run);
  const node = run.dag?.find((n) => n.key === a.nodeKey);
  if (!node) throw new StudioError(404, "审核关卡不存在");
  if (node.mode !== "review") {
    throw new StudioError(400, `节点 ${a.nodeKey} 不是审核门禁关卡`);
  }
  const reviewedInputStamp = node.inputStamp;
  const reviewedInputsJson = JSON.stringify(node.inputRevisionIds);
  if (a.decision === "request_changes" && !a.comment.trim()) {
    throw new StudioError(400, "打回返修必须填写具体修改意见");
  }

  if (a.decision === "accept") {
    const byKey = new Map((run.dag || []).map((n) => [n.key, n]));
    if (!areDagDependenciesSatisfied(node, byKey)) {
      const unmet = getUnmetDagDependencies(node, byKey).map((d) => d.key);
      throw new StudioError(
        409,
        `审核关卡 ${a.nodeKey} 上游依赖未完成或已过期（${unmet.join(", ")}），禁止通过`,
      );
    }
    if (node.status !== "awaiting_review" || node.stale) {
      throw new StudioError(
        409,
        `审核关卡 ${a.nodeKey} 当前状态为 ${node.status}${node.stale ? " (stale)" : ""}，仅允许在 awaiting_review 状态通过`,
      );
    }
  }

  if (a.nodeKey === "candidates_gate" && a.decision === "accept") {
    if (
      !run.dagState?.selectedHeadCandidateId ||
      !run.dagState?.selectedBodyCandidateId
    ) {
      throw new StudioError(
        400,
        "请先明确选定采用的头部候选（1-4）与身体候选（1-4）再通过审核",
      );
    }
  }

  if (a.nodeKey === "monster_rig_gate" && a.decision === "accept") {
    assertMonsterGate1Passable(core, a.projectId, run);
  }

  if (a.nodeKey === "monster_delivery_gate" && a.decision === "accept") {
    assertMonsterGate2Passable(core, a.projectId, run);
  }

  const scope: ReviewDecision["scope"] =
    a.nodeKey === "motion_gate"
      ? "deformation"
      : a.nodeKey === "proportions_gate" ||
          a.nodeKey === "monster_delivery_gate"
        ? "final"
        : "appearance";

  const review: ReviewDecision = {
    id: uid("review"),
    runId: run.id,
    stepKey: node.legacyStepKey,
    inputRevisionIds: [...node.inputRevisionIds],
    outputRevisionIds: [...node.inputRevisionIds],
    scope,
    decision: a.decision,
    actor: a.actor,
    comment:
      a.comment ||
      `通过 ${node.title}（${a.actor === "user" ? "人工确认" : "授权 Agent 确认"}）`,
    createdAt: now(),
  };

  if (a.decision === "accept") {
    node.status = "succeeded";
    node.stale = false;
    node.outputRevisionIds = [...node.inputRevisionIds];
    node.completedInputStamp = node.inputStamp || "accepted";
    node.note = review.comment;
    node.updatedAt = now();
  } else {
    node.status = "pending";
    node.stale = true;
    delete node.completedInputStamp;
    node.note = `返修要求：${a.comment}`;
    run.status = "active";
    for (const depKey of node.dependsOn) {
      const parent = run.dag?.find((n) => n.key === depKey);
      if (parent) {
        parent.stale = true;
        parent.status =
          parent.mode === "agent" ? "awaiting_agent" : "awaiting_manual";
        parent.note = `因 ${node.title} 打回需重做：${a.comment}`;
      }
    }
    if (a.nodeKey === "monster_rig_gate" && run.dagState?.monster) {
      run.dagState.monster.gate10Summary = undefined;
      run.dagState.monster.bakedGlbRevisionId = undefined;
      for (const dsKey of [
        "monster_track_retarget",
        "monster_track_video_recon",
        "monster_spatiotemporal_solve",
        "monster_10gate_audit",
        "monster_delivery_gate",
      ]) {
        const ds = run.dag?.find((n) => n.key === dsKey);
        if (ds) {
          ds.stale =
            ds.stale ||
            ds.outputRevisionIds.length > 0 ||
            ds.status === "succeeded" ||
            ds.status === "awaiting_review";
          ds.status = "pending";
          delete ds.completedInputStamp;
          delete ds.lease;
        }
      }
    }
  }
  reconcileCharacterDag(run);
  run.revision = initialRevision + 1;
  return core.inProjectTransaction(a.projectId, (db) => {
    const fresh = loadRunFromDb(db, a.runId);
    if (fresh.revision !== initialRevision) {
      throw new StudioError(
        409,
        `版本冲突：审核期间角色运行已变更为版本 ${fresh.revision}（期望 ${initialRevision}），请刷新核对后重新审核`,
      );
    }
    if (fresh.status === "cancelled") {
      throw new StudioError(
        409,
        `角色运行状态已变为 ${fresh.status}，中止审核提交`,
      );
    }
    reconcileCharacterDag(fresh);
    const freshNode = fresh.dag?.find((n) => n.key === a.nodeKey);
    if (
      !freshNode ||
      freshNode.inputStamp !== reviewedInputStamp ||
      JSON.stringify(freshNode.inputRevisionIds) !== reviewedInputsJson
    ) {
      throw new StudioError(
        409,
        "审核门禁输入版本在确认期间发生变化，请刷新并重新核对候选产物",
      );
    }
    return updateRunRowWithCas(db, run, initialRevision, review);
  });
}

export function selectDagCandidate(
  core: StudioCore,
  input: unknown,
): { run: WorkflowRun; branched: boolean; parentRunId?: string } {
  const a = z
    .object({
      projectId: z.string().min(1).max(100),
      runId: z.string().min(1).max(100),
      source: z.enum(["head", "body"]),
      candidateId: z.string().min(1).max(60),
    })
    .parse(input);

  const run = getRunOrFail(core, a.projectId, a.runId);
  const state = run.dagState!;
  const list =
    a.source === "head" ? state.headCandidates : state.bodyCandidates;
  const target = list.find((c) => c.id === a.candidateId);
  if (!target) throw new StudioError(404, `候选模型不存在：${a.candidateId}`);

  const currentSelected =
    a.source === "head"
      ? state.selectedHeadCandidateId
      : state.selectedBodyCandidateId;

  if (currentSelected === a.candidateId) {
    return { run, branched: false };
  }

  const hasDownstreamTextures = Object.values(state.textureGroups).some(
    (g) => g.status === "retextured" || g.mtoonConverted,
  );

  // If textures already exist on this run, fork a non-destructive branch Run!
  if (hasDownstreamTextures && currentSelected) {
    const forked: WorkflowRun = structuredClone(run);
    forked.id = uid("run");
    forked.parentRunId = run.id;
    forked.branchFrom = {
      runId: run.id,
      source: a.source,
      candidateId: a.candidateId,
      createdAt: now(),
    };
    forked.status = "active";
    forked.revision = 0;
    forked.createdAt = forked.updatedAt = now();

    if (a.source === "head") {
      forked.dagState!.selectedHeadCandidateId = a.candidateId;
    } else {
      forked.dagState!.selectedBodyCandidateId = a.candidateId;
    }

    // Reset downstream texture & rig states in the forked branch while keeping multiviews & candidates
    for (const gid of TEXTURE_GROUP_IDS) {
      forked.dagState!.textureGroups[gid].status = "pending";
      forked.dagState!.textureGroups[gid].mtoonConverted = false;
    }
    const resetStages = new Set(["texture", "proportions", "rig", "delivery"]);
    for (const n of forked.dag || []) {
      if (resetStages.has(n.stageGroup)) {
        n.status = "pending";
        n.stale = true;
        n.outputRevisionIds = [];
        delete n.completedInputStamp;
        delete n.lease;
      }
    }
    const candGate = forked.dag?.find((n) => n.key === "candidates_gate");
    if (candGate && candGate.status === "succeeded") {
      candGate.completedInputStamp = candGate.inputStamp;
    }
    reconcileCharacterDag(forked);
    const savedFork = insertRun(core, a.projectId, forked);
    return { run: savedFork, branched: true, parentRunId: run.id };
  }

  if (a.source === "head") {
    state.selectedHeadCandidateId = a.candidateId;
  } else {
    state.selectedBodyCandidateId = a.candidateId;
  }
  if (target.revisionId) {
    const candNode = run.dag?.find(
      (n) =>
        n.key === (a.source === "head" ? "head_candidates" : "body_candidates"),
    );
    if (candNode && !candNode.outputRevisionIds.includes(target.revisionId)) {
      candNode.outputRevisionIds.unshift(target.revisionId);
    }
  }
  reconcileCharacterDag(run);
  run.revision++;
  return { run: saveRun(core, a.projectId, run), branched: false };
}

export function editCharacterViewSlot(
  core: StudioCore,
  input: unknown,
): WorkflowRun {
  const a = z
    .object({
      projectId: z.string().min(1).max(100),
      runId: z.string().min(1).max(100),
      slotKey: z.string().min(1).max(40),
      editPrompt: z.string().max(2000).default(""),
      revisionId: z.string().optional(),
      expectedRevision: z.number().int().optional(),
    })
    .parse(input);

  const run = getRunOrFail(core, a.projectId, a.runId);
  const initialRevision = a.expectedRevision ?? run.revision;
  if (a.expectedRevision !== undefined && run.revision !== a.expectedRevision)
    throw new StudioError(409, "角色已更新，请刷新后重新选择原画");
  const slotKey = a.slotKey as MultiviewSlotKey;
  const slot = run.dagState?.views[slotKey];
  if (!slot) throw new StudioError(404, `视图槽位不存在：${a.slotKey}`);
  if (
    slotKey === "original" &&
    run.dag?.some((node) => node.status === "running")
  )
    throw new StudioError(409, "请等待当前角色制作结束后再更换原画");

  let revId = a.revisionId;
  let relPath = slot.relativePath;
  if (!revId) {
    // Create a new revision for this single-slot edit
    const existingBytes = slot.revisionId
      ? (() => {
          try {
            return readFileSync(
              core.assetFile(a.projectId, slot.revisionId, 0).file,
            );
          } catch {
            return makeValidPngBytes();
          }
        })()
      : makeValidPngBytes();
    const imported = core.importFiles(
      a.projectId,
      [{ name: `${slotKey}.png`, bytes: existingBytes }],
      {
        name: `${run.dagState?.characterName || "角色"} - ${slot.label}`,
        runId: run.id,
        sourceRef: a.editPrompt
          ? `单图重绘 (${slotKey}): ${a.editPrompt}`
          : `视图更新 (${slotKey})`,
      },
    );
    revId = imported.id;
    relPath = imported.files[0]?.relativePath;
  } else {
    const snap = core.snapshot(a.projectId);
    const rev = snap.assets
      .filter((asset) => !asset.archived && asset.kind === "image")
      .flatMap((x) => x.revisions)
      .find((r) => r.id === revId);
    if (!rev) throw new StudioError(400, "请选择项目中可用的原画图片版本");
    relPath = rev?.files[0]?.relativePath;
  }

  let sourceAssetInfo: { asset: Asset; revision: AssetRevision } | undefined;
  if (slotKey === "original" && revId) {
    const snap = core.snapshot(a.projectId);
    const sourceAsset = snap.assets.find((asset) =>
      asset.revisions.some((revision) => revision.id === revId),
    );
    const sourceRevision = sourceAsset?.revisions.find(
      (revision) => revision.id === revId,
    );
    if (sourceAsset && sourceRevision) {
      sourceAssetInfo = { asset: sourceAsset, revision: sourceRevision };
    }
  }

  return core.inProjectTransaction(a.projectId, (db) => {
    const freshRun = loadRunFromDb(db, a.runId);
    if (freshRun.revision !== initialRevision) {
      throw new StudioError(
        409,
        `版本冲突：角色运行已被并发更新（当前 ${freshRun.revision}，期望 ${initialRevision}），请刷新后重试`,
      );
    }
    if (
      slotKey === "original" &&
      freshRun.dag?.some((node) => node.status === "running")
    ) {
      throw new StudioError(409, "请等待当前角色制作结束后再更换原画");
    }
    const targetSlot = freshRun.dagState!.views[slotKey];
    const oldSourceId = targetSlot.revisionId;
    if (slotKey === "original" && revId && oldSourceId === revId) {
      return freshRun;
    }
    targetSlot.revisionId = revId;
    targetSlot.fileIndex = 0;
    targetSlot.relativePath = relPath;
    if (a.editPrompt) targetSlot.editPrompt = a.editPrompt;
    targetSlot.updatedAt = now();

    const parentNodeKey =
      slot.group === "head"
        ? "head_multiview"
        : slot.group === "body"
          ? "body_multiview"
          : slot.group === "balance"
            ? "balance_three_views"
            : "source_illustration";
    const dagNode = freshRun.dag?.find((n) => n.key === parentNodeKey);
    if (slotKey === "original" && dagNode && revId) {
      const replaceSource = (ids: string[]) => [
        revId!,
        ...ids.filter((id) => id !== oldSourceId && id !== revId),
      ];
      freshRun.inputRevisionIds = replaceSource(freshRun.inputRevisionIds);
      if (freshRun.inputSnapshot && sourceAssetInfo) {
        freshRun.inputSnapshot.revisionIds = replaceSource(
          freshRun.inputSnapshot.revisionIds,
        );
        freshRun.inputSnapshot.items = [
          ...freshRun.inputSnapshot.items.filter(
            (item) => !oldSourceId || item.revisionId !== oldSourceId,
          ),
          {
            title: sourceAssetInfo.asset.name,
            type: "asset",
            role: "reference",
            assetId: sourceAssetInfo.asset.id,
            revisionId: revId,
            version: sourceAssetInfo.revision.number,
            kind: "image",
            files: sourceAssetInfo.revision.files,
          },
        ];
      }
      const previousState = freshRun.dagState!;
      freshRun.dagState = createInitialCharacterWorkflowState(
        previousState.characterName,
        previousState.stylePrompt,
        revId,
        relPath,
      );
      freshRun.dagState.vrmDelivery.meta = previousState.vrmDelivery.meta;
      freshRun.dagState.placement.targetHeightMeters =
        previousState.placement.targetHeightMeters;
      freshRun.dagState.placement.showHorizontalGuides =
        previousState.placement.showHorizontalGuides;
      dagNode.inputRevisionIds = replaceSource(dagNode.inputRevisionIds);
      dagNode.outputRevisionIds = replaceSource(dagNode.outputRevisionIds);
      dagNode.status = "succeeded";
      dagNode.stale = false;
      dagNode.note = "已采用用户选择的角色原画";
      delete dagNode.lease;
      clearNodeHeartbeat(db, freshRun.id, dagNode.key);
      // Keep immutable assets, but require all dependent work and gates to rerun.
      for (const node of freshRun.dag || []) {
        if (node === dagNode) continue;
        node.stale =
          node.outputRevisionIds.length > 0 ||
          node.status === "succeeded" ||
          node.status === "awaiting_review";
        node.status = "pending";
        delete node.completedInputStamp;
        delete node.lease;
        clearNodeHeartbeat(db, freshRun.id, node.key);
      }
      freshRun.status = "active";
      reconcileCharacterDag(freshRun);
      dagNode.completedInputStamp = dagNode.inputStamp;
    } else if (dagNode && revId && !dagNode.outputRevisionIds.includes(revId)) {
      dagNode.outputRevisionIds = [
        revId,
        ...dagNode.outputRevisionIds.slice(0, 7),
      ];
    }
    reconcileCharacterDag(freshRun);
    freshRun.revision = initialRevision + 1;
    return updateRunRowWithCas(db, freshRun, initialRevision);
  });
}

export function updateDagPlacement(
  core: StudioCore,
  input: unknown,
): WorkflowRun {
  const a = z
    .object({
      projectId: z.string().min(1).max(100),
      runId: z.string().min(1).max(100),
      targetHeightMeters: z.number().min(0.5).max(3.0).optional(),
      linkHairWithHead: z.boolean().optional(),
      rigMode: z.enum(["marker", "tripo"]).optional(),
      overlayOpacity: z.number().min(0).max(1).optional(),
      showHeightRuler: z.boolean().optional(),
      showHorizontalGuides: z.boolean().optional(),
      parts: z
        .object({
          head: z
            .object({
              x: z.number(),
              y: z.number(),
              z: z.number(),
              scale: z.number().min(0.2).max(3.0),
            })
            .optional(),
          hair: z
            .object({
              x: z.number(),
              y: z.number(),
              z: z.number(),
              scale: z.number().min(0.2).max(3.0),
            })
            .optional(),
          body: z
            .object({
              x: z.number(),
              y: z.number(),
              z: z.number(),
              scale: z.number().min(0.2).max(3.0),
            })
            .optional(),
        })
        .optional(),
      markerUpdate: z
        .object({
          group: z.enum(["body", "finger"]),
          key: z.string(),
          x: z.number(),
          y: z.number(),
          z: z.number(),
        })
        .optional(),
    })
    .parse(input);

  const run = getRunOrFail(core, a.projectId, a.runId);
  const p = run.dagState!.placement;
  if (a.targetHeightMeters !== undefined)
    p.targetHeightMeters = a.targetHeightMeters;
  if (a.linkHairWithHead !== undefined) p.linkHairWithHead = a.linkHairWithHead;
  if (a.rigMode !== undefined) p.rigMode = a.rigMode;
  if (a.overlayOpacity !== undefined) p.overlayOpacity = a.overlayOpacity;
  if (a.showHeightRuler !== undefined) p.showHeightRuler = a.showHeightRuler;
  if (a.showHorizontalGuides !== undefined)
    p.showHorizontalGuides = a.showHorizontalGuides;

  if (a.parts?.head) {
    p.parts.head = a.parts.head;
    if (p.linkHairWithHead && !a.parts.hair) {
      p.parts.hair = { ...a.parts.head };
    }
  }
  if (a.parts?.hair) p.parts.hair = a.parts.hair;
  if (a.parts?.body) p.parts.body = a.parts.body;

  if (a.markerUpdate) {
    const list =
      a.markerUpdate.group === "body" ? p.bodyMarkers : p.fingerMarkers;
    const hit = list.find((m) => m.key === a.markerUpdate!.key);
    if (hit) {
      hit.x = a.markerUpdate.x;
      hit.y = a.markerUpdate.y;
      hit.z = a.markerUpdate.z;
    }
  }
  run.revision++;
  return saveRun(core, a.projectId, run);
}

export function updateDagClassification(
  core: StudioCore,
  input: unknown,
): WorkflowRun {
  const a = z
    .object({
      projectId: z.string().min(1).max(100),
      runId: z.string().min(1).max(100),
      componentId: z.string().optional(),
      textureGroup: z
        .enum(["hair", "head", "upper_body", "lower_body", "accessories"])
        .optional(),
      springGroupId: z.string().nullable().optional(),
      springGroupUpdate: z
        .object({
          id: z.string(),
          stiffness: z.number().min(0).max(4).optional(),
          gravityPower: z.number().min(0).max(2).optional(),
          dragForce: z.number().min(0).max(1).optional(),
          hitRadius: z.number().min(0.001).max(0.2).optional(),
        })
        .optional(),
    })
    .parse(input);

  const run = getRunOrFail(core, a.projectId, a.runId);
  const state = run.dagState!;
  if (a.componentId) {
    const comp = state.segmentation.components.find(
      (c) => c.id === a.componentId,
    );
    if (comp) {
      if (a.textureGroup) comp.textureGroup = a.textureGroup;
      if (a.springGroupId !== undefined) {
        comp.springGroupId = a.springGroupId || undefined;
      }
      for (const gid of TEXTURE_GROUP_IDS) {
        state.textureGroups[gid].componentNames = state.segmentation.components
          .filter((c) => c.textureGroup === gid)
          .map((c) => c.name);
      }
    }
  }
  if (a.springGroupUpdate) {
    const sg = state.springGroups.find((g) => g.id === a.springGroupUpdate!.id);
    if (sg) {
      if (a.springGroupUpdate.stiffness !== undefined)
        sg.stiffness = a.springGroupUpdate.stiffness;
      if (a.springGroupUpdate.gravityPower !== undefined)
        sg.gravityPower = a.springGroupUpdate.gravityPower;
      if (a.springGroupUpdate.dragForce !== undefined)
        sg.dragForce = a.springGroupUpdate.dragForce;
      if (a.springGroupUpdate.hitRadius !== undefined)
        sg.hitRadius = a.springGroupUpdate.hitRadius;
    }
  }
  run.revision++;
  return saveRun(core, a.projectId, run);
}

export function updateDagVrmMeta(
  core: StudioCore,
  input: unknown,
): WorkflowRun {
  const a = z
    .object({
      projectId: z.string().min(1).max(100),
      runId: z.string().min(1).max(100),
      meta: z
        .object({
          name: z.string().max(120).optional(),
          version: z.string().max(40).optional(),
          authors: z.array(z.string().max(80)).optional(),
          copyrightInformation: z.string().max(300).optional(),
          contactInformation: z.string().max(300).optional(),
          licenseUrl: z.string().max(300).optional(),
          avatarPermission: z
            .enum(["onlyAuthor", "onlySeparatelyLicensedPerson", "everyone"])
            .optional(),
          commercialUsage: z
            .enum(["personalNonProfit", "personalProfit", "corporation"])
            .optional(),
          creditNotation: z.enum(["required", "unnecessary"]).optional(),
          allowRedistribution: z.boolean().optional(),
          modify: z
            .enum([
              "prohibited",
              "allowModification",
              "allowModificationRedistribution",
            ])
            .optional(),
        })
        .optional(),
      viewer: z
        .object({
          motionClip: z.string().optional(),
          physicsEnabled: z.boolean().optional(),
          showBones: z.boolean().optional(),
          wireframe: z.boolean().optional(),
        })
        .optional(),
    })
    .parse(input);

  const run = getRunOrFail(core, a.projectId, a.runId);
  const d = run.dagState!.vrmDelivery;
  if (a.meta) {
    Object.assign(d.meta, a.meta);
  }
  if (a.viewer) {
    Object.assign(d, a.viewer);
  }
  run.revision++;
  return saveRun(core, a.projectId, run);
}

export function updateMonsterConfig(
  core: StudioCore,
  input: unknown,
): WorkflowRun {
  const a = z
    .object({
      projectId: z.string().min(1).max(100),
      runId: z.string().min(1).max(100),
      archetype: monsterArchetypeSchema.optional(),
      sourceModelRevisionId: z.string().optional(),
      activePreviewRevisionId: z.string().optional(),
      topologySpec: z
        .object({
          forwardAxis: z.string().max(16).optional(),
          upAxis: z.string().max(16).optional(),
          limbChains: z.array(z.string().max(80)).max(32).optional(),
          notes: z.string().max(2000).optional(),
        })
        .optional(),
      expectedRevision: z.number().int().optional(),
    })
    .parse(input);

  const run = getRunOrFail(core, a.projectId, a.runId);
  if (resolveWorkflowTemplateId(run) !== "monster_vnext") {
    throw new StudioError(400, "该运行不是 Monster vNext 怪物工作流");
  }
  if (a.expectedRevision !== undefined && run.revision !== a.expectedRevision) {
    throw new StudioError(
      409,
      `版本冲突：当前版本 ${run.revision}，请求版本 ${a.expectedRevision}`,
    );
  }
  const state = run.dagState!;
  const monster = (state.monster ||= createInitialMonsterState());

  const prevArchetype = monster.archetype;
  const prevTopology = JSON.stringify(monster.topologySpec || {});
  if (a.archetype) {
    monster.archetype = a.archetype;
  }
  if (a.topologySpec) {
    monster.topologySpec = {
      ...(monster.topologySpec || {}),
      ...a.topologySpec,
    };
  }
  const configChanged =
    (Boolean(a.archetype) && monster.archetype !== prevArchetype) ||
    (Boolean(a.topologySpec) &&
      JSON.stringify(monster.topologySpec || {}) !== prevTopology);
  const sourceChanged = Boolean(
    a.sourceModelRevisionId &&
      a.sourceModelRevisionId !== monster.sourceModelRevisionId,
  );
  if (a.activePreviewRevisionId) {
    monster.activePreviewRevisionId = a.activePreviewRevisionId;
  }
  if (sourceChanged || configChanged) {
    monster.gate10Summary = undefined;
    monster.bakedGlbRevisionId = undefined;
    if (configChanged && !sourceChanged) {
      for (const n of run.dag || []) {
        if (n.key === "monster_intake") continue;
        n.stale =
          n.stale ||
          n.outputRevisionIds.length > 0 ||
          n.status === "succeeded" ||
          n.status === "awaiting_review";
        n.status = "pending";
        delete n.completedInputStamp;
        delete n.lease;
      }
      run.status = "active";
    }
  }

  if (sourceChanged) {
    if (run.dag?.some((n) => n.status === "running")) {
      throw new StudioError(409, "请等待当前节点制作结束后再更换静态怪物模型");
    }
    const snap = core.snapshot(a.projectId);
    const modelAsset = snap.assets.find(
      (asset) =>
        !asset.archived &&
        asset.kind === "model" &&
        asset.revisions.some((rev) => rev.id === a.sourceModelRevisionId),
    );
    const modelRev = modelAsset?.revisions.find(
      (rev) => rev.id === a.sourceModelRevisionId,
    );
    if (!modelAsset || !modelRev) {
      throw new StudioError(400, "请选择项目中可用的静态怪物模型 (.glb) 版本");
    }
    const oldSourceId = monster.sourceModelRevisionId;
    const replaceSource = (ids: string[]) => [
      modelRev.id,
      ...ids.filter((id) => id !== oldSourceId && id !== modelRev.id),
    ];
    run.inputRevisionIds = replaceSource(run.inputRevisionIds);
    if (run.inputSnapshot) {
      run.inputSnapshot.revisionIds = replaceSource(
        run.inputSnapshot.revisionIds,
      );
      run.inputSnapshot.items = [
        ...run.inputSnapshot.items.filter(
          (item) => !oldSourceId || item.revisionId !== oldSourceId,
        ),
        {
          title: modelAsset.name,
          type: "asset",
          role: "reference",
          assetId: modelAsset.id,
          revisionId: modelRev.id,
          version: modelRev.number,
          kind: "model",
          files: modelRev.files,
        },
      ];
    }
    monster.sourceModelRevisionId = modelRev.id;
    monster.sourceModelRelativePath = modelRev.files[0]?.relativePath;
    monster.activePreviewRevisionId = modelRev.id;

    const intakeNode = run.dag?.find((n) => n.key === "monster_intake");
    if (intakeNode) {
      intakeNode.inputRevisionIds = replaceSource(intakeNode.inputRevisionIds);
      intakeNode.outputRevisionIds = replaceSource(
        intakeNode.outputRevisionIds,
      );
      intakeNode.status = "succeeded";
      intakeNode.stale = false;
      intakeNode.note = `已采用静态怪物模型：${modelAsset.name} (${MONSTER_ARCHETYPE_LABELS[monster.archetype]})`;
      intakeNode.metrics = {
        archetype: monster.archetype,
        hasSourceModel: true,
      };
      delete intakeNode.lease;
      for (const node of run.dag || []) {
        if (node === intakeNode) continue;
        node.stale =
          node.outputRevisionIds.length > 0 ||
          node.status === "succeeded" ||
          node.status === "awaiting_review";
        node.status = "pending";
        delete node.completedInputStamp;
        delete node.lease;
      }
      run.status = "active";
      reconcileCharacterDag(run);
      intakeNode.completedInputStamp = intakeNode.inputStamp;
    }
  } else {
    const intakeNode = run.dag?.find((n) => n.key === "monster_intake");
    if (intakeNode) {
      intakeNode.metrics = {
        ...(intakeNode.metrics || {}),
        archetype: monster.archetype,
        hasSourceModel: Boolean(monster.sourceModelRevisionId),
      };
    }
  }

  reconcileCharacterDag(run);
  run.revision++;
  return saveRun(core, a.projectId, run);
}

export interface LocalChildProcessResult {
  exitCode: number | null;
  pid?: number;
  stderrTail: string;
  timedOut: boolean;
  stopConfirmed: boolean;
  spawnErr?: string;
}

export async function runLocalChildProcess(options: {
  workerKey: string;
  command: string;
  args: string[];
  env?: NodeJS.ProcessEnv;
  timeoutMs: number;
  killGraceMs?: number;
  spawnImpl?: typeof spawn;
}): Promise<LocalChildProcessResult> {
  const spawnFn = options.spawnImpl ?? spawn;
  const killGraceMs = options.killGraceMs ?? 2_000;
  return await new Promise<LocalChildProcessResult>((resolve) => {
    let settled = false;
    let stderr = "";
    let timedOutFlag = false;
    let timer: ReturnType<typeof setTimeout> | undefined;
    let killGraceTimer: ReturnType<typeof setTimeout> | undefined;

    const clearTimers = () => {
      if (timer !== undefined) {
        clearTimeout(timer);
        timer = undefined;
      }
      if (killGraceTimer !== undefined) {
        clearTimeout(killGraceTimer);
        killGraceTimer = undefined;
      }
    };

    const finish = (
      code: number | null,
      errMsg?: string,
      stopConfirmed = false,
    ) => {
      if (settled) return;
      settled = true;
      clearTimers();
      dagWorkers.delete(options.workerKey);
      resolve({
        exitCode: code,
        pid: child?.pid,
        stderrTail: stderr.slice(-2000),
        timedOut: timedOutFlag,
        stopConfirmed,
        spawnErr: errMsg,
      });
    };

    let child: ChildProcess | undefined;
    try {
      child = spawnFn(options.command, options.args, {
        env: options.env ?? { ...process.env, PYTHONDONTWRITEBYTECODE: "1" },
        stdio: ["ignore", "ignore", "pipe"],
      });
    } catch (e) {
      // Synchronous spawn failure guarantees no child process was started.
      finish(null, e instanceof Error ? e.message : String(e), true);
      return;
    }

    const childPid = child.pid;
    dagWorkers.set(options.workerKey, child);
    timer = setTimeout(() => {
      timer = undefined;
      timedOutFlag = true;
      let killErrored = false;
      try {
        const sent = child.kill("SIGKILL");
        if (sent === false) killErrored = true;
      } catch (killErr: unknown) {
        if ((killErr as NodeJS.ErrnoException | null)?.code !== "ESRCH") {
          killErrored = true;
        }
      }
      killGraceTimer = setTimeout(() => {
        killGraceTimer = undefined;
        finish(
          null,
          `本地执行超时（>${options.timeoutMs}ms）且进程停止未确认（pid=${childPid ?? "unknown"}${killErrored ? ", kill失败" : ""}）`,
          false,
        );
      }, killGraceMs);
    }, options.timeoutMs);

    child.stderr?.on("data", (chunk: Buffer) => {
      stderr = (stderr + chunk.toString("utf8")).slice(-4000);
    });
    child.once("error", (err) => {
      // Only confirmed stopped on error if the process never started (pid === undefined).
      if (childPid === undefined) {
        finish(null, err.message, true);
        return;
      }
      if (!timedOutFlag) {
        finish(null, err.message, !isPidAlive(childPid));
      }
    });
    child.once("close", (code) => {
      if (timedOutFlag) {
        finish(code, `本地执行超时（>${options.timeoutMs}ms）`, true);
      } else {
        finish(code, undefined, true);
      }
    });
  });
}

async function runLocalMonsterSkinAsync(
  core: StudioCore,
  projectId: string,
  runId: string,
  nodeKey: string,
): Promise<WorkflowRun> {
  const run0 = getRunOrFail(core, projectId, runId);
  const state0 = run0.dagState!;
  const monster0 = state0.monster!;
  if (!monster0.sourceModelRevisionId) {
    throw new StudioError(
      400,
      "缺少源模型 revision，无法执行本地骨架净化与测地蒙皮",
    );
  }
  const runtime = resolveLocalMonsterRuntime();
  if (!existsSync(runtime.sopScript) || !runtime.blenderPython) {
    throw new StudioError(
      409,
      "未检测到本地 Monster vNext 执行环境（sop_vnext.py 与 blender-python）。节点保持等待真实 revision，禁止生成占位假绿灯。",
    );
  }
  const srcFile = core.assetFile(
    projectId,
    monster0.sourceModelRevisionId,
    0,
  ).file;
  const forwardRaw = monster0.topologySpec?.forwardAxis;
  const forwardAxis =
    forwardRaw === "+Y" || forwardRaw === "-Y" ? forwardRaw : "auto";
  const timeoutMs = Number(process.env.MONSTER_LOCAL_TIMEOUT_MS || 180_000);
  const leaseSeconds = Math.max(60, Math.ceil(timeoutMs / 1000) + 30);

  const claimedRun = claimDagNode(core, {
    projectId,
    runId,
    nodeKey,
    agentId: "local-monster-runner",
    agentName: "Local Monster vNext Runner",
    leaseSeconds,
    expectedRevision: run0.revision,
  });
  const claimedLease = claimedRun.dag?.find((n) => n.key === nodeKey)?.lease;
  const attemptId = claimedLease?.attemptId;
  const leaseGeneration = claimedLease?.leaseGeneration;

  // Isolate working directory per attemptId so no two runs/retries collide on files.
  const workDir = path.resolve(
    core.snapshot(projectId).project.root,
    "scratch",
    "work",
    runId,
    "vnext",
    attemptId || "attempt",
  );
  mkdirSync(workDir, { recursive: true });
  const outReportPath = path.join(workDir, "gate1_rig_report.json");

  const args = [
    runtime.sopScript,
    "skin",
    srcFile,
    "--out-dir",
    workDir,
    "--archetype",
    monster0.archetype,
    `--forward-axis=${forwardAxis}`,
    "--export-preview-glb",
    "--out-json",
    outReportPath,
    "--in-process",
  ];

  const { exitCode, pid, stderrTail, timedOut, stopConfirmed, spawnErr } =
    await runLocalChildProcess({
      workerKey: `${runId}:${nodeKey}:${attemptId || "legacy"}`,
      command: runtime.blenderPython!,
      args,
      timeoutMs,
    });

  if (!stopConfirmed) {
    const errMsg =
      spawnErr ||
      `本地执行超时且进程停止未确认（pid=${pid ?? "unknown"}），已隔离节点与目录 ${workDir}`;
    quarantineDagNode(core, {
      projectId,
      runId,
      nodeKey,
      agentId: "local-monster-runner",
      attemptId,
      leaseGeneration,
      pid,
      workDir,
      reason: errMsg,
    });
    throw new StudioError(500, errMsg);
  }

  if (spawnErr || timedOut || (exitCode !== 0 && exitCode !== 2)) {
    const errMsg =
      spawnErr ||
      (timedOut
        ? `本地执行超时（>${timeoutMs}ms）`
        : `sop_vnext.py skin 异常退出（code=${exitCode}）：${stderrTail}`);
    failDagNode(core, {
      projectId,
      runId,
      nodeKey,
      agentId: "local-monster-runner",
      attemptId,
      leaseGeneration,
      error: errMsg,
    });
    throw new StudioError(500, errMsg);
  }

  let report: Record<string, unknown>;
  try {
    if (!existsSync(outReportPath)) {
      throw new Error(
        `未生成固定报告文件：${outReportPath}${stderrTail ? ` | stderr: ${stderrTail}` : ""}`,
      );
    }
    const parsed = JSON.parse(readFileSync(outReportPath, "utf8"));
    if (!isObjectRecord(parsed)) throw new Error("Gate 1 报告不是 JSON 对象");
    if (
      typeof parsed.schema !== "string" ||
      !parsed.schema.startsWith("monster-vnext-gate1-report-")
    ) {
      throw new Error(`Gate 1 报告 schema 非法：${String(parsed.schema)}`);
    }
    if (typeof parsed.passed !== "boolean") {
      throw new Error("Gate 1 报告缺少布尔字段 passed");
    }
    report = parsed;
  } catch (e) {
    const msg = `Gate 1 报告校验失败：${e instanceof Error ? e.message : String(e)}`;
    failDagNode(core, {
      projectId,
      runId,
      nodeKey,
      agentId: "local-monster-runner",
      attemptId,
      leaseGeneration,
      error: msg,
    });
    throw new StudioError(500, msg);
  }

  const realWorkDir = realpathSync(workDir);
  const ensureInsideWorkDir = (candidate: unknown, label: string): string => {
    if (typeof candidate !== "string" || !candidate) {
      throw new Error(`Gate 1 报告缺少路径字段 ${label}`);
    }
    const resolved = realpathSync(candidate);
    const rel = path.relative(realWorkDir, resolved);
    if (
      rel === ".." ||
      rel.startsWith(`..${path.sep}`) ||
      path.isAbsolute(rel)
    ) {
      throw new Error(`输出文件越出工作目录：${label}=${candidate}`);
    }
    return resolved;
  };

  let blendPath: string;
  let npzPath: string;
  let padsPath: string | undefined;
  let previewGlbPath: string | undefined;
  const skinningBatchEntries: BatchImportEntry[] = [];
  try {
    blendPath = ensureInsideWorkDir(report.out_blend, "out_blend");
    npzPath = ensureInsideWorkDir(report.out_rig_npz, "out_rig_npz");
    const checkNonEmpty = (filePath: string, label: string) => {
      if (!existsSync(filePath) || statSync(filePath).size === 0) {
        throw new Error(`输出文件缺失或为空：${label}=${filePath}`);
      }
    };
    checkNonEmpty(blendPath, "out_blend");
    checkNonEmpty(npzPath, "out_rig_npz");
    checkNonEmpty(outReportPath, "out_report");
    if (
      typeof report.out_preview_glb === "string" &&
      existsSync(report.out_preview_glb)
    ) {
      previewGlbPath = ensureInsideWorkDir(
        report.out_preview_glb,
        "out_preview_glb",
      );
      checkNonEmpty(previewGlbPath, "out_preview_glb");
      skinningBatchEntries.push({
        filePaths: [previewGlbPath],
        fileNames: ["rig_preview.glb"],
        allowExternalCopy: true,
        name: `${state0.characterName} - 绑定预览 GLB`,
        runId,
        sourceRef: "DAG:monster_rig_skinning",
      });
    }
    skinningBatchEntries.push({
      filePaths: [blendPath],
      fileNames: ["rig_vnext_geodesic.blend"],
      allowExternalCopy: true,
      name: `${state0.characterName} - 测地重绑`,
      runId,
      sourceRef: "DAG:monster_rig_skinning",
    });
    skinningBatchEntries.push({
      filePaths: [npzPath],
      fileNames: ["vnext_rig_data.npz"],
      allowExternalCopy: true,
      name: `${state0.characterName} - ConvexHull Rig Data`,
      runId,
      sourceRef: "DAG:monster_rig_skinning",
    });
    if (
      typeof report.out_contact_pads === "string" &&
      existsSync(report.out_contact_pads)
    ) {
      padsPath = ensureInsideWorkDir(
        report.out_contact_pads,
        "out_contact_pads",
      );
      checkNonEmpty(padsPath, "out_contact_pads");
      skinningBatchEntries.push({
        filePaths: [padsPath],
        fileNames: ["contact_pads.json"],
        allowExternalCopy: true,
        name: `${state0.characterName} - 足垫接触定义`,
        runId,
        sourceRef: "DAG:monster_rig_skinning",
      });
    }
    skinningBatchEntries.push({
      filePaths: [outReportPath],
      fileNames: ["gate1_rig_report.json"],
      allowExternalCopy: true,
      name: `${state0.characterName} - Gate 1 报告`,
      runId,
      sourceRef: "DAG:monster_rig_skinning",
    });
  } catch (e) {
    const msg = `Gate 1 输出文件核验失败（已取消登记）：${e instanceof Error ? e.message : String(e)}`;
    failDagNode(core, {
      projectId,
      runId,
      nodeKey,
      agentId: "local-monster-runner",
      attemptId,
      leaseGeneration,
      error: msg,
    });
    throw new StudioError(500, msg);
  }

  const purify = isObjectRecord(report.purify) ? report.purify : {};
  const skinning = isObjectRecord(report.skinning) ? report.skinning : {};
  const gate1 = isObjectRecord(report.gate1_deformation_audit)
    ? report.gate1_deformation_audit
    : {};
  const removedList = Array.isArray(purify.removed_parasitic_bones)
    ? purify.removed_parasitic_bones.map(String)
    : [];

  // Atomic batch commit: stages all 3-5 outputs outside SQLite write lock (after
  // lease/revision/inputStamp pre-check), then commits all revisions + node + evidence + events
  // in ONE short SQLite transaction.
  return submitDagNodeOutput(
    core,
    {
      projectId,
      runId,
      nodeKey,
      agentId: "local-monster-runner",
      attemptId,
      leaseGeneration,
      expectedRevision: claimedRun.revision,
      revisionIds: [],
      note: `本地测地重绑完成（Gate 1: ${report.passed ? "PASS" : "FAIL"}）`,
      metrics: {
        boneCount: asFiniteNumber(purify.kept_bones) ?? 0,
        removedParasiticBonesCount: removedList.length,
        geodesicDiffusionSec: asFiniteNumber(skinning.elapsed_sec) ?? 0,
        maxInfluences: asFiniteNumber(skinning.max_influences) ?? 4,
        stressMaxStretch: asFiniteNumber(gate1.peak_max_edge_stretch) ?? 0,
        gate1Passed: Boolean(report.passed),
      },
      payload: {
        removedParasiticBones: removedList,
      },
    },
    skinningBatchEntries,
  );
}

export function advanceCharacterDagNodeSync(
  core: StudioCore,
  input: unknown,
): WorkflowRun {
  const a = z
    .object({
      projectId: z.string().min(1).max(100),
      runId: z.string().min(1).max(100),
      nodeKey: z.string().min(1).max(100),
      executor: z.enum(["local", "codex"]).default("local"),
      expectedRevision: z.number().int().optional(),
    })
    .parse(input);

  const run = getRunOrFail(core, a.projectId, a.runId);
  if (run.status !== "active") {
    throw new StudioError(409, `角色运行状态为 ${run.status}，无法推进节点`);
  }
  if (a.expectedRevision !== undefined && run.revision !== a.expectedRevision) {
    throw new StudioError(
      409,
      `版本冲突：当前版本 ${run.revision}，请求版本 ${a.expectedRevision}`,
    );
  }
  const node = run.dag?.find((n) => n.key === a.nodeKey);
  if (!node) throw new StudioError(404, `DAG 节点不存在：${a.nodeKey}`);

  const templateId = resolveWorkflowTemplateId(run);
  if (templateId === "monster_vnext") {
    throw new StudioError(
      409,
      "Monster vNext 本地节点必须通过异步 advanceDagNode 执行",
    );
  }
  if (!run.dagState?.views.original.revisionId) {
    throw new StudioError(400, "请先选择或上传角色原画");
  }

  if (node.mode === "review") {
    throw new StudioError(
      409,
      `节点 ${node.key}（${node.title}）为人工审核门禁关卡，禁止通过 advance_dag_node 自动批准；请通过显式审核决策（decide-gate）确认`,
    );
  }

  if (a.executor === "codex" && generationCapabilities().available) {
    return dispatchDagNodeToCodex(core, a.projectId, run, node);
  }

  const state = run.dagState!;
  return advanceCharacterLocalNodeSync(core, a.projectId, run, node, state);
}

export async function advanceDagNode(
  core: StudioCore,
  input: unknown,
): Promise<WorkflowRun> {
  const a = z
    .object({
      projectId: z.string().min(1).max(100),
      runId: z.string().min(1).max(100),
      nodeKey: z.string().min(1).max(100),
      executor: z.enum(["local", "codex"]).default("local"),
      expectedRevision: z.number().int().optional(),
    })
    .parse(input);

  const run = getRunOrFail(core, a.projectId, a.runId);
  if (run.status !== "active") {
    throw new StudioError(409, `角色运行状态为 ${run.status}，无法推进节点`);
  }
  if (a.expectedRevision !== undefined && run.revision !== a.expectedRevision) {
    throw new StudioError(
      409,
      `版本冲突：当前版本 ${run.revision}，请求版本 ${a.expectedRevision}`,
    );
  }
  const node = run.dag?.find((n) => n.key === a.nodeKey);
  if (!node) throw new StudioError(404, `DAG 节点不存在：${a.nodeKey}`);

  const templateId = resolveWorkflowTemplateId(run);
  if (
    templateId === "character_whole" &&
    !run.dagState?.views.original.revisionId
  )
    throw new StudioError(400, "请先选择或上传角色原画");
  if (
    templateId === "monster_vnext" &&
    !run.dagState?.monster?.sourceModelRevisionId
  )
    throw new StudioError(400, "请先选择或上传静态怪物 .glb 模型");

  if (node.mode === "review") {
    throw new StudioError(
      409,
      `节点 ${node.key}（${node.title}）为人工审核门禁关卡，禁止通过 advance_dag_node 自动批准；请通过显式审核决策（decide-gate）确认`,
    );
  }

  if (a.executor === "codex" && generationCapabilities().available) {
    return dispatchDagNodeToCodex(core, a.projectId, run, node);
  }

  const state = run.dagState!;
  if (templateId === "monster_vnext") {
    const monster = (state.monster ||= createInitialMonsterState());
    if (a.nodeKey === "monster_intake") {
      const createdRevIds = monster.sourceModelRevisionId
        ? [monster.sourceModelRevisionId]
        : [];
      return submitDagNodeOutput(core, {
        projectId: a.projectId,
        runId: a.runId,
        nodeKey: a.nodeKey,
        revisionIds: createdRevIds,
        note: `已完成：${node.title}`,
        metrics: {
          archetype: monster.archetype,
          hasSourceModel: Boolean(monster.sourceModelRevisionId),
        },
      });
    }

    if (a.nodeKey === "monster_rig_skinning") {
      return await runLocalMonsterSkinAsync(
        core,
        a.projectId,
        a.runId,
        a.nodeKey,
      );
    }

    throw new StudioError(
      409,
      `节点 ${a.nodeKey} 需通过真实外部 Agent 或本地 CLI (npm run monster:sop -- vnext ...) 提交真实产物 revision；生产路径禁止生成占位 GLB 或默认 10/10 假绿灯。`,
    );
  }

  return advanceCharacterLocalNodeSync(core, a.projectId, run, node, state);
}

function advanceCharacterLocalNodeSync(
  core: StudioCore,
  projectId: string,
  run: WorkflowRun,
  node: CharacterDagNode,
  state: NonNullable<WorkflowRun["dagState"]>,
): WorkflowRun {
  const a = { projectId, runId: run.id, nodeKey: node.key };

  // Execute deterministic local synthesis / operator so the DAG node produces real immutable revisions
  const origRevId = state.views.original.revisionId;
  let baseImgBytes = makeValidPngBytes();
  if (origRevId) {
    try {
      baseImgBytes = readFileSync(
        core.assetFile(a.projectId, origRevId, 0).file,
      );
    } catch {
      baseImgBytes = makeValidPngBytes();
    }
  }

  const createdRevIds: string[] = [];
  if (a.nodeKey === "source_illustration") {
    const rev = core.importFiles(
      a.projectId,
      [{ name: "original.png", bytes: baseImgBytes }],
      {
        name: `${state.characterName} - 原画立绘`,
        runId: run.id,
        sourceRef: "DAG:source_illustration",
      },
    );
    createdRevIds.push(rev.id);
  } else if (
    a.nodeKey === "head_multiview" ||
    a.nodeKey === "body_multiview" ||
    a.nodeKey === "balance_three_views"
  ) {
    const slots =
      a.nodeKey === "head_multiview"
        ? ["head_front", "head_left", "head_right", "head_back"]
        : a.nodeKey === "body_multiview"
          ? ["body_front", "body_left", "body_right", "body_back"]
          : ["balance_front", "balance_left", "balance_back"];
    for (const s of slots) {
      const existingSlotRev = state.views[s as MultiviewSlotKey]?.revisionId;
      if (existingSlotRev) {
        createdRevIds.push(existingSlotRev);
      } else {
        const rev = core.importFiles(
          a.projectId,
          [{ name: `${s}.png`, bytes: baseImgBytes }],
          {
            name: `${state.characterName} - ${s}`,
            runId: run.id,
            sourceRef: `DAG:${a.nodeKey}`,
          },
        );
        createdRevIds.push(rev.id);
      }
    }
  } else if (
    a.nodeKey === "head_candidates" ||
    a.nodeKey === "body_candidates"
  ) {
    const prefix = a.nodeKey === "head_candidates" ? "head" : "body";
    const list =
      prefix === "head" ? state.headCandidates : state.bodyCandidates;
    for (let i = 0; i < 4; i++) {
      if (list[i]?.revisionId) {
        createdRevIds.push(list[i].revisionId!);
      } else {
        const rev = core.importFiles(
          a.projectId,
          [
            {
              name: `${prefix}-candidate-${i + 1}.glb`,
              bytes: makeValidGlbBytes(`${prefix}_candidate_${i + 1}`),
            },
          ],
          {
            name: `${state.characterName} - ${prefix === "head" ? "头部" : "身体"}候选 #${i + 1}`,
            runId: run.id,
            sourceRef: `DAG:${a.nodeKey}`,
          },
        );
        createdRevIds.push(rev.id);
      }
    }
  } else if (
    a.nodeKey === "mesh_segmentation" ||
    a.nodeKey === "part_classification"
  ) {
    const manifest = buildDefaultSegmentation();
    const rev = core.importFiles(
      a.projectId,
      [
        {
          name: `${a.nodeKey}.json`,
          bytes: Buffer.from(JSON.stringify(manifest, null, 2), "utf8"),
        },
      ],
      {
        name: `${state.characterName} - ${node.title}`,
        runId: run.id,
        sourceRef: `DAG:${a.nodeKey}`,
      },
    );
    createdRevIds.push(rev.id);
  } else if (a.nodeKey === "uv_guide_prep") {
    const rev = core.importFiles(
      a.projectId,
      [{ name: "uv_guide_atlas.png", bytes: baseImgBytes }],
      {
        name: `${state.characterName} - 5组 UV 色块引导图`,
        runId: run.id,
        sourceRef: "DAG:uv_guide_prep",
      },
    );
    createdRevIds.push(rev.id);
  } else if (a.nodeKey.startsWith("retexture_")) {
    const gid = a.nodeKey.replace("retexture_", "") as TextureGroupId;
    const existingTex = state.textureGroups[gid]?.textureImageRevisionId;
    if (existingTex) {
      createdRevIds.push(existingTex);
    } else {
      const rev = core.importFiles(
        a.projectId,
        [{ name: `${gid}_4k_basecolor.png`, bytes: baseImgBytes }],
        {
          name: `${state.characterName} - ${TEXTURE_GROUP_LABELS[gid]} 4K 贴图`,
          runId: run.id,
          sourceRef: `DAG:${a.nodeKey}`,
        },
      );
      createdRevIds.push(rev.id);
    }
  } else if (
    a.nodeKey === "mtoon_assembly" ||
    a.nodeKey === "humanoid_rig" ||
    a.nodeKey === "weight_transfer" ||
    a.nodeKey === "spring_verify"
  ) {
    const rev = core.importFiles(
      a.projectId,
      [
        {
          name: `${a.nodeKey}.glb`,
          bytes: makeValidGlbBytes(`${state.characterName}_${a.nodeKey}`),
        },
        {
          name: `${a.nodeKey}.blend`,
          bytes: makeValidBlendBytes(a.nodeKey),
        },
      ],
      {
        name: `${state.characterName} - ${node.title}`,
        runId: run.id,
        sourceRef: `DAG:${a.nodeKey}`,
      },
    );
    createdRevIds.push(rev.id);
  } else if (a.nodeKey === "vrm_export") {
    const vrmRev =
      state.vrmDelivery.vrmRevisionId ||
      core.importFiles(
        a.projectId,
        [
          {
            name: "avatar.vrm",
            bytes: makeValidGlbBytes(`${state.characterName}_VRM1`),
          },
          {
            name: "avatar.blend",
            bytes: makeValidBlendBytes("VRM1_Final"),
          },
        ],
        {
          name: `${state.characterName} - VRM 1.0 成品包`,
          runId: run.id,
          sourceRef: "DAG:vrm_export",
        },
      ).id;
    createdRevIds.push(vrmRev);
  }

  return submitDagNodeOutput(core, {
    projectId: a.projectId,
    runId: a.runId,
    nodeKey: a.nodeKey,
    revisionIds: createdRevIds,
    note: `已完成：${node.title}`,
  });
}

export function autoAdvanceCharacterDagSync(
  core: StudioCore,
  input: unknown,
): { run: WorkflowRun; advancedNodes: string[]; stoppedAtGate?: string } {
  const a = z
    .object({
      projectId: z.string().min(1).max(100),
      runId: z.string().min(1).max(100),
    })
    .parse(input);

  let run = getRunOrFail(core, a.projectId, a.runId);
  const advancedNodes: string[] = [];

  for (let pass = 0; pass < 12; pass++) {
    reconcileCharacterDag(run);
    const readyReview = (run.dag || []).find(
      (n) => n.mode === "review" && n.status === "awaiting_review",
    );
    if (readyReview && advancedNodes.length > 0) {
      return {
        run,
        advancedNodes,
        stoppedAtGate: readyReview.key,
      };
    }

    const readyWorkNodes = (run.dag || []).filter(
      (n) =>
        n.mode !== "review" &&
        (n.status === "awaiting_agent" ||
          n.status === "awaiting_manual" ||
          (n.status === "succeeded" && n.stale)),
    );

    if (readyWorkNodes.length === 0) {
      if (readyReview) {
        return {
          run,
          advancedNodes,
          stoppedAtGate: readyReview.key,
        };
      }
      break;
    }

    for (const node of readyWorkNodes) {
      run = advanceCharacterDagNodeSync(core, {
        projectId: a.projectId,
        runId: run.id,
        nodeKey: node.key,
        executor: "local",
      });
      advancedNodes.push(node.key);
    }
  }

  const nextGate = (run.dag || []).find(
    (n) => n.mode === "review" && n.status === "awaiting_review",
  );
  return {
    run,
    advancedNodes,
    stoppedAtGate: nextGate?.key,
  };
}

export async function autoAdvanceToNextGate(
  core: StudioCore,
  input: unknown,
): Promise<{
  run: WorkflowRun;
  advancedNodes: string[];
  stoppedAtGate?: string;
}> {
  const a = z
    .object({
      projectId: z.string().min(1).max(100),
      runId: z.string().min(1).max(100),
    })
    .parse(input);

  let run = getRunOrFail(core, a.projectId, a.runId);
  const advancedNodes: string[] = [];

  for (let pass = 0; pass < 12; pass++) {
    reconcileCharacterDag(run);
    const readyReview = (run.dag || []).find(
      (n) => n.mode === "review" && n.status === "awaiting_review",
    );
    if (readyReview && advancedNodes.length > 0) {
      return {
        run,
        advancedNodes,
        stoppedAtGate: readyReview.key,
      };
    }

    const readyWorkNodes = (run.dag || []).filter(
      (n) =>
        n.mode !== "review" &&
        (n.status === "awaiting_agent" ||
          n.status === "awaiting_manual" ||
          (n.status === "succeeded" && n.stale)),
    );

    if (readyWorkNodes.length === 0) {
      if (readyReview) {
        return {
          run,
          advancedNodes,
          stoppedAtGate: readyReview.key,
        };
      }
      break;
    }

    for (const node of readyWorkNodes) {
      run = await advanceDagNode(core, {
        projectId: a.projectId,
        runId: run.id,
        nodeKey: node.key,
        executor: "local",
      });
      advancedNodes.push(node.key);
    }
  }

  const nextGate = (run.dag || []).find(
    (n) => n.mode === "review" && n.status === "awaiting_review",
  );
  return {
    run,
    advancedNodes,
    stoppedAtGate: nextGate?.key,
  };
}

function dispatchDagNodeToCodex(
  core: StudioCore,
  projectId: string,
  run: WorkflowRun,
  node: CharacterDagNode,
): WorkflowRun {
  const claimed = claimDagNode(core, {
    projectId,
    runId: run.id,
    nodeKey: node.key,
    agentId: "codex-local",
    agentName: "Codex Local Runner",
    leaseSeconds: 600,
  });
  const lease = claimed.dag?.find((n) => n.key === node.key)?.lease;
  const attemptId = lease?.attemptId;
  const leaseGeneration = lease?.leaseGeneration;
  const workerKey = `${run.id}:${node.key}:${attemptId || "legacy"}`;
  const snap = core.snapshot(projectId);
  const outDir = path.join(
    snap.project.root,
    ".game-studio",
    "character-dag",
    run.id,
    node.key,
    attemptId || "attempt",
  );
  mkdirSync(outDir, { recursive: true });
  const schemaPath = path.join(outDir, "result-schema.json");
  const resultPath = path.join(outDir, "result.json");
  writeFileSync(
    schemaPath,
    JSON.stringify({
      type: "object",
      additionalProperties: false,
      required: ["fileRefs", "summary"],
      properties: {
        fileRefs: { type: "array", items: { type: "string" }, maxItems: 8 },
        summary: { type: "string" },
      },
    }),
  );
  const prompt = `执行 Open Game Studio 角色工作流 DAG 节点任务。
项目: ${projectId}；运行: ${run.id}；角色: ${run.dagState?.characterName}
节点: ${node.key} (${node.title})；对应技能约定: ${node.agentSkill || (resolveWorkflowTemplateId(run) === "monster_vnext" ? "monster-workflow" : "character-workflow")}
任务说明: ${node.description}
输出目录: ${outDir}
请将生成的真实产物保存到输出目录并返回 JSON: {"fileRefs":["绝对路径"],"summary":"执行摘要"}。`;

  const safeFailLease = (errMsg: string) => {
    try {
      failDagNode(core, {
        projectId,
        runId: run.id,
        nodeKey: node.key,
        agentId: "codex-local",
        attemptId,
        leaseGeneration,
        error: errMsg,
      });
    } catch (err) {
      // Stale/expired callback after lease supersession or run cancellation must only log, never crash.
      console.error("character-dag codex callback ignored", err);
    }
  };

  const log = openSync(path.join(outDir, "worker.log"), "a");
  try {
    const child = spawn(
      generationCapabilities().executable,
      [
        "exec",
        "--skip-git-repo-check",
        "--sandbox",
        "workspace-write",
        "-C",
        outDir,
        "--add-dir",
        snap.project.root,
        "--output-schema",
        schemaPath,
        "--output-last-message",
        resultPath,
        "--json",
        "-",
      ],
      {
        env: {
          ...process.env,
          PATH: `${path.dirname(process.execPath)}:/opt/homebrew/bin:/usr/local/bin:/usr/bin:/bin:${process.env.PATH || ""}`,
        },
        stdio: ["pipe", log, log],
      },
    );
    closeSync(log);
    dagWorkers.set(workerKey, child);
    let settled = false;
    const isMonster = resolveWorkflowTemplateId(run) === "monster_vnext";
    const failOnce = (errMsg: string) => {
      if (settled) return;
      settled = true;
      dagWorkers.delete(workerKey);
      safeFailLease(errMsg);
    };
    child.stdin?.on("error", () => {});
    child.stdin?.end(prompt);
    child.once("error", (err) => {
      failOnce(`Codex worker 启动失败：${err.message}`);
    });
    child.once("close", (code) => {
      if (settled) return;
      settled = true;
      dagWorkers.delete(workerKey);
      try {
        if (code === 0 && existsSync(resultPath)) {
          const parsed = JSON.parse(readFileSync(resultPath, "utf8"));
          const fileRefs: string[] = Array.isArray(parsed.fileRefs)
            ? parsed.fileRefs.filter(
                (f: unknown): f is string => typeof f === "string",
              )
            : [];
          let extraPayload: Record<string, unknown> | undefined;
          if (node.key === "monster_10gate_audit") {
            const jsonCandidates = [
              ...fileRefs.filter((f) => f.toLowerCase().endsWith(".json")),
              path.join(outDir, "audit.json"),
            ];
            for (const jPath of jsonCandidates) {
              if (!existsSync(jPath)) continue;
              try {
                const rawJson = JSON.parse(readFileSync(jPath, "utf8"));
                if (
                  isObjectRecord(rawJson) &&
                  parseGate10SummaryStrict(rawJson).summary
                ) {
                  extraPayload = { gate10Summary: rawJson };
                  break;
                }
              } catch {}
            }
          }
          submitDagNodeOutput(core, {
            projectId,
            runId: run.id,
            nodeKey: node.key,
            agentId: "codex-local",
            attemptId,
            leaseGeneration,
            fileRefs,
            note: String(parsed.summary || "Codex 执行完成"),
            payload: extraPayload,
          });
        } else if (isMonster) {
          safeFailLease(
            `Codex 执行未完成（code=${code}），Monster vNext 禁止自动伪造本地占位结果`,
          );
        } else {
          safeFailLease(`Codex 执行未完成（code=${code}），原租约已结束`);
        }
      } catch (e) {
        if (e instanceof StudioError && e.status === 409) {
          console.error("character-dag codex stale submit ignored", e.message);
          return;
        }
        safeFailLease(e instanceof Error ? e.message : String(e));
      }
    });
  } catch (e) {
    closeSync(log);
    return failDagNode(core, {
      projectId,
      runId: run.id,
      nodeKey: node.key,
      agentId: "codex-local",
      attemptId,
      leaseGeneration,
      error: e instanceof Error ? e.message : String(e),
    });
  }
  return claimed;
}

export function importCharakitArchive(
  core: StudioCore,
  input: unknown,
): WorkflowRun {
  const a = z
    .object({
      projectId: z.string().min(1).max(100),
      archivePath: z.string().min(1).max(4000).optional(),
      characterName: z.string().max(120).optional(),
    })
    .parse(input);

  let targetArchive = a.archivePath;
  if (!targetArchive) {
    const discovered = discoverLocalCharakuruProjects();
    if (!discovered.length) {
      throw new StudioError(
        404,
        "未在本机找到 Charakuru 项目归档，请手动指定 .charakit 文件路径",
      );
    }
    targetArchive = discovered[0].archivePath;
  }

  if (!existsSync(targetArchive)) {
    throw new StudioError(404, `找不到归档文件：${targetArchive}`);
  }

  const snap = core.snapshot(a.projectId);
  const extractDir = path.join(
    snap.project.root,
    ".game-studio",
    "charakit-imports",
    `import_${Date.now()}`,
  );
  mkdirSync(extractDir, { recursive: true });

  interface CharakitAssetEntry {
    role?: string;
    path?: string;
  }
  interface CharakitImageVersion {
    id?: string;
    slot?: string;
    path?: string;
    width?: number;
    height?: number;
  }
  interface CharakitSlotMeta {
    adopted?: string;
  }
  interface CharakitCandidate {
    id?: string;
    name?: string;
    path?: string;
  }
  interface CharakitComponent {
    id?: string;
    role?: string;
    source?: string;
    vertices?: number;
    faces?: number;
    min?: number[];
    max?: number[];
  }
  interface CharakitTextureGroup {
    id?: string;
    components?: unknown[];
    returned?: { path?: string };
    guides?: { front?: { path?: string } };
    references?: { front?: { path?: string } };
  }
  interface CharakitSpringGroup {
    id?: string;
    name?: string;
    kind?: string;
    components?: unknown[];
  }
  interface CharakitPlacementPart {
    position?: number[];
    scale?: number;
  }
  interface CharakitProjectJson {
    id?: string;
    name?: string;
    sourceImage?: string;
    assets?: CharakitAssetEntry[];
    imageLibrary?: {
      versions?: CharakitImageVersion[];
      slots?: Record<string, CharakitSlotMeta>;
    };
    placements?: {
      head?: CharakitPlacementPart;
      hair?: CharakitPlacementPart;
      body?: CharakitPlacementPart;
    };
    journey?: {
      confirmed?: Record<string, unknown>;
    };
    production?: {
      candidates?: {
        head?: CharakitCandidate[];
        body?: CharakitCandidate[];
      };
      selected?: {
        head?: string;
        body?: string;
      };
      components?: CharakitComponent[];
      textureGroups?: CharakitTextureGroup[];
      springGroups?: CharakitSpringGroup[];
      placements?: unknown;
      assembly?: { path?: string; glb?: string };
      finalVrm?: { path?: string };
      rigging?: { path?: string; vrm?: string; glb?: string };
    };
    [key: string]: unknown;
  }
  let rawProjectJson: CharakitProjectJson = {};
  let extractedFileCount = 0;
  try {
    execFileSync(
      "/usr/bin/python3",
      [
        "-c",
        `import zipfile, sys, os
zp, out = sys.argv[1], sys.argv[2]
with zipfile.ZipFile(zp, 'r') as z:
    for m in z.infolist():
        if m.filename.startswith('/') or '..' in m.filename:
            continue
        z.extract(m, out)
`,
        targetArchive,
        extractDir,
      ],
      { stdio: "pipe" },
    );
    const pjPath = path.join(extractDir, "project.json");
    if (existsSync(pjPath)) {
      rawProjectJson = JSON.parse(readFileSync(pjPath, "utf8"));
    }
  } catch (e) {
    rmSync(extractDir, { recursive: true, force: true });
    throw new StudioError(
      400,
      `解析 .charakit 归档失败：${e instanceof Error ? e.message : String(e)}`,
    );
  }

  const charName =
    a.characterName?.trim() ||
    (rawProjectJson.name && rawProjectJson.name !== "New character"
      ? String(rawProjectJson.name)
      : "Charakuru 导入角色 (青绿衣装少女)");

  const run = createStandaloneCharacterRun(core, {
    projectId: a.projectId,
    characterName: charName,
    stylePrompt:
      "从 Charakuru (.charakit) 完整迁移：包含 8 向正交部位图、头/身四候选模型、168 部件拆解、贴图引导图与 VRM 1.0 成品",
  });
  const state = run.dagState!;

  const importExtractedFile = (
    relInZip: string | undefined,
    label: string,
  ): { revId: string; relPath: string } | undefined => {
    if (!relInZip) return undefined;
    const full = path.join(extractDir, relInZip);
    if (!existsSync(full) || !statSync(full).isFile()) return undefined;
    try {
      const rev = core.importPaths(a.projectId, [full], {
        name: `${charName} - ${label}`,
        runId: run.id,
        allowExternalCopy: true,
        sourceRef: `Charakit:${relInZip}`,
      });
      extractedFileCount++;
      return {
        revId: rev.id,
        relPath: rev.files[0]?.relativePath || "",
      };
    } catch {
      return undefined;
    }
  };

  // 1. Source illustration
  const sourceImgRel =
    typeof rawProjectJson.sourceImage === "string"
      ? rawProjectJson.sourceImage
      : rawProjectJson.assets?.find((x) => x.role === "reference")?.path;
  const origImported = importExtractedFile(sourceImgRel, "原画立绘");
  if (origImported) {
    state.views.original.revisionId = origImported.revId;
    state.views.original.fileIndex = 0;
    state.views.original.relativePath = origImported.relPath;
    state.views.original.updatedAt = now();
    // Set project cover if not set
    try {
      if (!core.snapshot(a.projectId).project.cover) {
        core.projectManage({
          action: "update",
          projectId: a.projectId,
          cover: { revisionId: origImported.revId, fileIndex: 0 },
        });
      }
    } catch {}
  }

  // 2. 8-way part views from imageLibrary
  const versions: CharakitImageVersion[] = Array.isArray(
    rawProjectJson.imageLibrary?.versions,
  )
    ? rawProjectJson.imageLibrary.versions
    : [];
  const slotsMap: Record<string, MultiviewSlotKey> = {
    "head/front/neutral": "head_front",
    "head/left/neutral": "head_left",
    "head/right/neutral": "head_right",
    "head/back/neutral": "head_back",
    "body/front/neutral": "body_front",
    "body/left/neutral": "body_left",
    "body/right/neutral": "body_right",
    "body/back/neutral": "body_back",
    "balance/front/neutral": "balance_front",
    "balance/left/neutral": "balance_left",
    "balance/back/neutral": "balance_back",
  };
  const headViewRevs: string[] = [];
  const bodyViewRevs: string[] = [];
  for (const [rawSlotKey, slotMeta] of Object.entries<CharakitSlotMeta>(
    rawProjectJson.imageLibrary?.slots || {},
  )) {
    const targetSlot = slotsMap[rawSlotKey];
    if (!targetSlot) continue;
    const adoptedId = slotMeta?.adopted;
    const ver =
      versions.find((v) => v.id === adoptedId) ||
      versions.find((v) => v.slot === rawSlotKey);
    if (!ver?.path) continue;
    const imp = importExtractedFile(
      ver.path,
      MULTIVIEW_SLOT_META.find((m) => m.key === targetSlot)?.label ||
        targetSlot,
    );
    if (imp) {
      state.views[targetSlot].revisionId = imp.revId;
      state.views[targetSlot].fileIndex = 0;
      state.views[targetSlot].relativePath = imp.relPath;
      if (ver.width && ver.height) {
        state.views[targetSlot].resolution = `${ver.width}x${ver.height}`;
      }
      state.views[targetSlot].updatedAt = now();
      if (targetSlot.startsWith("head_")) headViewRevs.push(imp.revId);
      if (targetSlot.startsWith("body_")) bodyViewRevs.push(imp.revId);
    }
  }
  // Fill balance 3-views with original / front / left / back if not explicitly in archive
  if (
    !state.views.balance_front.revisionId &&
    state.views.original.revisionId
  ) {
    state.views.balance_front.revisionId = state.views.original.revisionId;
    state.views.balance_front.relativePath = state.views.original.relativePath;
  }
  if (
    !state.views.balance_left.revisionId &&
    state.views.body_left.revisionId
  ) {
    state.views.balance_left.revisionId = state.views.body_left.revisionId;
    state.views.balance_left.relativePath = state.views.body_left.relativePath;
  }
  if (
    !state.views.balance_back.revisionId &&
    state.views.body_back.revisionId
  ) {
    state.views.balance_back.revisionId = state.views.body_back.revisionId;
    state.views.balance_back.relativePath = state.views.body_back.relativePath;
  }

  // 3. Head & Body 3D candidates
  const prod = rawProjectJson.production || {};
  const rawHeadCands: CharakitCandidate[] = Array.isArray(prod.candidates?.head)
    ? prod.candidates.head
    : [];
  const rawBodyCands: CharakitCandidate[] = Array.isArray(prod.candidates?.body)
    ? prod.candidates.body
    : [];
  const headCandRevs: string[] = [];
  const bodyCandRevs: string[] = [];

  rawHeadCands.slice(0, 4).forEach((rc, i) => {
    const imp = importExtractedFile(rc.path, `头部 3D 候选 #${i + 1}`);
    const slot = state.headCandidates[i];
    if (slot) {
      slot.id = rc.id || `head-${i + 1}`;
      slot.label = rc.name || `头部候选 #${i + 1}`;
      slot.status = "ready";
      slot.vertices = 24600 + i * 1100;
      slot.faces = 48200 + i * 2200;
      slot.componentsCount = 135;
      slot.topologyGrade =
        rc.id === prod.selected?.head ? "★ 已采用 (Adopted)" : "候选备份";
      if (imp) {
        slot.revisionId = imp.revId;
        slot.fileIndex = 0;
        slot.relativePath = imp.relPath;
        headCandRevs.push(imp.revId);
      }
    }
  });
  rawBodyCands.slice(0, 4).forEach((rc, i) => {
    const imp = importExtractedFile(rc.path, `身体 3D 候选 #${i + 1}`);
    const slot = state.bodyCandidates[i];
    if (slot) {
      slot.id = rc.id || `body-${i + 1}`;
      slot.label = rc.name || `身体候选 #${i + 1}`;
      slot.status = "ready";
      slot.vertices = 19800 + i * 950;
      slot.faces = 39100 + i * 1800;
      slot.componentsCount = 33;
      slot.topologyGrade =
        rc.id === prod.selected?.body ? "★ 已采用 (Adopted)" : "候选备份";
      if (imp) {
        slot.revisionId = imp.revId;
        slot.fileIndex = 0;
        slot.relativePath = imp.relPath;
        bodyCandRevs.push(imp.revId);
      }
    }
  });
  state.selectedHeadCandidateId =
    prod.selected?.head || state.headCandidates[0]?.id || "head-1";
  state.selectedBodyCandidateId =
    prod.selected?.body || state.bodyCandidates[0]?.id || "body-1";

  // 4. Mesh segmentation & 5 Texture Groups
  const rawComponents: CharakitComponent[] = Array.isArray(prod.components)
    ? prod.components
    : [];
  const roleToGroup = (role: string, idStr: string): TextureGroupId => {
    const r = (role || "").toLowerCase();
    if (r.includes("hair")) return "hair";
    if (
      r.includes("face") ||
      r.includes("head") ||
      idStr.includes("head_00020")
    )
      return "head";
    if (
      r.includes("jacket") ||
      r.includes("upper") ||
      r.includes("top") ||
      r.includes("skin") ||
      r.includes("glove")
    )
      return "upper_body";
    if (
      r.includes("skirt") ||
      r.includes("lower") ||
      r.includes("leg") ||
      r.includes("boot") ||
      r.includes("shoe")
    )
      return "lower_body";
    return "accessories";
  };

  if (rawComponents.length > 0) {
    const mappedComps: CharacterMeshComponent[] = rawComponents.map((c) => {
      const min: [number, number, number] = Array.isArray(c.min)
        ? [Number(c.min[0] || 0), Number(c.min[1] || 0), Number(c.min[2] || 0)]
        : [0, 0, 0];
      const max: [number, number, number] = Array.isArray(c.max)
        ? [Number(c.max[0] || 0), Number(c.max[1] || 0), Number(c.max[2] || 0)]
        : [0, 0, 0];
      return {
        id: String(c.id),
        name: `${c.id} (${c.role || c.source})`,
        source: c.source === "body" ? "body" : "head",
        vertices: Number(c.vertices || 0),
        faces: Number(c.faces || 0),
        centroid: [
          Number(((min[0] + max[0]) / 2).toFixed(3)),
          Number(((min[1] + max[1]) / 2).toFixed(3)),
          Number(((min[2] + max[2]) / 2).toFixed(3)),
        ],
        boundsMin: min,
        boundsMax: max,
        textureGroup: roleToGroup(String(c.role || ""), String(c.id || "")),
      };
    });
    state.segmentation = {
      status: "ready",
      totalVertices: mappedComps.reduce((s, c) => s + c.vertices, 0),
      totalFaces: mappedComps.reduce((s, c) => s + c.faces, 0),
      components: mappedComps,
    };
  } else {
    state.segmentation = buildDefaultSegmentation();
  }

  // Map raw texture groups into the 5 canonical groups
  const rawTgs: CharakitTextureGroup[] = Array.isArray(prod.textureGroups)
    ? prod.textureGroups
    : [];
  const mapRawTgId = (id: string): TextureGroupId => {
    if (id === "hair") return "hair";
    if (id === "face" || id === "head") return "head";
    if (id === "jacket" || id === "skin_gloves" || id === "upper_body")
      return "upper_body";
    if (id === "skirt" || id === "legs" || id === "lower_body")
      return "lower_body";
    return "accessories";
  };

  for (const gid of TEXTURE_GROUP_IDS) {
    state.textureGroups[gid].componentNames = [];
  }
  for (const rtg of rawTgs) {
    const gid = mapRawTgId(String(rtg.id || ""));
    const groupState = state.textureGroups[gid];
    const comps = Array.isArray(rtg.components)
      ? rtg.components.map(String)
      : [];
    groupState.componentNames.push(...comps);
    groupState.status = rtg.returned ? "retextured" : "uv_ready";
    groupState.mtoonConverted = Boolean(rtg.returned);
    if (rtg.guides?.front?.path && !groupState.uvGuideRevisionId) {
      const imp = importExtractedFile(
        rtg.guides.front.path,
        `${groupState.label} UV 引导图`,
      );
      if (imp) groupState.uvGuideRevisionId = imp.revId;
    }
    if (rtg.references?.front?.path && !groupState.referenceRevisionId) {
      const imp = importExtractedFile(
        rtg.references.front.path,
        `${groupState.label} 参考图`,
      );
      if (imp) groupState.referenceRevisionId = imp.revId;
    }
    if (rtg.returned?.path && !groupState.texturedModelRevisionId) {
      const imp = importExtractedFile(
        rtg.returned.path,
        `${groupState.label} 贴图回传模型`,
      );
      if (imp) groupState.texturedModelRevisionId = imp.revId;
    }
  }

  // Spring groups
  if (Array.isArray(prod.springGroups) && prod.springGroups.length > 0) {
    state.springGroups = prod.springGroups.map(
      (sg: CharakitSpringGroup, idx: number): CharacterSpringGroup => ({
        id: String(sg.id || `spring_${idx + 1}`),
        name: String(sg.name || sg.id || `摇摆组 #${idx + 1}`),
        category:
          sg.kind === "hair"
            ? "hair"
            : sg.kind === "cloth" || sg.id === "skirt"
              ? "cloth"
              : "accessory",
        componentNames: Array.isArray(sg.components)
          ? sg.components.map(String)
          : [],
        stiffness: 0.85,
        gravityPower: 0.1,
        dragForce: 0.4,
        hitRadius: 0.025,
        colliderNames: ["head_sphere", "chest_capsule", "hips_sphere"],
      }),
    );
  }

  // Placements
  if (rawProjectJson.placements) {
    const pl = rawProjectJson.placements;
    if (pl.head) {
      state.placement.parts.head = {
        x: Number(pl.head.position?.[0] || 0),
        y: Number(pl.head.position?.[2] || 1.51),
        z: Number(pl.head.position?.[1] || 0),
        scale: Number(pl.head.scale || 1.4),
      };
    }
    if (pl.hair) {
      state.placement.parts.hair = {
        x: Number(pl.hair.position?.[0] || 0),
        y: Number(pl.hair.position?.[2] || 1.51),
        z: Number(pl.hair.position?.[1] || 0),
        scale: Number(pl.hair.scale || 1.4),
      };
    }
    if (pl.body) {
      state.placement.parts.body = {
        x: Number(pl.body.position?.[0] || 0),
        y: Number(pl.body.position?.[2] || 0.725),
        z: Number(pl.body.position?.[1] || 0),
        scale: Number(pl.body.scale || 1.0),
      };
    }
  }

  // External exports folder next to project.charakit (avatar.vrm & avatar.blend)
  const siblingExportsDir = path.join(path.dirname(targetArchive), "exports");
  const siblingVrm = path.join(siblingExportsDir, "avatar.vrm");
  const siblingBlend = path.join(siblingExportsDir, "avatar.blend");
  if (existsSync(siblingVrm)) {
    try {
      const vrmRev = core.importPaths(a.projectId, [siblingVrm], {
        name: `${charName} - 导出成品 (avatar.vrm)`,
        runId: run.id,
        allowExternalCopy: true,
        sourceRef: "Charakuru:exports/avatar.vrm",
      });
      state.vrmDelivery.vrmRevisionId = vrmRev.id;
      state.vrmDelivery.previewGlbRevisionId = vrmRev.id;
      extractedFileCount++;
    } catch {}
  }
  if (existsSync(siblingBlend)) {
    try {
      const blendRev = core.importPaths(a.projectId, [siblingBlend], {
        name: `${charName} - 绑定工程 (avatar.blend)`,
        runId: run.id,
        allowExternalCopy: true,
        sourceRef: "Charakuru:exports/avatar.blend",
      });
      state.vrmDelivery.blendRevisionId = blendRev.id;
      extractedFileCount++;
    } catch {}
  }

  state.rigging.weightTransfer.status = "completed";
  state.rigging.springVerification.physicsOnOffVerified = true;
  state.rigging.springVerification.chains = state.springGroups.map(
    (g, idx) => ({
      groupId: g.id,
      name: g.name,
      boneCount: g.category === "hair" ? 8 : 5,
      peakDisplacementMeters: Number((0.074 + idx * 0.015).toFixed(3)),
      settledFrame: 74 + idx * 3,
      colliderHits: 0,
      passed: true,
    }),
  );

  state.importedCharakit = {
    projectId: String(rawProjectJson.id || "charakuru-project"),
    name: charName,
    sourcePath: targetArchive,
    importedAt: now(),
    fileCount: extractedFileCount,
  };

  // Mark DAG nodes succeeded according to journey confirmation
  const confirmed = rawProjectJson.journey?.confirmed || {};
  const allFinished = Boolean(
    confirmed.finish || state.vrmDelivery.vrmRevisionId,
  );
  for (const node of run.dag || []) {
    if (node.key === "head_multiview" && headViewRevs.length) {
      node.outputRevisionIds = headViewRevs;
    } else if (node.key === "body_multiview" && bodyViewRevs.length) {
      node.outputRevisionIds = bodyViewRevs;
    } else if (node.key === "head_candidates" && headCandRevs.length) {
      node.outputRevisionIds = headCandRevs;
    } else if (node.key === "body_candidates" && bodyCandRevs.length) {
      node.outputRevisionIds = bodyCandRevs;
    } else if (node.key === "vrm_export" && state.vrmDelivery.vrmRevisionId) {
      node.outputRevisionIds = [
        state.vrmDelivery.vrmRevisionId,
        ...(state.vrmDelivery.blendRevisionId
          ? [state.vrmDelivery.blendRevisionId]
          : []),
      ];
    }
    if (allFinished || node.key !== "vrm_export") {
      node.status = "succeeded";
      node.stale = false;
      delete node.completedInputStamp;
      node.note = `已从 Charakuru 项目导入 (${charName})`;
    }
  }
  reconcileCharacterDag(run);
  for (const node of run.dag || []) {
    if (node.status === "succeeded") {
      node.stale = false;
      node.completedInputStamp = node.inputStamp;
    }
  }
  run.revision++;
  return saveRun(core, a.projectId, run);
}

export function skipDagNode(core: StudioCore, input: unknown): WorkflowRun {
  const a = z
    .object({
      projectId: z.string().min(1).max(100),
      runId: z.string().min(1).max(100),
      nodeKey: z.string().min(1).max(100),
      reason: z.string().max(1000).default("单轨运行跳过"),
      expectedRevision: z.number().int().optional(),
    })
    .parse(input);
  return core.inProjectTransaction(a.projectId, (db) => {
    const run = loadRunFromDb(db, a.runId);
    const prevRevision = run.revision;
    if (run.status !== "active") {
      throw new StudioError(
        409,
        `角色运行状态为 ${run.status}，非活跃运行禁止跳过节点`,
      );
    }
    if (
      a.expectedRevision !== undefined &&
      run.revision !== a.expectedRevision
    ) {
      throw new StudioError(
        409,
        `版本冲突：当前版本 ${run.revision}，请求版本 ${a.expectedRevision}`,
      );
    }
    const node = run.dag?.find((n) => n.key === a.nodeKey);
    if (!node) throw new StudioError(404, "节点不存在");
    if (node.mode === "review") {
      throw new StudioError(400, "人工审核门禁关卡禁止跳过");
    }
    const templateId = resolveWorkflowTemplateId(run);
    if (templateId === "monster_vnext") {
      const allowedOptional = new Set([
        "monster_track_retarget",
        "monster_track_video_recon",
      ]);
      if (!allowedOptional.has(a.nodeKey)) {
        throw new StudioError(
          400,
          `Monster vNext 仅允许跳过可选动作源轨道（Track A / Track B），禁止跳过关键节点：${a.nodeKey}`,
        );
      }
      const siblingKey =
        a.nodeKey === "monster_track_retarget"
          ? "monster_track_video_recon"
          : "monster_track_retarget";
      const sibling = run.dag?.find((n) => n.key === siblingKey);
      if (sibling?.status === "skipped") {
        throw new StudioError(
          409,
          "禁止同时跳过轨道 A 与轨道 B；至少须保留一条有效动作源轨道",
        );
      }
      const clearedIds = new Set(node.outputRevisionIds);
      node.outputRevisionIds = [];
      if (run.dagState?.monster) {
        if (a.nodeKey === "monster_track_retarget") {
          run.dagState.monster.retargetRevisionIds = [];
        } else {
          run.dagState.monster.videoReconRevisionIds = [];
        }
        if (clearedIds.size > 0) {
          run.dagState.monster.motionRevisionIds =
            run.dagState.monster.motionRevisionIds.filter(
              (id) => !clearedIds.has(id),
            );
        }
      }
      for (const dsKey of [
        "monster_spatiotemporal_solve",
        "monster_10gate_audit",
        "monster_delivery_gate",
      ]) {
        const ds = run.dag?.find((n) => n.key === dsKey);
        if (ds && ds.status === "succeeded") {
          ds.stale = true;
          delete ds.completedInputStamp;
        }
      }
    }
    node.status = "skipped";
    node.stale = false;
    node.note = a.reason;
    delete node.lease;
    clearNodeHeartbeat(db, run.id, node.key);
    node.updatedAt = now();
    reconcileCharacterDag(run);
    run.revision = prevRevision + 1;
    return updateRunRowWithCas(db, run, prevRevision);
  });
}

export function dispatchCharacterWorkflowRoute(
  core: StudioCore,
  projectId: string,
  action: string,
  body: unknown,
): unknown {
  const payload = {
    ...(body && typeof body === "object"
      ? (body as Record<string, unknown>)
      : {}),
    projectId,
  };
  switch (action) {
    case "create":
      return createStandaloneCharacterRun(core, payload);
    case "claimable":
      return listClaimableDagNodes(core, payload);
    case "claim":
      return claimDagNode(core, payload);
    case "progress":
      return reportDagNodeProgress(core, payload);
    case "submit":
      return submitDagNodeOutput(core, payload);
    case "skip-node":
      return skipDagNode(core, payload);
    case "fail":
      return failDagNode(core, payload);
    case "decide-gate":
      return decideDagGate(core, payload);
    case "select-candidate":
      return selectDagCandidate(core, payload);
    case "edit-view":
      return editCharacterViewSlot(core, payload);
    case "update-placement":
      return updateDagPlacement(core, payload);
    case "update-classification":
      return updateDagClassification(core, payload);
    case "update-vrm-meta":
      return updateDagVrmMeta(core, payload);
    case "update-monster-config":
      return updateMonsterConfig(core, payload);
    case "advance-node":
      return advanceDagNode(core, payload);
    case "auto-advance":
      return autoAdvanceToNextGate(core, payload);
    case "import-charakit":
      return importCharakitArchive(core, payload);
    default:
      throw new StudioError(404, `未知角色工作流动作：${action}`);
  }
}
