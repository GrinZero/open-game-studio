import { execFile } from "node:child_process";
import { promisify } from "node:util";
import { randomUUID, createHash } from "node:crypto";
import { mkdirSync, realpathSync, writeFileSync } from "node:fs";
import path from "node:path";
import { z } from "zod";
import { StudioCore, StudioError } from "./core.js";
import {
  MULTIVIEW_SLOT_META,
  isKnownDagNodeKey,
  type MultiviewSlotKey,
} from "../shared/character-dag.js";
import {
  characterCodexContext,
  viewNodeKey,
} from "../shared/character-workflow-guidance.js";
import {
  characterWorkbenchUrl,
  characterProductionPrompt,
  codexNewSessionUrl,
} from "../shared/codex-collaboration.js";
import type { ProjectChangeVersionResponse } from "../shared/snapshot-sync.js";

export function projectChangeVersion(
  core: StudioCore,
  projectId: string,
  options?: {
    verifyExternalState?: boolean;
    externalCheckIntervalMs?: number;
  },
): ProjectChangeVersionResponse {
  return core.readSyncCursor(projectId, options);
}

/**
 * Legacy 4-table full JSON digest — retained strictly for shadow-mode verification
 * tests to prove zero missed changes vs lightweight changeSeq/liveSeq.
 */
export function legacyFullTableChangeDigest(
  core: StudioCore,
  projectId: string,
) {
  const { db, project } = core.db(projectId);
  try {
    const digest = createHash("sha256").update(project.updatedAt);
    digest.update(
      String(
        db.prepare("SELECT COALESCE(MAX(seq), 0) AS seq FROM events").get()!
          .seq,
      ),
    );
    const liveSeqRow = db
      .prepare("SELECT value FROM meta WHERE key='liveSeq'")
      .get() as { value: string } | undefined;
    digest.update(`liveSeq:${liveSeqRow?.value ?? "0"}`);
    for (const table of ["assets", "canvases", "runs", "tasks"]) {
      digest.update(
        JSON.stringify(
          db
            .prepare(
              `SELECT id, json_extract(data, '$.revision') AS revision, json_extract(data, '$.graphRevision') AS graphRevision, json_extract(data, '$.layoutRevision') AS layoutRevision FROM ${table} ORDER BY id`,
            )
            .all(),
        ),
      );
    }
    return { version: digest.digest("hex") };
  } finally {
    db.close();
  }
}

export interface ProjectChangeSubscriber {
  onChange: (state: ProjectChangeVersionResponse) => void;
  onKeepalive?: () => void;
  onError?: (error: unknown) => void;
}

interface WatchedProjectEntry {
  projectId: string;
  latest: ProjectChangeVersionResponse;
  subscribers: Set<ProjectChangeSubscriber>;
  timer: ReturnType<typeof setInterval>;
  ticks: number;
}

/**
 * Single shared watcher per project: multiple HTTP SSE connections to the same
 * project share one lightweight single-row sequence poll (zero 4-table scans).
 */
export class ProjectChangeHub {
  private watchers = new Map<string, WatchedProjectEntry>();
  private pollCount = 0;

  constructor(
    private core: StudioCore,
    private pollIntervalMs = 500,
    private keepaliveEveryTicks = 30,
  ) {}

  getStats() {
    let totalSubscribers = 0;
    for (const w of this.watchers.values()) {
      totalSubscribers += w.subscribers.size;
    }
    return {
      watchedProjects: this.watchers.size,
      totalSubscribers,
      pollCount: this.pollCount,
    };
  }

  subscribe(
    projectId: string,
    subscriber: ProjectChangeSubscriber,
  ): () => void {
    let entry = this.watchers.get(projectId);
    if (!entry) {
      const initial = projectChangeVersion(this.core, projectId);
      this.pollCount++;
      const subscribers = new Set<ProjectChangeSubscriber>();
      const timer = setInterval(() => {
        const active = this.watchers.get(projectId);
        if (!active || active.subscribers.size === 0) return;
        try {
          const next = projectChangeVersion(this.core, projectId);
          this.pollCount++;
          if (next.version !== active.latest.version) {
            active.latest = next;
            for (const sub of [...active.subscribers]) {
              try {
                sub.onChange(next);
              } catch {}
            }
          } else if (++active.ticks % this.keepaliveEveryTicks === 0) {
            for (const sub of [...active.subscribers]) {
              try {
                sub.onKeepalive?.();
              } catch {}
            }
          }
        } catch (error) {
          this.watchers.delete(projectId);
          clearInterval(active.timer);
          for (const sub of [...active.subscribers]) {
            try {
              sub.onError?.(error);
            } catch {}
          }
        }
      }, this.pollIntervalMs);
      timer.unref();
      entry = {
        projectId,
        latest: initial,
        subscribers,
        timer,
        ticks: 0,
      };
      this.watchers.set(projectId, entry);
    }
    entry.subscribers.add(subscriber);
    subscriber.onChange(entry.latest);

    let unsubscribed = false;
    return () => {
      if (unsubscribed) return;
      unsubscribed = true;
      const active = this.watchers.get(projectId);
      if (!active) return;
      active.subscribers.delete(subscriber);
      if (active.subscribers.size === 0) {
        clearInterval(active.timer);
        this.watchers.delete(projectId);
      }
    };
  }

  close() {
    for (const entry of this.watchers.values()) {
      clearInterval(entry.timer);
    }
    this.watchers.clear();
  }
}

export function prepareCharacterSession(
  core: StudioCore,
  projectId: string,
  input: unknown,
  port = Number(process.env.PORT || 4310),
) {
  const args = z
    .object({
      runId: z.string().min(1).max(100),
      nodeKey: z.string().min(1).max(100),
      slotKey: z.string().optional(),
      expectedRevision: z.number().int().nonnegative(),
      referenceRevisionIds: z.array(z.string().min(1).max(100)).max(100),
      prompt: z.string().max(20000),
    })
    .parse(input);
  const snapshot = core.snapshot(projectId);
  const run = snapshot.runs.find((item) => item.id === args.runId);
  if (!run) throw new StudioError(404, "角色制作记录不存在");
  if (run.revision !== args.expectedRevision)
    throw new StudioError(409, "角色进度已更新，请核对当前目标后重新打开会话");
  const hasNode = run.dag?.length
    ? run.dag.some((node) => node.key === args.nodeKey)
    : isKnownDagNodeKey(args.nodeKey);
  if (!hasNode)
    throw new StudioError(400, "角色制作步骤不存在");
  if (
    args.slotKey &&
    (!MULTIVIEW_SLOT_META.some((slot) => slot.key === args.slotKey) ||
      viewNodeKey(args.slotKey as MultiviewSlotKey) !== args.nodeKey)
  )
    throw new StudioError(400, "视图槽位与制作步骤不匹配");
  const context = characterCodexContext(snapshot, run, args.nodeKey, {
    slotKey: args.slotKey as MultiviewSlotKey | undefined,
    referenceRevisionIds: args.referenceRevisionIds,
    prompt: args.prompt,
  });
  for (const revision of context.revisions)
    revision.files.forEach((_file, index) =>
      core.assetFile(projectId, revision.id, index),
    );
  const root = realpathSync(snapshot.project.root);
  const directory = path.join(root, ".game-studio", "codex-collaboration");
  mkdirSync(directory, { recursive: true });
  const relative = path.relative(root, realpathSync(directory));
  if (relative.startsWith("..") || path.isAbsolute(relative))
    throw new StudioError(403, "角色协作目录位于项目之外");
  const contextFile = path.join(directory, `${randomUUID()}.md`);
  const workbenchUrl = characterWorkbenchUrl(
    projectId,
    run.id,
    args.nodeKey,
    port,
  );
  writeFileSync(
    contextFile,
    `${characterProductionPrompt(context)}\n\n右侧工作台：${workbenchUrl}\n`,
    { flag: "wx" },
  );
  const prompt = `请读取角色制作任务文件：${contextFile}\n按照其中指定的角色、目标槽位、固定参考版本和制作要求开始工作，产物与进度回填右侧工作台。之后我会在这个对话中继续调整，右侧会自动同步。\n工作台：${workbenchUrl}`;
  return {
    contextFile,
    workbenchUrl,
    url: codexNewSessionUrl(root, prompt, workbenchUrl),
  };
}

const execute = promisify(execFile);
export async function openCharacterSession(
  core: StudioCore,
  projectId: string,
  input: unknown,
  open: (url: string) => Promise<void> = async (url) => {
    if (process.platform !== "darwin")
      throw new StudioError(503, "当前系统尚未配置 Codex 桌面会话入口");
    try {
      await execute("/usr/bin/open", ["-b", "com.openai.codex", url], {
        timeout: 10000,
        maxBuffer: 4096,
      });
    } catch {
      throw new StudioError(
        503,
        "无法打开 Codex 桌面应用，请确认应用已安装后重试",
      );
    }
  },
) {
  const session = prepareCharacterSession(core, projectId, input);
  await open(session.url);
  return { status: "open_requested", ...session };
}
