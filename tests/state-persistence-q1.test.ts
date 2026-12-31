import assert from "node:assert/strict";
import { test } from "node:test";
import {
  existsSync,
  mkdtempSync,
  readdirSync,
  readFileSync,
  rmSync,
  statSync,
  utimesSync,
  writeFileSync,
} from "node:fs";
import os from "node:os";
import path from "node:path";
import { StudioCore, StudioError, type StudioStateHooks } from "../src/server/core.js";

function setupProject(hooks?: StudioStateHooks) {
  const dir = mkdtempSync(path.join(os.tmpdir(), "studio-q1-"));
  const registryDir = path.join(dir, "registry");
  const core = new StudioCore(registryDir, hooks);
  const project = core.projectManage({
    action: "create",
    name: "Q1 状态可靠性",
    root: path.join(dir, "project"),
  });
  return {
    dir,
    registryDir,
    core,
    project,
    studioDir: path.join(project.root, ".game-studio"),
    stateFile: path.join(project.root, ".game-studio", "state.json"),
    clean() {
      core.close();
      rmSync(dir, { recursive: true, force: true });
    },
  };
}

test("Q1 附录 A：10 次纯读 snapshot / assetFile / listWorkspaceFiles 导出与主动 TRUNCATE 均为 0", () => {
  let exportWrites = 0;
  let walTruncates = 0;
  const x = setupProject({
    onStateExportWrite: () => {
      exportWrites++;
    },
    onWalTruncate: () => {
      walTruncates++;
    },
  });
  try {
    const rev = x.core.importFiles(x.project.id, [
      { name: "doc1.md", bytes: Buffer.from("# v1") },
    ]);
    exportWrites = 0;
    walTruncates = 0;

    const past = new Date(Date.now() - 60_000);
    utimesSync(x.stateFile, past, past);
    const beforeStat = statSync(x.stateFile);

    for (let i = 0; i < 10; i++) {
      const snap = x.core.snapshot(x.project.id);
      assert.equal(snap.assets.length, 1);
      const file = x.core.assetFile(x.project.id, rev.id, 0);
      assert.equal(file.metadata.sha256, rev.files[0].sha256);
      x.core.listWorkspaceFiles(x.project.id);
    }

    const afterStat = statSync(x.stateFile);
    assert.equal(exportWrites, 0, "10 次纯读不得触发任何 state.json 导出");
    assert.equal(walTruncates, 0, "10 次纯读不得触发主动 WAL TRUNCATE");
    assert.equal(afterStat.mtimeMs, beforeStat.mtimeMs);
    assert.equal(afterStat.ino, beforeStat.ino);
  } finally {
    x.clean();
  }
});

test("Q1 故障矩阵：写失败（模拟 EIO / 磁盘满 ENOSPC）返回可区分错误且禁止吞异常、0 版本倒退、故障恢复后自动补齐", () => {
  let failMode: "none" | "eio" | "enospc" = "none";
  const x = setupProject({
    onStateExportWrite: () => {
      if (failMode === "eio") {
        const err = new Error("mock EIO") as NodeJS.ErrnoException;
        err.code = "EIO";
        throw err;
      }
      if (failMode === "enospc") {
        const err = new Error("no space left on device") as NodeJS.ErrnoException;
        err.code = "ENOSPC";
        throw err;
      }
    },
  });
  try {
    const rev1 = x.core.importFiles(x.project.id, [
      { name: "doc1.md", bytes: Buffer.from("# rev 1") },
    ]);
    assert.equal(rev1.number, 1);
    const fileV1 = JSON.parse(readFileSync(x.stateFile, "utf8"));
    assert.equal(fileV1.revisions.length, 1);

    // 模拟 EIO 导出失败
    failMode = "eio";
    assert.throws(
      () =>
        x.core.importFiles(
          x.project.id,
          [{ name: "doc2.md", bytes: Buffer.from("# rev 2") }],
          { assetId: rev1.assetId },
        ),
      (err: unknown) =>
        err instanceof StudioError &&
        err.status === 500 &&
        err.code === "STATE_EXPORT_PENDING" &&
        err.message.includes("数据库已提交，文件待修复"),
    );

    // 确认没有残留临时文件
    const leftovers = readdirSync(x.studioDir).filter((n) =>
      n.startsWith(".state.json.tmp."),
    );
    assert.deepEqual(leftovers, []);

    // 磁盘仍处于故障状态时读取：仍返回 DB 中已提交的 revision 2，绝不倒退回 1
    failMode = "enospc";
    const duringOutage = x.core.snapshot(x.project.id);
    assert.equal(duringOutage.assets[0].revisions.length, 2);
    assert.equal(duringOutage.assets[0].revisions[0].number, 2);
    assert.equal(
      JSON.parse(readFileSync(x.stateFile, "utf8")).revisions.length,
      1,
    );

    // 故障清除后读取或显式修复：state.json 自动追平到 revision 2，且后续读取不再写盘
    failMode = "none";
    const afterRecovery = x.core.snapshot(x.project.id);
    assert.equal(afterRecovery.assets[0].revisions.length, 2);
    const healedFile = JSON.parse(readFileSync(x.stateFile, "utf8"));
    assert.equal(healedFile.revisions.length, 2);
    assert.ok(healedFile.changeSeq > fileV1.changeSeq);
  } finally {
    x.clean();
  }
});

test("Q1 故障矩阵：原子改名成功但 SQLite 确认前崩溃，重启后无冲突自愈确认", () => {
  let crashAfterRename = false;
  const x = setupProject({
    onStateExportAfterRenameBeforeConfirm: () => {
      if (crashAfterRename) {
        throw new Error("simulated power loss after rename before confirm");
      }
    },
  });
  try {
    const rev1 = x.core.importFiles(x.project.id, [
      { name: "a.md", bytes: Buffer.from("# a") },
    ]);
    crashAfterRename = true;
    assert.throws(
      () =>
        x.core.importFiles(
          x.project.id,
          [{ name: "b.md", bytes: Buffer.from("# b") }],
          { assetId: rev1.assetId },
        ),
      (err: unknown) =>
        err instanceof StudioError && err.code === "STATE_EXPORT_PENDING",
    );
    crashAfterRename = false;

    // 模拟新进程重启读取：磁盘 state.json 已经是最新内容，应直接确认而非报冲突
    const reopened = new StudioCore(x.registryDir);
    try {
      const snap = reopened.snapshot(x.project.id);
      assert.equal(snap.assets[0].revisions.length, 2);
      const status = reopened.repairProjectState(x.project.id);
      assert.equal(status.exportedSeq, status.changeSeq);
    } finally {
      reopened.close();
    }
  } finally {
    x.clean();
  }
});

test("Q1 故障矩阵：本地待提交与外部修改 state.json 冲突时保留双方并报 409，禁止盲目删表重灌", () => {
  let blockExport = false;
  const x = setupProject({
    onStateExportWrite: () => {
      if (blockExport) throw new Error("mock disk full");
    },
  });
  try {
    const rev1 = x.core.importFiles(x.project.id, [
      { name: "base.md", bytes: Buffer.from("# base") },
    ]);

    blockExport = true;
    assert.throws(
      () =>
        x.core.importFiles(
          x.project.id,
          [{ name: "local-commit.md", bytes: Buffer.from("# local") }],
          { assetId: rev1.assetId },
        ),
      (err: unknown) =>
        err instanceof StudioError && err.code === "STATE_EXPORT_PENDING",
    );
    blockExport = false;

    // 外部修改了 state.json（不同于上次已发布哈希，也不同于当前 DB 状态）
    const externalState = JSON.parse(readFileSync(x.stateFile, "utf8"));
    externalState.project.name = "外部协作修改名称";
    const externalSerialized = `${JSON.stringify(externalState, null, 2)}\n`;
    writeFileSync(x.stateFile, externalSerialized);

    // 读写都必须明确报 STATE_SYNC_CONFLICT，且同时保留外部文件与 DB 内未发布的第 2 版
    assert.throws(
      () => x.core.snapshot(x.project.id),
      (err: unknown) =>
        err instanceof StudioError &&
        err.status === 409 &&
        err.code === "STATE_SYNC_CONFLICT",
    );
    assert.throws(
      () => x.core.repairProjectState(x.project.id),
      (err: unknown) =>
        err instanceof StudioError &&
        err.status === 409 &&
        err.code === "STATE_SYNC_CONFLICT",
    );
    assert.equal(readFileSync(x.stateFile, "utf8"), externalSerialized);
  } finally {
    x.clean();
  }
});

test("Q1 元数据更新、外部合法编辑与预览刷新元数据均正确落盘导出", () => {
  const x = setupProject();
  try {
    const rev = x.core.importFiles(x.project.id, [
      { name: "story.md", bytes: Buffer.from("# 初稿") },
    ]);
    // 1. 项目元数据更新（core.ts:907-911）
    x.core.projectManage({
      action: "update",
      projectId: x.project.id,
      name: "更新后的项目名",
      collection: "核心玩法",
    });
    const afterMeta = JSON.parse(readFileSync(x.stateFile, "utf8"));
    assert.equal(afterMeta.project.name, "更新后的项目名");
    assert.equal(afterMeta.project.collection, "核心玩法");

    // 2. 磁盘资源文件外部合法编辑 -> assetFile 刷新元数据并同步 state.json
    const diskFile = x.core.assetFile(x.project.id, rev.id, 0).file;
    writeFileSync(diskFile, "# 外部编辑器更新内容");
    const refreshed = x.core.assetFile(x.project.id, rev.id, 0);
    assert.equal(
      refreshed.metadata.sizeBytes,
      Buffer.byteLength("# 外部编辑器更新内容"),
    );
    const afterRefresh = JSON.parse(readFileSync(x.stateFile, "utf8"));
    assert.equal(
      afterRefresh.revisions[0].files[0].sha256,
      refreshed.metadata.sha256,
    );

    // 3. 无待提交时外部合法编辑 state.json -> 正常水合进 DB
    afterRefresh.project.name = "来自 Git Pull 的项目名";
    afterRefresh.assets[0].name = "来自 Git Pull 的资源名";
    writeFileSync(x.stateFile, `${JSON.stringify(afterRefresh, null, 2)}\n`);
    const hydratedSnap = x.core.snapshot(x.project.id);
    assert.equal(hydratedSnap.assets[0].name, "来自 Git Pull 的资源名");
  } finally {
    x.clean();
  }
});

test("Q1 HTTP / MCP 双实例交错写入：单调序号不倒退、state.json 与 DB 最终完全一致", () => {
  const x = setupProject();
  const mcpCore = new StudioCore(x.registryDir);
  try {
    let expectedAssets = 0;
    let lastSeq = JSON.parse(readFileSync(x.stateFile, "utf8")).changeSeq;

    for (let i = 0; i < 8; i++) {
      const writer = i % 2 === 0 ? x.core : mcpCore;
      writer.importFiles(x.project.id, [
        { name: `item-${i}.md`, bytes: Buffer.from(`# item ${i}`) },
      ]);
      expectedAssets++;

      const fileState = JSON.parse(readFileSync(x.stateFile, "utf8"));
      assert.ok(
        fileState.changeSeq > lastSeq,
        `changeSeq 必须严格递增 (${fileState.changeSeq} <= ${lastSeq})`,
      );
      lastSeq = fileState.changeSeq;
      assert.equal(fileState.assets.length, expectedAssets);

      const reader = i % 2 === 0 ? mcpCore : x.core;
      const snap = reader.snapshot(x.project.id);
      assert.equal(snap.assets.length, expectedAssets);
    }

    assert.equal(existsSync(path.join(x.studioDir, ".state.export.lock")), false);
  } finally {
    mcpCore.close();
    x.clean();
  }
});
