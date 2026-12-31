import assert from "node:assert/strict";
import { test } from "node:test";
import {
  existsSync,
  mkdirSync,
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
import {
  StudioCore,
  StudioError,
  type StudioStateHooks,
} from "../src/server/core.js";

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

function isSqlWriteOrCheckpoint(sql: string): boolean {
  const normalized = sql.trim().toUpperCase();
  return (
    normalized.includes("WAL_CHECKPOINT") ||
    normalized.startsWith("INSERT ") ||
    normalized.startsWith("UPDATE ") ||
    normalized.startsWith("DELETE ") ||
    normalized.startsWith("REPLACE ")
  );
}

test("Q1 附录 A + P1-8：真实 SQL 捕获验证 10 次纯读 0 导出、0 WAL TRUNCATE、0 DB 写语句", () => {
  let exportWrites = 0;
  const capturedSql: string[] = [];
  const x = setupProject({
    onStateExportWrite: () => {
      exportWrites++;
    },
    onDbSql: (sql) => {
      capturedSql.push(sql);
    },
  });
  try {
    const rev = x.core.importFiles(x.project.id, [
      { name: "doc1.md", bytes: Buffer.from("# v1") },
    ]);
    // 确认真实 SQL 捕获器确实生效（刚才的写提交一定捕获到了 INSERT）
    assert.ok(
      capturedSql.some((s) => s.toUpperCase().includes("INSERT")),
      "SQL 捕获钩子必须真实记录执行的 SQLite 语句",
    );

    exportWrites = 0;
    capturedSql.length = 0;

    const past = new Date(Date.now() - 60_000);
    utimesSync(x.stateFile, past, past);
    const beforeStat = statSync(x.stateFile);

    for (let i = 0; i < 10; i++) {
      const snap = x.core.snapshot(x.project.id);
      assert.equal(snap.assets.length, 1);
      const file = x.core.assetFile(x.project.id, rev.id, 0);
      assert.equal(file.metadata.sha256, rev.files[0].sha256);
      x.core.listWorkspaceFiles(x.project.id);
      x.core.listRunningTasks(x.project.id);
    }

    const afterStat = statSync(x.stateFile);
    const writeSqls = capturedSql.filter(isSqlWriteOrCheckpoint);
    assert.equal(exportWrites, 0, "10 次纯读不得触发任何 state.json 导出");
    assert.deepEqual(
      writeSqls,
      [],
      `10 次纯读不得执行任何写语句或 WAL TRUNCATE，实际捕获：${writeSqls.join(" ; ")}`,
    );
    assert.equal(afterStat.mtimeMs, beforeStat.mtimeMs);
    assert.equal(afterStat.ino, beforeStat.ino);
  } finally {
    x.clean();
  }
});

test("Q1 P0-1：已发布 DB=2 还原旧 state.json(seq=1) 拒绝回退；外部导入遇并发 ENOSPC 提交不抹除资产", () => {
  const x = setupProject();
  try {
    const seq1Raw = readFileSync(x.stateFile, "utf8");
    const seq1Obj = JSON.parse(seq1Raw);
    assert.equal(seq1Obj.changeSeq, 1);
    assert.equal(seq1Obj.assets.length, 0);

    // 正常提交后 DB 与 state.json 均推进到 seq=2（1 个资产）
    x.core.importFiles(x.project.id, [
      { name: "keep.md", bytes: Buffer.from("# keep") },
    ]);
    const seq2Obj = JSON.parse(readFileSync(x.stateFile, "utf8"));
    assert.equal(seq2Obj.changeSeq, 2);
    assert.equal(seq2Obj.assets.length, 1);

    // 反例 1a：外部将磁盘 state.json 还原为旧版 seq=1 -> 必须拒绝回退报 409 STATE_SYNC_CONFLICT
    writeFileSync(x.stateFile, seq1Raw);
    assert.throws(
      () => x.core.snapshot(x.project.id),
      (err: unknown) =>
        err instanceof StudioError &&
        err.status === 409 &&
        err.code === "STATE_SYNC_CONFLICT",
    );

    // 恢复 seq=2 后，测试反例 1b：A 解析合法外部编辑后、进入 hydrate 事务前，B 先导入并提交新资产（且导出遇 ENOSPC）
    writeFileSync(x.stateFile, `${JSON.stringify(seq2Obj, null, 2)}\n`);
    const editedObj = structuredClone(seq2Obj);
    editedObj.project.name = "A 与 B 同时看到的外部编辑";
    writeFileSync(x.stateFile, `${JSON.stringify(editedObj, null, 2)}\n`);

    let bFailEnospc = false;
    const coreB = new StudioCore(x.registryDir, {
      onStateExportWrite: () => {
        if (bFailEnospc) {
          const err = new Error("mock ENOSPC") as NodeJS.ErrnoException;
          err.code = "ENOSPC";
          throw err;
        }
      },
    });
    const coreA = new StudioCore(x.registryDir, {
      onBeforeHydrateTransaction: () => {
        // B 在 A 进入写事务前先读取该外部编辑，并提交新资产 + ENOSPC
        const snapB = coreB.snapshot(x.project.id);
        assert.equal(snapB.project.name, "A 与 B 同时看到的外部编辑");
        bFailEnospc = true;
        assert.throws(
          () =>
            coreB.importFiles(x.project.id, [
              { name: "b-commit.md", bytes: Buffer.from("# from B") },
            ]),
          (err: unknown) =>
            err instanceof StudioError && err.code === "STATE_EXPORT_PENDING",
        );
        bFailEnospc = false;
      },
    });
    try {
      // A 尝试以旧基线重灌必须被事务内基线重验拒绝 409，绝不能抹除 B 的资产与 pendingExportSeq
      assert.throws(
        () => coreA.snapshot(x.project.id),
        (err: unknown) =>
          err instanceof StudioError &&
          err.status === 409 &&
          err.code === "STATE_SYNC_CONFLICT",
      );
      // 显式修复后，B 提交的新资产完好保留！
      const repaired = coreB.repairProjectState(x.project.id);
      assert.equal(repaired.exportedSeq, repaired.changeSeq);
      const afterSnap = coreB.snapshot(x.project.id);
      assert.equal(afterSnap.assets.length, 2);
      assert.ok(afterSnap.assets.some((a) => a.name === "b-commit"));
    } finally {
      coreA.close();
      coreB.close();
    }
  } finally {
    x.clean();
  }
});

test("Q1 P0-2：截断损坏 state.json 执行 create/link 中止且原件完好；外部改 project.name 后 snapshot 与后续写入保持新名", () => {
  const dir = mkdtempSync(path.join(os.tmpdir(), "studio-q1-p02-"));
  const core = new StudioCore(path.join(dir, "registry"));
  try {
    // 1. 截断损坏的克隆目录：无 studio.db，仅有半截 state.json
    const brokenRoot = path.join(dir, "corrupt-clone");
    mkdirSync(path.join(brokenRoot, ".game-studio"), { recursive: true });
    const truncated = '{"schemaVersion":1,"project":{"id":"p_old","name":"重要项目"},"assets":[{"id":"a1"';
    const brokenStateFile = path.join(brokenRoot, ".game-studio", "state.json");
    writeFileSync(brokenStateFile, truncated);

    for (const action of ["create", "link"] as const) {
      assert.throws(
        () =>
          core.projectManage({
            action,
            name: "试图覆盖",
            root: brokenRoot,
          }),
        (err: unknown) =>
          err instanceof StudioError &&
          err.status === 409 &&
          err.code === "STATE_FILE_CORRUPT",
      );
    }
    // 确认原件一字未改、未创建空 studio.db、未登记项目
    assert.equal(readFileSync(brokenStateFile, "utf8"), truncated);
    assert.equal(existsSync(path.join(brokenRoot, ".game-studio", "studio.db")), false);
    assert.equal(core.listProjects().length, 0);

    // 2. 合法外部修改 project.name：snapshot 与 listProjects 立刻返回新名，保留本地 root，且后续写入绝不写回旧名
    const project = core.projectManage({
      action: "create",
      name: "原项目名",
      root: path.join(dir, "rename-proj"),
    });
    const stateFile = path.join(project.root, ".game-studio", "state.json");
    const state = JSON.parse(readFileSync(stateFile, "utf8"));
    state.project.name = "外部协作改名";
    writeFileSync(stateFile, `${JSON.stringify(state, null, 2)}\n`);

    const snap = core.snapshot(project.id);
    assert.equal(snap.project.name, "外部协作改名");
    assert.equal(snap.project.root, project.root);
    assert.equal(core.listProjects()[0].name, "外部协作改名");

    // 后续写入必须继续持久化新项目名，而非登记库旧名
    core.importFiles(project.id, [
      { name: "after-rename.md", bytes: Buffer.from("# ok") },
    ]);
    const diskAfterWrite = JSON.parse(readFileSync(stateFile, "utf8"));
    assert.equal(diskAfterWrite.project.name, "外部协作改名");
  } finally {
    core.close();
    rmSync(dir, { recursive: true, force: true });
  }
});

test("Q1 P0-3：导出前高序号外部文件立刻报 409 冲突；写盘替换窗口外部编辑不被覆盖", () => {
  // 1. 导出前磁盘出现更高序号外部文件（seq=123）-> 当场报 409 STATE_SYNC_CONFLICT，绝不虚报成功
  let injectHighSeq = false;
  const x1 = setupProject({
    onStateExportWrite: () => {
      // 不应走到写盘，提前在磁盘摘要核验处拦截
    },
  });
  try {
    const rev1 = x1.core.importFiles(x1.project.id, [
      { name: "v1.md", bytes: Buffer.from("# v1") },
    ]);
    // 准备一个外部高序号文件，在第二次 importFiles 的导出阶段前写入磁盘（通过先制造一次 DB 已提交或直接改盘）
    const curState = JSON.parse(readFileSync(x1.stateFile, "utf8"));
    curState.changeSeq = 123;
    curState.project.name = "外部高序号";
    const highSeqRaw = `${JSON.stringify(curState, null, 2)}\n`;

    // 先触发一次写失败让 DB 处于 pending，再放外部 seq=123，再调 repair/写 -> 必须立刻 409 冲突
    let failOnce = true;
    const cFail = new StudioCore(x1.registryDir, {
      onStateExportWrite: () => {
        if (failOnce) {
          failOnce = false;
          throw new Error("mock EIO");
        }
      },
    });
    try {
      assert.throws(
        () =>
          cFail.importFiles(
            x1.project.id,
            [{ name: "v2.md", bytes: Buffer.from("# v2") }],
            { assetId: rev1.assetId },
          ),
        (err: unknown) =>
          err instanceof StudioError && err.code === "STATE_EXPORT_PENDING",
      );
      writeFileSync(x1.stateFile, highSeqRaw);
      assert.throws(
        () => cFail.repairProjectState(x1.project.id),
        (err: unknown) =>
          err instanceof StudioError &&
          err.status === 409 &&
          err.code === "STATE_SYNC_CONFLICT",
      );
      assert.equal(readFileSync(x1.stateFile, "utf8"), highSeqRaw);
    } finally {
      cFail.close();
    }
    void injectHighSeq;
  } finally {
    x1.clean();
  }

  // 2. 写盘替换窗口（tmpFile 写完 fsync 后、rename 前）发生外部编辑 -> 报 409 且外部编辑完好保留不被覆盖
  let externalEditInWindow = false;
  let externalExpectedRaw = "";
  const x2 = setupProject({
    onBeforeStateSwap: ({ stateFile }) => {
      if (!externalEditInWindow) return;
      externalEditInWindow = false;
      const disk = JSON.parse(readFileSync(stateFile, "utf8"));
      disk.project.name = "写盘窗口外部编辑";
      externalExpectedRaw = `${JSON.stringify(disk, null, 2)}\n`;
      writeFileSync(stateFile, externalExpectedRaw);
    },
  });
  try {
    x2.core.importFiles(x2.project.id, [
      { name: "init.md", bytes: Buffer.from("# init") },
    ]);
    externalEditInWindow = true;
    assert.throws(
      () =>
        x2.core.importFiles(x2.project.id, [
          { name: "second.md", bytes: Buffer.from("# second") },
        ]),
      (err: unknown) =>
        err instanceof StudioError &&
        err.status === 409 &&
        err.code === "STATE_SYNC_CONFLICT",
    );
    assert.equal(readFileSync(x2.stateFile, "utf8"), externalExpectedRaw);
  } finally {
    x2.clean();
  }
});

test("Q1 P0-4 + P1-1：待发布状态下纯读 0 写盘 0 写 meta；显式 repairProjectState 真实修复及重建缺失文件", () => {
  let failExport = false;
  let exportWriteAttempts = 0;
  let crashAfterRename = false;
  const capturedSql: string[] = [];
  const x = setupProject({
    onStateExportWrite: () => {
      exportWriteAttempts++;
      if (failExport) {
        const err = new Error("mock EIO") as NodeJS.ErrnoException;
        err.code = "EIO";
        throw err;
      }
    },
    onStateExportAfterRenameBeforeConfirm: () => {
      if (crashAfterRename) {
        throw new Error("simulated crash after rename before confirm");
      }
    },
    onDbSql: (sql) => {
      capturedSql.push(sql);
    },
  });
  try {
    const rev1 = x.core.importFiles(x.project.id, [
      { name: "doc1.md", bytes: Buffer.from("# rev 1") },
    ]);

    // 1. 导出失败后处于 pendingExportSeq > exportedSeq
    failExport = true;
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

    // 即使故障已清除，纯读入口（listRunningTasks / snapshot / 未变 assetFile）也必须严格 0 写盘、0 写 meta！
    failExport = false;
    exportWriteAttempts = 0;
    capturedSql.length = 0;
    const past = new Date(Date.now() - 60_000);
    utimesSync(x.stateFile, past, past);
    const statBeforeReads = statSync(x.stateFile);

    x.core.listRunningTasks(x.project.id);
    const snapPending = x.core.snapshot(x.project.id);
    assert.equal(snapPending.assets[0].revisions.length, 2);
    x.core.assetFile(x.project.id, rev1.id, 0);

    assert.equal(exportWriteAttempts, 0, "待发布状态下纯读不得触发任何导出");
    assert.deepEqual(
      capturedSql.filter(isSqlWriteOrCheckpoint),
      [],
      "待发布状态下纯读不得写入 meta 或业务表",
    );
    assert.equal(statSync(x.stateFile).mtimeMs, statBeforeReads.mtimeMs);
    assert.equal(JSON.parse(readFileSync(x.stateFile, "utf8")).revisions.length, 1);

    // 2. 显式调用 repairProjectState：真实补齐导出并确认序号
    const repaired = x.core.repairProjectState(x.project.id);
    assert.equal(repaired.exportedSeq, repaired.changeSeq);
    assert.equal(JSON.parse(readFileSync(x.stateFile, "utf8")).revisions.length, 2);

    // 3. rename 后确认前崩溃：纯读 0 写 meta，显式修复后无冲突确认
    crashAfterRename = true;
    assert.throws(
      () =>
        x.core.importFiles(
          x.project.id,
          [{ name: "doc3.md", bytes: Buffer.from("# rev 3") }],
          { assetId: rev1.assetId },
        ),
      (err: unknown) =>
        err instanceof StudioError && err.code === "STATE_EXPORT_PENDING",
    );
    crashAfterRename = false;
    capturedSql.length = 0;
    const snapAfterCrash = x.core.snapshot(x.project.id);
    assert.equal(snapAfterCrash.assets[0].revisions.length, 3);
    assert.deepEqual(
      capturedSql.filter(isSqlWriteOrCheckpoint),
      [],
      "rename 后未确认时纯读也不得写 meta",
    );
    const confirmed = x.core.repairProjectState(x.project.id);
    assert.equal(confirmed.exportedSeq, confirmed.changeSeq);

    // 4. P1-1：删除已确认发布的 state.json 后调用 repairProjectState 必须真实重建文件
    rmSync(x.stateFile);
    assert.equal(existsSync(x.stateFile), false);
    const rebuilt = x.core.repairProjectState(x.project.id);
    assert.equal(rebuilt.exportedSeq, rebuilt.changeSeq);
    assert.equal(existsSync(x.stateFile), true, "repairProjectState 必须重建缺失的 state.json");
    const rebuiltJson = JSON.parse(readFileSync(x.stateFile, "utf8"));
    assert.equal(rebuiltJson.revisions.length, 3);

    // 确认无残留临时文件
    const leftovers = readdirSync(x.studioDir).filter(
      (n) => n.startsWith(".state.json.tmp.") || n.startsWith(".state.json.prev."),
    );
    assert.deepEqual(leftovers, []);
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
      assert.ok(fileState.changeSeq > lastSeq);
      lastSeq = fileState.changeSeq;
      assert.equal(fileState.assets.length, expectedAssets);

      const reader = i % 2 === 0 ? mcpCore : x.core;
      assert.equal(reader.snapshot(x.project.id).assets.length, expectedAssets);
    }
    assert.equal(existsSync(path.join(x.studioDir, ".state.export.lock")), false);
  } finally {
    mcpCore.close();
    x.clean();
  }
});
