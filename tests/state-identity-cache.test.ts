import { test } from "node:test";
import assert from "node:assert/strict";
import {
  cpSync,
  mkdtempSync,
  readFileSync,
  renameSync,
  rmSync,
  statSync,
  symlinkSync,
  writeFileSync,
} from "node:fs";
import os from "node:os";
import path from "node:path";
import { StudioCore, StudioError } from "../src/server/core.js";
import { projectChangeVersion } from "../src/server/codex-collaboration.js";

const TINY_PNG = Buffer.from(
  "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAwMCAO+aM2cAAAAASUVORK5CYII=",
  "base64",
);

interface ReconcileReadEvent {
  projectId?: string;
  stateFile: string;
  cacheHit: boolean;
}

function setupFixture() {
  const dir = mkdtempSync(path.join(os.tmpdir(), "studio-state-id-cache-"));
  const readEvents: ReconcileReadEvent[] = [];
  const sqlLog: string[] = [];
  const core = new StudioCore(path.join(dir, "registry"), {
    onStateReconcileRead: (ctx) => readEvents.push(ctx),
    onDbSql: (sql) => sqlLog.push(sql),
  });
  const project = core.projectManage({
    action: "create",
    name: "State Identity Cache Test",
    root: path.join(dir, "project"),
  });
  return {
    dir,
    core,
    project,
    readEvents,
    sqlLog,
    stateFile: path.join(project.root, ".game-studio", "state.json"),
    async clean() {
      await core.close();
      rmSync(dir, { recursive: true, force: true });
    },
  };
}

function isWriteSql(sql: string): boolean {
  const normalized = sql.trim().toUpperCase();
  return (
    normalized.startsWith("INSERT") ||
    normalized.startsWith("UPDATE") ||
    normalized.startsWith("DELETE") ||
    normalized.startsWith("REPLACE") ||
    normalized.startsWith("CREATE") ||
    normalized.startsWith("ALTER") ||
    normalized.startsWith("DROP")
  );
}

test("稳态调用 inProjectRead / snapshot / snapshotDelta / listWorkspaceFiles / listRunningTasks / inProjectHeartbeat 零次磁盘读取 state.json 且纯读零写 SQLite", async () => {
  const fx = setupFixture();
  try {
    fx.core.importFiles(fx.project.id, [{ name: "hero.png", bytes: TINY_PNG }]);
    await fx.core.flushProjectExports(fx.project.id);

    // Warm up / get initial snapshot
    const initialSnap = fx.core.snapshot(fx.project.id);
    assert.ok(initialSnap.sync);

    fx.readEvents.length = 0;
    fx.sqlLog.length = 0;

    // Pure read paths
    fx.core.inProjectRead(fx.project.id, () => "ok");
    const snap = fx.core.snapshot(fx.project.id);
    const delta = fx.core.snapshotDelta(fx.project.id, initialSnap.sync);
    const files = fx.core.listWorkspaceFiles(fx.project.id);
    const running = fx.core.listRunningTasks(fx.project.id);

    assert.equal(snap.project.id, fx.project.id);
    assert.equal(delta.mode, "noop");
    assert.ok(Array.isArray(files));
    assert.ok(Array.isArray(running.tasks));

    const pureReadDiskReads = fx.readEvents.filter((e) => !e.cacheHit);
    const pureReadCacheHits = fx.readEvents.filter((e) => e.cacheHit);
    assert.equal(
      pureReadDiskReads.length,
      0,
      `steady-state pure reads must perform 0 state.json disk reads, saw ${pureReadDiskReads.length}`,
    );
    assert.ok(
      pureReadCacheHits.length >= 5,
      `expected >=5 cache hits across pure read methods, saw ${pureReadCacheHits.length}`,
    );

    const writeSqls = fx.sqlLog.filter(isWriteSql);
    assert.equal(
      writeSqls.length,
      0,
      `pure read paths must execute 0 SQLite writes, saw: ${writeSqls.join("; ")}`,
    );

    // Heartbeat path also reuses the identity + digest cache without reading state.json
    fx.readEvents.length = 0;
    fx.core.inProjectHeartbeat(fx.project.id, () => "beat");
    assert.equal(
      fx.readEvents.filter((e) => !e.cacheHit).length,
      0,
      "steady-state inProjectHeartbeat must perform 0 state.json disk reads",
    );
    assert.equal(
      fx.readEvents.filter((e) => e.cacheHit).length,
      1,
      "steady-state inProjectHeartbeat should hit externalStateIdentityCache",
    );

    // Strict retry paths (inProjectTransaction & repairProjectState) MUST still read state.json
    fx.readEvents.length = 0;
    fx.core.inProjectTransaction(fx.project.id, () => "noop");
    assert.ok(
      fx.readEvents.some((e) => !e.cacheHit),
      "inProjectTransaction (strictRetry=true) must bypass cache and verify state.json from disk",
    );

    fx.readEvents.length = 0;
    await fx.core.repairProjectState(fx.project.id);
    assert.ok(
      fx.readEvents.some((e) => !e.cacheHit),
      "repairProjectState (strictRetry=true) must bypass cache and verify state.json from disk",
    );
  } finally {
    await fx.clean();
  }
});

test("替换旧版 state.json (seq=1) 后 snapshot 仍抛出 409 STATE_SYNC_CONFLICT，合法外部编辑触发缓存未命中并水合", async () => {
  const fx = setupFixture();
  try {
    await fx.core.flushProjectExports(fx.project.id);
    const seq1Raw = readFileSync(fx.stateFile, "utf8");
    const seq1Parsed = JSON.parse(seq1Raw);
    assert.equal(seq1Parsed.changeSeq, 1);

    // Advance project to seq >= 2 and flush
    fx.core.importFiles(fx.project.id, [{ name: "v2.png", bytes: TINY_PNG }]);
    await fx.core.flushProjectExports(fx.project.id);

    // Warm cache on steady-state seq=2
    const snap2 = fx.core.snapshot(fx.project.id);
    assert.equal(snap2.assets.length, 1);
    const seq2Raw = readFileSync(fx.stateFile, "utf8");

    // 1. Replace state.json with older seq=1 snapshot -> MUST throw 409 STATE_SYNC_CONFLICT
    writeFileSync(fx.stateFile, seq1Raw, "utf8");
    fx.readEvents.length = 0;
    assert.throws(
      () => fx.core.snapshot(fx.project.id),
      (err: unknown) =>
        err instanceof StudioError &&
        err.status === 409 &&
        err.code === "STATE_SYNC_CONFLICT",
      "replacing state.json with older seq=1 must throw 409 STATE_SYNC_CONFLICT",
    );
    assert.ok(
      fx.readEvents.some((e) => !e.cacheHit),
      "rollback detection must perform full disk read on identity mismatch",
    );

    // 2. Restore seq=2 and perform a legitimate external edit (higher seq or same seq with new name)
    const edited = JSON.parse(seq2Raw);
    edited.project.name = "Externally Edited Project";
    edited.changeSeq = (edited.changeSeq ?? 2) + 1;
    writeFileSync(fx.stateFile, JSON.stringify(edited, null, 2), "utf8");

    fx.readEvents.length = 0;
    const hydratedSnap = fx.core.snapshot(fx.project.id);
    assert.equal(hydratedSnap.project.name, "Externally Edited Project");
    assert.ok(
      fx.readEvents.some((e) => !e.cacheHit),
      "external edit must miss cache and read state.json",
    );

    // Subsequent steady-state read hits the refreshed cache
    fx.readEvents.length = 0;
    const steadySnap = fx.core.snapshot(fx.project.id);
    assert.equal(steadySnap.project.name, "Externally Edited Project");
    assert.equal(fx.readEvents.filter((e) => !e.cacheHit).length, 0);
    assert.equal(fx.readEvents.filter((e) => e.cacheHit).length, 1);
  } finally {
    await fx.clean();
  }
});

test("多实例 (coreA / coreB) SQLite 提交改变 recordedSha 时绝不产生陈旧缓存命中，readSyncCursor SSE 轮询保持兼容", async () => {
  const fx = setupFixture();
  const coreB = new StudioCore(path.join(fx.dir, "registry"));
  try {
    await fx.core.flushProjectExports(fx.project.id);

    // Warm coreA cache
    fx.core.snapshot(fx.project.id);
    fx.readEvents.length = 0;

    // Steady-state readSyncCursor skips openProjectDb entirely
    const cursor1 = projectChangeVersion(fx.core, fx.project.id);
    assert.equal(cursor1.externalStateVerified, false);
    assert.equal(fx.readEvents.length, 0);

    // coreB mutates SQLite and exports a new state.json
    coreB.canvasManage({
      projectId: fx.project.id,
      action: "create",
      name: "From Core B",
    });
    await coreB.flushProjectExports(fx.project.id);

    // coreA must detect both identity change and recordedSha change, miss cache, and observe Core B's canvas
    fx.readEvents.length = 0;
    const snapAfterB = fx.core.snapshot(fx.project.id);
    assert.ok(snapAfterB.canvases.some((c) => c.name === "From Core B"));
    assert.ok(
      fx.readEvents.some((e) => !e.cacheHit),
      "coreA must miss cache after coreB updated SQLite and state.json",
    );

    // Now simulate stale cache sha256 vs updated SQLite recordedSha (even if file identity somehow matched):
    // Mutate via coreB WITHOUT flushing yet so SQLite has pending local commit -> coreA must not hit cache
    coreB.canvasManage({
      projectId: fx.project.id,
      action: "create",
      name: "Pending From Core B",
    });
    fx.readEvents.length = 0;
    const snapPending = fx.core.snapshot(fx.project.id);
    assert.ok(
      snapPending.canvases.some((c) => c.name === "Pending From Core B"),
    );
    assert.ok(
      fx.readEvents.some((e) => !e.cacheHit),
      "coreA must verify from disk when coreB has pending local SQLite commits",
    );
    await coreB.flushProjectExports(fx.project.id);

    // After flush and one verification read, coreA returns to steady-state cache hits
    fx.core.snapshot(fx.project.id);
    fx.readEvents.length = 0;
    const cursor2 = projectChangeVersion(fx.core, fx.project.id);
    assert.equal(cursor2.externalStateVerified, false);
    assert.equal(fx.readEvents.length, 0);
  } finally {
    await coreB.close();
    await fx.clean();
  }
});

test("1,000 实体项目（数兆字节级 state.json）连续 200 次稳态 inProjectRead 与 snapshotDelta 零次读取 state.json", async () => {
  const fx = setupFixture();
  try {
    const nowIso = new Date().toISOString();
    fx.core.inProjectTransaction(fx.project.id, (db) => {
      const insertAsset = db.prepare(
        "INSERT INTO assets(id, data) VALUES (?, ?)",
      );
      const insertRev = db.prepare(
        "INSERT INTO revisions(id, data) VALUES (?, ?)",
      );
      for (let i = 0; i < 1000; i++) {
        const assetId = `a_scale_${String(i).padStart(4, "0")}`;
        const revId = `r_scale_${String(i).padStart(4, "0")}`;
        insertAsset.run(
          assetId,
          JSON.stringify({
            id: assetId,
            name: `Scale Asset ${i}`,
            kind: "image",
            tags: ["scale", `bucket_${i % 10}`],
            currentRevisionId: revId,
            revision: 1,
            createdAt: nowIso,
            updatedAt: nowIso,
          }),
        );
        insertRev.run(
          revId,
          JSON.stringify({
            id: revId,
            assetId,
            version: 1,
            parentRevisionIds: [],
            files: [
              {
                name: `asset_${i}.png`,
                relPath: `assets/${assetId}/${revId}/asset_${i}.png`,
                kind: "image",
                mime: "image/png",
                role: "primary",
                sizeBytes: 2048,
                sha256: "b".repeat(64),
              },
            ],
            createdAt: nowIso,
          }),
        );
      }
    });

    await fx.core.flushProjectExports(fx.project.id);
    const stateSize = statSync(fx.stateFile).size;
    assert.ok(
      stateSize > 500_000,
      `expected large state.json (>500KB), got ${stateSize} bytes`,
    );

    // Warmup open
    const baseSnap = fx.core.snapshot(fx.project.id);
    assert.equal(baseSnap.assets.length, 1000);
    fx.readEvents.length = 0;

    for (let i = 0; i < 200; i++) {
      const val = fx.core.inProjectRead(fx.project.id, () => i);
      assert.equal(val, i);
    }
    const readDiskReads = fx.readEvents.filter((e) => !e.cacheHit).length;
    const readCacheHits = fx.readEvents.filter((e) => e.cacheHit).length;
    assert.equal(
      readDiskReads,
      0,
      `200 steady-state inProjectRead calls must perform 0 state.json reads, saw ${readDiskReads}`,
    );
    assert.equal(readCacheHits, 200);

    fx.readEvents.length = 0;
    for (let i = 0; i < 200; i++) {
      const delta = fx.core.snapshotDelta(fx.project.id, baseSnap.sync);
      assert.equal(delta.mode, "noop");
    }
    const deltaDiskReads = fx.readEvents.filter((e) => !e.cacheHit).length;
    const deltaCacheHits = fx.readEvents.filter((e) => e.cacheHit).length;
    assert.equal(
      deltaDiskReads,
      0,
      `200 steady-state snapshotDelta calls must perform 0 state.json reads, saw ${deltaDiskReads}`,
    );
    assert.equal(deltaCacheHits, 200);
  } finally {
    await fx.clean();
  }
});

test("exportProjectState 发布后确认前若 state.json 被外部替换，绝不投毒缓存，后续 snapshot 必须水合外部修改", async () => {
  const dir = mkdtempSync(path.join(os.tmpdir(), "studio-state-id-race-"));
  const readEvents: ReconcileReadEvent[] = [];
  let injectExternalEdit = false;
  let injected = false;
  const core = new StudioCore(path.join(dir, "registry"), {
    onStateReconcileRead: (ctx) => readEvents.push(ctx),
    onStateExportAfterRenameBeforeConfirm: ({ stateFile }) => {
      if (!injectExternalEdit || injected) return;
      injected = true;
      const current = JSON.parse(readFileSync(stateFile, "utf8"));
      current.project.name = "Concurrent External Edit";
      current.changeSeq = (current.changeSeq ?? 1) + 1;
      const externalTmp = `${stateFile}.ext`;
      writeFileSync(externalTmp, JSON.stringify(current, null, 2), "utf8");
      renameSync(externalTmp, stateFile);
    },
  });
  try {
    const project = core.projectManage({
      action: "create",
      name: "Race Cache Test",
      root: path.join(dir, "project"),
    });
    await core.flushProjectExports(project.id);

    injectExternalEdit = true;
    core.canvasManage({
      projectId: project.id,
      action: "create",
      name: "Local Before Race",
    });
    await core.flushProjectExports(project.id);
    assert.equal(injected, true);

    readEvents.length = 0;
    const snap = core.snapshot(project.id);
    assert.equal(
      snap.project.name,
      "Concurrent External Edit",
      "snapshot must observe concurrent external edit made between publish and confirm",
    );
    assert.ok(
      readEvents.some((e) => !e.cacheHit),
      "cache must not be poisoned by concurrent external edit during export confirm",
    );
  } finally {
    await core.close();
    rmSync(dir, { recursive: true, force: true });
  }
});

test("readSyncCursor 周期校验到期时必须真实读盘校验，且普通缓存命中不刷新 verifiedAt", async () => {
  const fx = setupFixture();
  try {
    await fx.core.flushProjectExports(fx.project.id);
    // Warm up cache
    fx.core.snapshot(fx.project.id);

    // Wait briefly and perform steady-state cache hits
    await new Promise((r) => setTimeout(r, 30));
    fx.readEvents.length = 0;
    fx.core.snapshot(fx.project.id);
    assert.equal(fx.readEvents.filter((e) => e.cacheHit).length, 1);
    assert.equal(fx.readEvents.filter((e) => !e.cacheHit).length, 0);

    // Because verifiedAt was NOT bumped by the cache hit above, an interval of 20ms is already expired
    fx.readEvents.length = 0;
    const cursor = fx.core.readSyncCursor(fx.project.id, {
      externalCheckIntervalMs: 20,
    });
    assert.equal(cursor.externalStateVerified, true);
    assert.equal(
      fx.readEvents.filter((e) => !e.cacheHit).length,
      1,
      "expired externalCheckIntervalMs must perform a real disk SHA-256 verification",
    );
  } finally {
    await fx.clean();
  }
});

test("state.json 被替换为指向项目目录外的符号链接时绝不命中缓存并触发 403 越界拦截", async () => {
  const fx = setupFixture();
  try {
    await fx.core.flushProjectExports(fx.project.id);
    // Warm cache on valid state.json
    fx.core.snapshot(fx.project.id);

    // Move state.json outside project root and symlink back to it
    const escapedPath = path.join(fx.dir, "escaped-state.json");
    renameSync(fx.stateFile, escapedPath);
    symlinkSync(escapedPath, fx.stateFile);

    fx.readEvents.length = 0;
    assert.throws(
      () => fx.core.snapshot(fx.project.id),
      (err: unknown) => err instanceof StudioError && err.status === 403,
      "symlink pointing outside project root must be rejected with 403",
    );
    assert.equal(
      fx.readEvents.filter((e) => e.cacheHit).length,
      0,
      "symlink state.json must never hit externalStateIdentityCache",
    );
  } finally {
    await fx.clean();
  }
});

test("discoverWorkspaces 扫描项目克隆目录时不污染已登记项目的缓存条目", async () => {
  const fx = setupFixture();
  try {
    await fx.core.flushProjectExports(fx.project.id);
    fx.core.snapshot(fx.project.id);

    // Create a clone copy of the project in another directory
    const cloneDir = path.join(fx.dir, "project-clone");
    cpSync(fx.project.root, cloneDir, { recursive: true });

    // Scanning the clone must NOT overwrite the registered project's cache entry
    fx.core.discoverWorkspaces([cloneDir]);

    fx.readEvents.length = 0;
    fx.core.snapshot(fx.project.id);
    assert.equal(
      fx.readEvents.filter((e) => e.cacheHit).length,
      1,
      "registered project cache entry must remain intact after scanning a clone",
    );
    assert.equal(fx.readEvents.filter((e) => !e.cacheHit).length, 0);
  } finally {
    await fx.clean();
  }
});
