import { test } from "node:test";
import assert from "node:assert/strict";
import { createHash } from "node:crypto";
import {
  mkdtempSync,
  renameSync,
  rmSync,
  symlinkSync,
  unlinkSync,
  writeFileSync,
} from "node:fs";
import os from "node:os";
import path from "node:path";
import { StudioCore, StudioError } from "../src/server/core.js";
import { uiRequest } from "../src/server/ui.js";
import { AssetTransferManager } from "../src/server/transfer-handles.js";

function setupQ9Fixture() {
  const dir = mkdtempSync(path.join(os.tmpdir(), "studio-stage2-q9-"));
  let verifyBytesRead = 0;
  let chunkBytesRead = 0;
  const core = new StudioCore(path.join(dir, "registry"), {
    onVerifyBytesRead: (bytes) => {
      verifyBytesRead += bytes;
    },
    onChunkBytesRead: (bytes) => {
      chunkBytesRead += bytes;
    },
  });
  const project = core.projectManage({
    action: "create",
    name: "Q9 传输测试",
    root: path.join(dir, "project"),
  });
  return {
    dir,
    core,
    project,
    getVerifyBytes: () => verifyBytesRead,
    getChunkBytes: () => chunkBytesRead,
    resetCounters: () => {
      verifyBytesRead = 0;
      chunkBytesRead = 0;
    },
    clean() {
      core.close();
      rmSync(dir, { recursive: true, force: true });
    },
  };
}

test("Q9: 16 MiB 分块回退（32 片）仅校验读 1 次，总读取严格线性（≤ 2× 文件长度，无 32× 读放大）", async () => {
  const fx = setupQ9Fixture();
  try {
    // 16 MiB text file => 32 chunks of 512 KiB each
    const sizeBytes = 16 * 1024 * 1024;
    const line = "Q9_STREAMING_LINEAR_PAYLOAD_0123456789ABCDEF\n";
    const payload = Buffer.alloc(sizeBytes, "A");
    Buffer.from(line).copy(payload, 0);
    const expectedSha = createHash("sha256").update(payload).digest("hex");

    const srcPath = path.join(fx.project.root, "large-16m.txt");
    writeFileSync(srcPath, payload);
    const rev = fx.core.importPaths(fx.project.root ? fx.project.id : "", [
      "large-16m.txt",
    ]);
    fx.resetCounters();

    const route = `/api/projects/${fx.project.id}/files/${rev.id}/0`;
    // Simulate signed HTTP attempt that gets blocked by host CSP, then falls back to bridge reusing transferId.
    const httpMeta = (await uiRequest(fx.core, {
      path: `${route}/http`,
      method: "GET",
    })) as {
      url: string;
      total: number;
      sha256: string;
      transferId: string;
    };
    assert.equal(httpMeta.total, sizeBytes);
    assert.equal(httpMeta.sha256, expectedSha);
    assert.ok(httpMeta.transferId);
    assert.equal(fx.core.transfers.getStats().activeHandles, 1);

    // Bridge fallback: 32 chunks of 512 KiB using the issued transferId
    const chunks: Buffer[] = [];
    let offset = 0;
    let chunkCount = 0;
    while (true) {
      const res = (await uiRequest(fx.core, {
        path: route,
        method: "GET",
        offset,
        transferId: httpMeta.transferId,
      })) as {
        base64: string;
        next: number;
        eof: boolean;
        total: number;
        sha256: string;
      };
      chunks.push(Buffer.from(res.base64, "base64"));
      chunkCount++;
      offset = res.next;
      if (res.eof) break;
    }

    assert.equal(chunkCount, 32);
    const reassembled = Buffer.concat(chunks);
    assert.equal(reassembled.length, sizeBytes);
    assert.equal(
      createHash("sha256").update(reassembled).digest("hex"),
      expectedSha,
    );

    // Strictly linear I/O: verify read == 1x file size, chunk read == 1x file size, total == 2x!
    assert.equal(
      fx.getVerifyBytes(),
      sizeBytes,
      `verify read must be 1x file size (<=200 MiB for 200 MiB file), got ${fx.getVerifyBytes()}`,
    );
    assert.equal(fx.getChunkBytes(), sizeBytes);
    assert.ok(fx.getVerifyBytes() + fx.getChunkBytes() <= sizeBytes * 2);
    // Handle automatically released at EOF
    assert.equal(fx.core.transfers.getStats().activeHandles, 0);
  } finally {
    fx.clean();
  }
});

test("Q9: 传输中途外部原位修改、同尺寸原子替换与符号链接替换均立即中止并释放句柄", async () => {
  const fx = setupQ9Fixture();
  try {
    const fileSize = 1024 * 1024 + 128; // > 2 chunks of 512 KiB
    const filePath = path.join(fx.project.root, "mutating.txt");
    writeFileSync(filePath, Buffer.alloc(fileSize, "X"));
    const rev = fx.core.importPaths(fx.project.id, ["mutating.txt"]);
    const route = `/api/projects/${fx.project.id}/files/${rev.id}/0`;

    // Case 1: In-place modification (different content, same size)
    const first1 = (await uiRequest(fx.core, {
      path: route,
      method: "GET",
      offset: 0,
    })) as { transferId: string; next: number; eof: boolean };
    assert.equal(first1.eof, false);
    assert.equal(fx.core.transfers.getStats().activeHandles, 1);

    // Modify in-place
    const modBuf = Buffer.alloc(fileSize, "Y");
    writeFileSync(filePath, modBuf);

    await assert.rejects(
      () =>
        uiRequest(fx.core, {
          path: route,
          method: "GET",
          offset: first1.next,
          transferId: first1.transferId,
        }),
      (err: unknown) =>
        err instanceof StudioError &&
        err.status === 409 &&
        err.code === "TRANSFER_SOURCE_CHANGED",
    );
    assert.equal(fx.core.transfers.getStats().activeHandles, 0);

    // Case 2: Same-size atomic replacement via rename (different inode)
    const first2 = (await uiRequest(fx.core, {
      path: route,
      method: "GET",
      offset: 0,
    })) as { transferId: string; next: number };
    const replacementPath = path.join(fx.project.root, "replacement.tmp");
    writeFileSync(replacementPath, Buffer.alloc(fileSize, "Z"));
    renameSync(replacementPath, filePath);

    await assert.rejects(
      () =>
        uiRequest(fx.core, {
          path: route,
          method: "GET",
          offset: first2.next,
          transferId: first2.transferId,
        }),
      (err: unknown) =>
        err instanceof StudioError &&
        err.status === 409 &&
        err.code === "TRANSFER_SOURCE_CHANGED",
    );
    assert.equal(fx.core.transfers.getStats().activeHandles, 0);

    // Case 3: Symlink replacement pointing outside project root
    const first3 = (await uiRequest(fx.core, {
      path: route,
      method: "GET",
      offset: 0,
    })) as { transferId: string; next: number };
    const outsideFile = path.join(fx.dir, "outside-secret.txt");
    writeFileSync(outsideFile, Buffer.alloc(fileSize, "S"));
    unlinkSync(filePath);
    symlinkSync(outsideFile, filePath);

    await assert.rejects(
      () =>
        uiRequest(fx.core, {
          path: route,
          method: "GET",
          offset: first3.next,
          transferId: first3.transferId,
        }),
      (err: unknown) =>
        err instanceof StudioError &&
        err.status === 409 &&
        err.code === "TRANSFER_SOURCE_CHANGED",
    );
    assert.equal(fx.core.transfers.getStats().activeHandles, 0);
  } finally {
    fx.clean();
  }
});

test("Q9: 显式取消释放、句柄总量上限与空闲/TTL 过期自动清理（绝不永久按 revisionId 缓存）", async () => {
  const fx = setupQ9Fixture();
  try {
    const filePath = path.join(fx.project.root, "cancelable.txt");
    writeFileSync(filePath, Buffer.alloc(900 * 1024, "K"));
    const rev = fx.core.importPaths(fx.project.id, ["cancelable.txt"]);
    const route = `/api/projects/${fx.project.id}/files/${rev.id}/0`;

    const first = (await uiRequest(fx.core, {
      path: route,
      method: "GET",
      offset: 0,
    })) as { transferId: string; next: number };
    assert.equal(fx.core.transfers.getStats().activeHandles, 1);

    // Cancel transfer explicitly
    const cancelled = (await uiRequest(fx.core, {
      path: route,
      method: "GET",
      transferId: first.transferId,
      cancelTransfer: true,
    })) as { released: boolean };
    assert.equal(cancelled.released, true);
    assert.equal(fx.core.transfers.getStats().activeHandles, 0);

    // Subsequent chunk read on released handle must fail with 410 TRANSFER_HANDLE_EXPIRED
    await assert.rejects(
      () =>
        uiRequest(fx.core, {
          path: route,
          method: "GET",
          offset: first.next,
          transferId: first.transferId,
        }),
      (err: unknown) =>
        err instanceof StudioError &&
        err.status === 410 &&
        err.code === "TRANSFER_HANDLE_EXPIRED",
    );

    // Test deterministic idle/TTL expiry & maxHandles cap with virtual clock
    let clockMs = 1_000_000;
    const mgr = new AssetTransferManager({
      ttlMs: 10_000,
      idleTimeoutMs: 4_000,
      maxHandles: 2,
      now: () => clockMs,
    });
    const verified = fx.core.assetFileVerified(fx.project.id, rev.id, 0);
    const failFn = (m: string, status = 400, code?: string): never => {
      throw new StudioError(status, m, code);
    };
    const h1 = mgr.open({
      projectId: fx.project.id,
      revisionId: rev.id,
      index: 0,
      projectRoot: verified.projectRoot,
      filePath: verified.file,
      identity: verified.identity,
      metadata: verified.metadata,
      failFn,
    });
    const h2 = mgr.open({
      projectId: fx.project.id,
      revisionId: rev.id,
      index: 0,
      projectRoot: verified.projectRoot,
      filePath: verified.file,
      identity: verified.identity,
      metadata: verified.metadata,
      failFn,
    });
    assert.throws(
      () =>
        mgr.open({
          projectId: fx.project.id,
          revisionId: rev.id,
          index: 0,
          projectRoot: verified.projectRoot,
          filePath: verified.file,
          identity: verified.identity,
          metadata: verified.metadata,
          failFn,
        }),
      (err: unknown) =>
        err instanceof StudioError &&
        err.status === 429 &&
        err.code === "TRANSFER_HANDLE_LIMIT",
    );

    // Advance past idleTimeoutMs (4s) -> both handles expire
    clockMs += 4_500;
    assert.throws(
      () =>
        mgr.readChunk({
          handleId: h1.handleId,
          projectId: fx.project.id,
          revisionId: rev.id,
          index: 0,
          offset: 0,
          failFn,
        }),
      (err: unknown) =>
        err instanceof StudioError &&
        err.status === 410 &&
        err.code === "TRANSFER_HANDLE_EXPIRED",
    );
    assert.equal(mgr.getStats().activeHandles, 0);
    assert.equal(mgr.release(h2.handleId), false);
  } finally {
    fx.clean();
  }
});
