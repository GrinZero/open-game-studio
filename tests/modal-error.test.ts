import test from "node:test";
import assert from "node:assert/strict";
import { formatModalError } from "../src/ui/modal-error";
import { applyLocale, getCurrentLocale } from "../src/ui/i18n";

test("formatModalError preserves readable Error messages", () => {
  assert.equal(
    formatModalError(new Error("目录已存在，请更换路径")),
    "目录已存在，请更换路径",
  );
});

test("formatModalError strips stack trace lines from Error messages", () => {
  const err = new Error(
    "无法访问目标目录\n    at pickDir (/app/src/server/http.ts:42:11)\n    at processTicksAndRejections (node:internal/process/task_queues:95:5)",
  );
  assert.equal(formatModalError(err), "无法访问目标目录");
});

test("formatModalError trims non-empty string errors", () => {
  assert.equal(formatModalError("  权限不足  "), "权限不足");
});

test("formatModalError uses localized fallback for empty or non-Error values", () => {
  const prevLocale = getCurrentLocale();
  try {
    applyLocale("zh-CN");
    assert.equal(formatModalError(new Error("   ")), "操作失败，请重试");
    assert.equal(formatModalError(""), "操作失败，请重试");
    assert.equal(formatModalError(null), "操作失败，请重试");
    assert.equal(formatModalError(undefined), "操作失败，请重试");
    assert.equal(formatModalError({ code: 500 }), "操作失败，请重试");

    applyLocale("en");
    assert.equal(
      formatModalError(new Error("   ")),
      "Operation failed. Please retry.",
    );
    assert.equal(formatModalError(""), "Operation failed. Please retry.");
    assert.equal(
      formatModalError({ code: 500 }, "自定义兜底提示"),
      "自定义兜底提示",
    );
  } finally {
    applyLocale(prevLocale);
  }
});
