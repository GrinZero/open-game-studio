import test from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import {
  LOCALE_STORAGE_KEY,
  SERVER_ERROR_KEYS,
  SUPPORTED_LOCALES,
  applyLocale,
  detectBrowserLocale,
  dictionaries,
  domainDictionaries,
  formatShortDate,
  getAssetCategoryLabel,
  getCurrentLocale,
  getEngineName,
  getKindName,
  getServerErrorMessage,
  getStatusName,
  persistLocale,
  resolveInitialLocale,
  translate,
  type Locale,
  type TranslationKey,
} from "../src/ui/i18n";
import { request } from "../src/ui/api";
import {
  assetCategories,
  assetCategoryTags,
} from "../src/shared/asset-categories";
import type { AssetRevision, Canvas } from "../src/shared/types";
import { assetPreviewOptions } from "../src/ui/asset-preview-options";
import { getTestMotionLabel } from "../src/ui/vrm-test-motion";
import { resolveCanvasImages } from "../src/ui/canvas-drop";
import {
  copyCanvasSelection,
  pasteCanvasSelection,
} from "../src/ui/canvas-clipboard";
import { CodexReferenceStore } from "../src/ui/codex-references";

function withGlobals(
  overrides: {
    window?: unknown;
    navigator?: unknown;
    document?: unknown;
  },
  fn: () => void,
) {
  const prevWindow = Object.getOwnPropertyDescriptor(globalThis, "window");
  const prevNavigator = Object.getOwnPropertyDescriptor(
    globalThis,
    "navigator",
  );
  const prevDocument = Object.getOwnPropertyDescriptor(globalThis, "document");
  const prevLocale = getCurrentLocale();

  try {
    if ("window" in overrides) {
      Object.defineProperty(globalThis, "window", {
        value: overrides.window,
        configurable: true,
        writable: true,
      });
    }
    if ("navigator" in overrides) {
      Object.defineProperty(globalThis, "navigator", {
        value: overrides.navigator,
        configurable: true,
        writable: true,
      });
    }
    if ("document" in overrides) {
      Object.defineProperty(globalThis, "document", {
        value: overrides.document,
        configurable: true,
        writable: true,
      });
    }
    fn();
  } finally {
    if (prevWindow) {
      Object.defineProperty(globalThis, "window", prevWindow);
    } else {
      delete (globalThis as Record<string, unknown>).window;
    }
    if (prevNavigator) {
      Object.defineProperty(globalThis, "navigator", prevNavigator);
    } else {
      delete (globalThis as Record<string, unknown>).navigator;
    }
    if (prevDocument) {
      Object.defineProperty(globalThis, "document", prevDocument);
    } else {
      delete (globalThis as Record<string, unknown>).document;
    }
    applyLocale(prevLocale);
  }
}

test("en and zh-CN dictionaries have identical key sets and non-empty values", () => {
  const enKeys = Object.keys(dictionaries.en).sort();
  const zhKeys = Object.keys(dictionaries["zh-CN"]).sort();
  assert.deepEqual(enKeys, zhKeys);
  assert.ok(enKeys.length > 0);
  for (const locale of SUPPORTED_LOCALES) {
    for (const key of enKeys as TranslationKey[]) {
      const val = dictionaries[locale][key];
      assert.equal(typeof val, "string");
      assert.ok(val.trim().length > 0, `Empty translation for ${locale}:${key}`);
    }
  }
});

test("detectBrowserLocale maps zh* to zh-CN and everything else to en", () => {
  assert.equal(detectBrowserLocale("zh-CN"), "zh-CN");
  assert.equal(detectBrowserLocale("zh-TW"), "zh-CN");
  assert.equal(detectBrowserLocale("zh-Hans"), "zh-CN");
  assert.equal(detectBrowserLocale("zh"), "zh-CN");
  assert.equal(detectBrowserLocale("en-US"), "en");
  assert.equal(detectBrowserLocale("en"), "en");
  assert.equal(detectBrowserLocale("ja-JP"), "en");
  assert.equal(detectBrowserLocale("fr"), "en");
  assert.equal(detectBrowserLocale(""), "en");
  assert.equal(detectBrowserLocale(undefined), "en");
});

test("resolveInitialLocale prefers stored locale, falls back to navigator.language, and tolerates throwing localStorage", () => {
  const store = new Map<string, string>();
  const mockStorage = {
    getItem: (k: string) => store.get(k) ?? null,
    setItem: (k: string, v: string) => {
      store.set(k, v);
    },
  };

  // Fallback to navigator.language when nothing stored
  withGlobals(
    { window: { localStorage: mockStorage }, navigator: { language: "en-US" } },
    () => {
      assert.equal(resolveInitialLocale(), "en");
    },
  );
  withGlobals(
    { window: { localStorage: mockStorage }, navigator: { language: "zh-CN" } },
    () => {
      assert.equal(resolveInitialLocale(), "zh-CN");
    },
  );

  // Stored locale overrides navigator.language
  store.set(LOCALE_STORAGE_KEY, "zh-CN");
  withGlobals(
    { window: { localStorage: mockStorage }, navigator: { language: "en-US" } },
    () => {
      assert.equal(resolveInitialLocale(), "zh-CN");
    },
  );

  // Invalid stored value falls back to navigator.language
  store.set(LOCALE_STORAGE_KEY, "invalid-locale");
  withGlobals(
    { window: { localStorage: mockStorage }, navigator: { language: "en-GB" } },
    () => {
      assert.equal(resolveInitialLocale(), "en");
    },
  );

  // Throwing localStorage (e.g., sandboxed MCP App iframe) never throws
  const throwingStorage = {
    getItem: () => {
      throw new DOMException("SecurityError");
    },
    setItem: () => {
      throw new DOMException("SecurityError");
    },
  };
  withGlobals(
    {
      window: { localStorage: throwingStorage },
      navigator: { language: "zh-HK" },
    },
    () => {
      assert.equal(resolveInitialLocale(), "zh-CN");
      assert.doesNotThrow(() => persistLocale("en"));
    },
  );
});

test("applyLocale syncs document.documentElement.lang and updates current locale", () => {
  const doc = { documentElement: { lang: "" } };
  withGlobals({ document: doc }, () => {
    applyLocale("en");
    assert.equal(doc.documentElement.lang, "en");
    assert.equal(getCurrentLocale(), "en");

    applyLocale("zh-CN");
    assert.equal(doc.documentElement.lang, "zh-CN");
    assert.equal(getCurrentLocale(), "zh-CN");
  });
});

test("translate interpolates named parameters and falls back cleanly", () => {
  assert.equal(
    translate("projects.coverAlt", { name: "Starforger" }, "en"),
    "Starforger cover",
  );
  assert.equal(
    translate("projects.coverAlt", { name: "星铸者" }, "zh-CN"),
    "星铸者封面",
  );
  assert.equal(
    translate("category.groupAria", { category: "Props", count: 3 }, "en"),
    "Props, 3 assets",
  );
  assert.equal(
    translate("category.groupAria", { category: "道具", count: 3 }, "zh-CN"),
    "道具，3 个资源",
  );
});

test("formatShortDate formats dates according to the requested locale", () => {
  const iso = "2026-04-15T14:30:00.000Z";
  const enStamp = formatShortDate(iso, "en");
  const zhStamp = formatShortDate(iso, "zh-CN");
  assert.ok(enStamp.length > 0);
  assert.ok(zhStamp.length > 0);
  assert.notEqual(enStamp, zhStamp);
});

test("getAssetCategoryLabel maps every canonical category while preserving Chinese storage tags", () => {
  const sampleAsset = { kind: "image" as const, name: "Sample", tags: [] };
  for (const category of assetCategories) {
    const enLabel = getAssetCategoryLabel(category, "en");
    const zhLabel = getAssetCategoryLabel(category, "zh-CN");
    assert.ok(enLabel.length > 0);
    assert.equal(zhLabel, category);
    // Persisted storage tags remain canonical Chinese ("分类:*")
    const tags = assetCategoryTags(sampleAsset, category);
    assert.deepEqual(tags, [`分类:${category}`]);
  }
});

test("engine, kind, and status helpers return localized labels for both locales", () => {
  const locales: Locale[] = ["en", "zh-CN"];
  for (const locale of locales) {
    assert.ok(getEngineName("other", locale).length > 0);
    assert.ok(getKindName("model", locale).length > 0);
    assert.ok(getStatusName("awaiting_review", locale).length > 0);
  }
  assert.equal(getEngineName("other", "en"), "General");
  assert.equal(getEngineName("other", "zh-CN"), "通用");
  assert.equal(getKindName("image", "en"), "Image");
  assert.equal(getKindName("image", "zh-CN"), "图片");
});

test("domainDictionaries have per-namespace key parity, non-empty values, and no cross-namespace key collisions", () => {
  const seenKeys = new Map<string, string>();
  for (const [namespace, pair] of Object.entries(domainDictionaries)) {
    const enKeys = Object.keys(pair.en).sort();
    const zhKeys = Object.keys(pair["zh-CN"]).sort();
    assert.deepEqual(
      enKeys,
      zhKeys,
      `Namespace "${namespace}" has mismatched keys between en and zh-CN`,
    );
    assert.ok(enKeys.length > 0, `Namespace "${namespace}" should not be empty`);
    for (const key of enKeys) {
      assert.ok(
        !seenKeys.has(key),
        `Duplicate translation key "${key}" in "${namespace}" and "${seenKeys.get(key)}"`,
      );
      seenKeys.set(key, namespace);
      const enVal = (pair.en as Record<string, string>)[key];
      const zhVal = (pair["zh-CN"] as Record<string, string>)[key];
      assert.ok(enVal.trim().length > 0, `Empty en value for ${namespace}.${key}`);
      assert.ok(
        zhVal.trim().length > 0,
        `Empty zh-CN value for ${namespace}.${key}`,
      );
    }
  }
  assert.equal(seenKeys.size, Object.keys(dictionaries.en).length);
});

test("every translation key has identical interpolation placeholders across en and zh-CN", () => {
  const extractPlaceholders = (text: string): string[] => {
    const matches = text.match(/\{[a-zA-Z0-9_]+\}/g) ?? [];
    return [...new Set(matches)].sort();
  };
  for (const key of Object.keys(dictionaries.en) as TranslationKey[]) {
    const enVars = extractPlaceholders(dictionaries.en[key]);
    const zhVars = extractPlaceholders(dictionaries["zh-CN"][key]);
    assert.deepEqual(
      enVars,
      zhVars,
      `Placeholder mismatch for "${key}": en=${JSON.stringify(enVars)} vs zh-CN=${JSON.stringify(zhVars)}`,
    );
  }
});

test("projects.missingDirectoryError uses productized copy without MCP/project_manage jargon", () => {
  for (const locale of SUPPORTED_LOCALES) {
    const copy = dictionaries[locale]["projects.missingDirectoryError"];
    assert.ok(copy.trim().length > 0);
    assert.doesNotMatch(
      copy,
      /\bMCP\b/i,
      `projects.missingDirectoryError (${locale}) must not mention MCP`,
    );
    assert.doesNotMatch(
      copy,
      /project_manage/i,
      `projects.missingDirectoryError (${locale}) must not mention project_manage`,
    );
  }
});

test("static scan: no hardcoded Chinese strings remain in src/ui outside allowlisted files", () => {
  const uiRoot = path.resolve(process.cwd(), "src/ui");
  const walk = (dir: string): string[] => {
    const entries = fs.readdirSync(dir, { withFileTypes: true });
    const out: string[] = [];
    for (const entry of entries) {
      const fullPath = path.join(dir, entry.name);
      if (entry.isDirectory()) {
        out.push(...walk(fullPath));
      } else if (/\.(ts|tsx)$/.test(entry.name)) {
        out.push(fullPath);
      }
    }
    return out;
  };

  const violations: string[] = [];
  for (const fullPath of walk(uiRoot)) {
    const relPath = path.relative(process.cwd(), fullPath).replace(/\\/g, "/");
    if (relPath.startsWith("src/ui/locales/") || relPath === "src/ui/i18n.ts") {
      continue;
    }
    const lines = fs.readFileSync(fullPath, "utf8").split(/\r?\n/);
    lines.forEach((line, index) => {
      if (!/[\u4e00-\u9fff]/.test(line)) return;
      // Explicit allowlist: backend error-matching regex in src/ui/api.ts
      if (
        relPath === "src/ui/api.ts" &&
        /发生变化\|已过期\|句柄无效\|长度不一致/.test(line)
      ) {
        return;
      }
      violations.push(`${relPath}:${index + 1}: ${line.trim()}`);
    });
  }

  assert.equal(
    violations.length,
    0,
    `Hardcoded Chinese characters found in src/ui:\n${violations.join("\n")}`,
  );
});

test("non-React helper modules resolve localized copy dynamically on locale switch", async () => {
  const prevLocale = getCurrentLocale();
  try {
    const sampleRev = {
      files: [{ mime: "image/png" }, { mime: "video/mp4" }],
    } as AssetRevision;
    const sampleCanvas = {
      nodes: [
        {
          id: "flow",
          type: "workflow",
          position: { x: 0, y: 0 },
          data: { title: "Flow", instanceId: "inst-1" },
        },
        {
          id: "note",
          type: "note",
          position: { x: 10, y: 10 },
          data: { title: "Note", text: "Hi" },
        },
      ],
      edges: [],
    } as unknown as Canvas;

    // English
    applyLocale("en");
    assert.deepEqual(
      assetPreviewOptions("image", sampleRev).map((o) => o.label),
      ["Video", "Image"],
    );
    assert.equal(getTestMotionLabel("walk_cycle_90f.vrma"), "Standard Walk Test");
    await assert.rejects(
      resolveCanvasImages({
        files: [new File([], "empty.png")],
        html: "",
        uriList: "",
        text: "",
      }),
      /empty/i,
    );
    assert.throws(
      () => copyCanvasSelection(sampleCanvas, ["flow"], "proj-1"),
      /run history/i,
    );
    const copiedEn = copyCanvasSelection(sampleCanvas, ["note"], "proj-1");
    assert.throws(
      () => pasteCanvasSelection(copiedEn, "proj-2", { x: 0, y: 0 }, () => "id"),
      /same project/i,
    );
    let publishedEn = "";
    const storeEn = new CodexReferenceStore(async (text) => {
      publishedEn = text;
    });
    await storeEn.clear();
    assert.equal(publishedEn, translate("codex.ref.clearedNotice", undefined, "en"));

    // Simplified Chinese
    applyLocale("zh-CN");
    assert.deepEqual(
      assetPreviewOptions("image", sampleRev).map((o) => o.label),
      ["视频", "图片"],
    );
    assert.equal(getTestMotionLabel("walk_cycle_90f.vrma"), "标准步行测试");
    await assert.rejects(
      resolveCanvasImages({
        files: [new File([], "empty.png")],
        html: "",
        uriList: "",
        text: "",
      }),
      /空图片/,
    );
    assert.throws(
      () => copyCanvasSelection(sampleCanvas, ["flow"], "proj-1"),
      /运行记录/,
    );
    assert.throws(
      () => pasteCanvasSelection(copiedEn, "proj-2", { x: 0, y: 0 }, () => "id"),
      /同一项目/,
    );
    let publishedZh = "";
    const storeZh = new CodexReferenceStore(async (text) => {
      publishedZh = text;
    });
    await storeZh.clear();
    assert.equal(
      publishedZh,
      translate("codex.ref.clearedNotice", undefined, "zh-CN"),
    );
  } finally {
    applyLocale(prevLocale);
  }
});

test("detectBrowserLocale and resolveInitialLocale prioritize navigator.languages", () => {
  assert.equal(detectBrowserLocale(["en-US", "zh-CN"]), "en");
  assert.equal(detectBrowserLocale(["fr-FR", "zh-CN"]), "zh-CN");
  assert.equal(detectBrowserLocale(["zh-TW", "en-US"]), "zh-CN");
  assert.equal(detectBrowserLocale(["ja-JP", "de-DE"]), "en");

  const emptyStorage = {
    getItem: () => null,
    setItem: () => {},
  };
  withGlobals(
    {
      window: { localStorage: emptyStorage },
      navigator: { languages: ["en-GB", "zh-CN"], language: "zh-CN" },
    },
    () => {
      assert.equal(resolveInitialLocale(), "en");
    },
  );
  withGlobals(
    {
      window: { localStorage: emptyStorage },
      navigator: { languages: ["fr-FR", "zh-Hans"], language: "en-US" },
    },
    () => {
      assert.equal(resolveInitialLocale(), "zh-CN");
    },
  );
  withGlobals(
    {
      window: { localStorage: emptyStorage },
      navigator: { languages: ["fr-FR", "de-DE"], language: "zh-TW" },
    },
    () => {
      assert.equal(resolveInitialLocale(), "zh-CN");
    },
  );
});

test("getServerErrorMessage maps structured server error codes for both locales", () => {
  for (const code of Object.keys(SERVER_ERROR_KEYS)) {
    const enMsg = getServerErrorMessage(code, "fallback", "en");
    const zhMsg = getServerErrorMessage(code, "fallback", "zh-CN");
    assert.ok(enMsg && enMsg !== "fallback", `Missing en message for ${code}`);
    assert.ok(zhMsg && zhMsg !== "fallback", `Missing zh-CN message for ${code}`);
    assert.notEqual(enMsg, zhMsg);
  }
  assert.equal(
    getServerErrorMessage("unknown_code", "Original server message", "en"),
    "Original server message",
  );
  assert.equal(
    getServerErrorMessage(undefined, "Original server message", "zh-CN"),
    "Original server message",
  );
});

test("request() localizes structured server error codes and falls back to raw error", async () => {
  const prevFetch = globalThis.fetch;
  const prevLocale = getCurrentLocale();
  try {
    globalThis.fetch = (async () =>
      new Response(
        JSON.stringify({
          code: "STATE_LOCK_TIMEOUT",
          error: "项目状态文件导出锁等待超时，请稍后重试",
        }),
        { status: 503, headers: { "Content-Type": "application/json" } },
      )) as typeof fetch;

    applyLocale("en");
    await assert.rejects(
      () => request("/api/projects"),
      (err: unknown) =>
        err instanceof Error &&
        err.message ===
          translate("serverError.STATE_LOCK_TIMEOUT", undefined, "en"),
    );

    applyLocale("zh-CN");
    await assert.rejects(
      () => request("/api/projects"),
      (err: unknown) =>
        err instanceof Error &&
        err.message ===
          translate("serverError.STATE_LOCK_TIMEOUT", undefined, "zh-CN"),
    );

    globalThis.fetch = (async () =>
      new Response(
        JSON.stringify({
          code: "UNMAPPED_CODE",
          error: "Custom raw backend message",
        }),
        { status: 400, headers: { "Content-Type": "application/json" } },
      )) as typeof fetch;

    applyLocale("en");
    await assert.rejects(
      () => request("/api/projects"),
      (err: unknown) =>
        err instanceof Error && err.message === "Custom raw backend message",
    );
  } finally {
    globalThis.fetch = prevFetch;
    applyLocale(prevLocale);
  }
});
