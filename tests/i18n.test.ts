import test from "node:test";
import assert from "node:assert/strict";
import {
  LOCALE_STORAGE_KEY,
  SERVER_ERROR_KEYS,
  SUPPORTED_LOCALES,
  applyLocale,
  detectBrowserLocale,
  dictionaries,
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
  useI18n,
  useLocale,
  type Locale,
  type TranslationKey,
} from "../src/ui/i18n";
import {
  assetCategories,
  assetCategoryTags,
} from "../src/shared/asset-categories";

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

test("useI18n is exported as an alias of useLocale", () => {
  assert.equal(typeof useI18n, "function");
  assert.equal(useI18n, useLocale);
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

