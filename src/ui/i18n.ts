import {
  createContext,
  createElement,
  useCallback,
  useContext,
  useEffect,
  useMemo,
  useState,
  type ReactNode,
} from "react";
import type { AssetCategory } from "../shared/asset-categories";
import type { GenerationKind, GenerationTask } from "../shared/types";
import { shellEn, shellZhCN } from "./locales/shell";
import { previewEn, previewZhCN } from "./locales/preview";
import { workspaceEn, workspaceZhCN } from "./locales/workspace";
import {
  characterWorkflowEn,
  characterWorkflowZhCN,
} from "./locales/character-workflow";

export const SUPPORTED_LOCALES = ["en", "zh-CN"] as const;
export type Locale = (typeof SUPPORTED_LOCALES)[number];

export const LOCALE_STORAGE_KEY = "codex_locale";

export const domainDictionaries = {
  shell: { en: shellEn, "zh-CN": shellZhCN },
  preview: { en: previewEn, "zh-CN": previewZhCN },
  workspace: { en: workspaceEn, "zh-CN": workspaceZhCN },
  characterWorkflow: { en: characterWorkflowEn, "zh-CN": characterWorkflowZhCN },
} as const;

const en = {
  ...shellEn,
  ...previewEn,
  ...workspaceEn,
  ...characterWorkflowEn,
} as const satisfies Record<string, string>;

export type TranslationKey = keyof typeof en;

const zhCN: Record<TranslationKey, string> = {
  ...shellZhCN,
  ...previewZhCN,
  ...workspaceZhCN,
  ...characterWorkflowZhCN,
};

export const dictionaries: Record<Locale, Record<TranslationKey, string>> = {
  en,
  "zh-CN": zhCN,
};

export const ASSET_CATEGORY_KEYS: Record<AssetCategory, TranslationKey> = {
  角色: "category.character",
  装备: "category.equipment",
  植被: "category.foliage",
  建筑: "category.architecture",
  道具: "category.prop",
  场景: "category.scene",
  界面: "category.ui",
  特效: "category.vfx",
  音效: "category.audio",
  文档: "category.document",
  其他: "category.other",
};

const ENGINE_KEYS: Record<string, TranslationKey> = {
  godot: "engine.godot",
  unity: "engine.unity",
  unreal: "engine.unreal",
  other: "engine.other",
};

const KIND_KEYS: Record<string, TranslationKey> = {
  image: "kind.image",
  model: "kind.model",
  document: "kind.document",
  source: "kind.source",
  audio: "kind.audio",
  video: "kind.video",
};

const STATUS_KEYS: Record<string, TranslationKey> = {
  pending: "status.pending",
  awaiting_agent: "status.awaiting_agent",
  awaiting_manual: "status.awaiting_manual",
  awaiting_review: "status.awaiting_review",
  succeeded: "status.succeeded",
  cancelled: "status.cancelled",
  active: "status.active",
};

const GENERATION_KEYS: Record<GenerationKind, TranslationKey> = {
  image: "generation.image",
  video: "generation.video",
  model: "generation.model",
  animation: "generation.animation",
  audio: "generation.audio",
};

const TASK_KEYS: Record<GenerationTask["status"], TranslationKey> = {
  draft: "task.draft",
  running: "task.running",
  succeeded: "task.succeeded",
  failed: "task.failed",
  interrupted: "task.interrupted",
  cancelled: "task.cancelled",
};

export const SERVER_ERROR_KEYS: Record<string, TranslationKey> = {
  STATE_LOCK_TIMEOUT: "serverError.STATE_LOCK_TIMEOUT",
  UPLOAD_STAGED_TAMPERED: "serverError.UPLOAD_STAGED_TAMPERED",
  INPUT_CHANGED_DURING_FREEZE: "serverError.INPUT_CHANGED_DURING_FREEZE",
  DEDUP_TARGET_CHANGED: "serverError.DEDUP_TARGET_CHANGED",
  STATE_EXPORT_PENDING: "serverError.STATE_EXPORT_PENDING",
  STATE_FILE_CORRUPT: "serverError.STATE_FILE_CORRUPT",
  STATE_SYNC_CONFLICT: "serverError.STATE_SYNC_CONFLICT",
};

export type TranslationParams = Record<string, string | number>;

export function isSupportedLocale(value: unknown): value is Locale {
  return value === "en" || value === "zh-CN";
}

function matchLocaleTag(tag?: string | null): Locale | undefined {
  if (!tag) return undefined;
  const lower = tag.toLowerCase();
  if (lower.startsWith("zh")) return "zh-CN";
  if (lower.startsWith("en")) return "en";
  return undefined;
}

export function detectBrowserLocale(
  language?: string | readonly string[] | null,
): Locale {
  if (Array.isArray(language)) {
    for (const candidate of language) {
      const matched = matchLocaleTag(candidate);
      if (matched) return matched;
    }
    return "en";
  }
  if (language !== undefined && language !== null) {
    return (language as string).toLowerCase().startsWith("zh") ? "zh-CN" : "en";
  }
  if (typeof navigator !== "undefined") {
    if (Array.isArray(navigator.languages) && navigator.languages.length > 0) {
      for (const candidate of navigator.languages) {
        const matched = matchLocaleTag(candidate);
        if (matched) return matched;
      }
    }
    if (navigator.language) {
      return navigator.language.toLowerCase().startsWith("zh") ? "zh-CN" : "en";
    }
  }
  return "en";
}

export function resolveInitialLocale(): Locale {
  if (typeof window !== "undefined") {
    try {
      const saved = window.localStorage.getItem(LOCALE_STORAGE_KEY);
      if (isSupportedLocale(saved)) return saved;
    } catch {}
  }
  return detectBrowserLocale();
}

let activeLocale: Locale = resolveInitialLocale();

export function getCurrentLocale(): Locale {
  return activeLocale;
}

export function applyLocale(locale: Locale): Locale {
  activeLocale = locale;
  if (typeof document !== "undefined") {
    document.documentElement.lang = locale;
  }
  return locale;
}

export function persistLocale(locale: Locale): void {
  if (typeof window === "undefined") return;
  try {
    window.localStorage.setItem(LOCALE_STORAGE_KEY, locale);
  } catch {}
}

export function formatShortDate(
  iso: string,
  locale: Locale = activeLocale,
): string {
  return new Date(iso).toLocaleDateString(locale, {
    month: "short",
    day: "numeric",
  });
}

export function translate(
  key: TranslationKey,
  params?: TranslationParams,
  locale: Locale = activeLocale,
): string {
  const template = dictionaries[locale][key];
  if (!params) return template;
  return template.replace(/\{(\w+)\}/g, (match, name: string) =>
    Object.prototype.hasOwnProperty.call(params, name)
      ? String(params[name])
      : match,
  );
}

export function getAssetCategoryLabel(
  category: AssetCategory,
  locale: Locale = activeLocale,
): string {
  return translate(ASSET_CATEGORY_KEYS[category], undefined, locale);
}

export function getEngineName(
  engine: string,
  locale: Locale = activeLocale,
): string {
  const key = ENGINE_KEYS[engine];
  return key ? translate(key, undefined, locale) : engine;
}

export function getKindName(
  kind: string,
  locale: Locale = activeLocale,
): string {
  const key = KIND_KEYS[kind];
  return key ? translate(key, undefined, locale) : kind;
}

export function getStatusName(
  status: string,
  locale: Locale = activeLocale,
): string {
  const key = STATUS_KEYS[status];
  return key ? translate(key, undefined, locale) : status;
}

export function getGenerationLabel(
  kind: GenerationKind,
  locale: Locale = activeLocale,
): string {
  return translate(GENERATION_KEYS[kind], undefined, locale);
}

export function getTaskLabel(
  status: GenerationTask["status"],
  locale: Locale = activeLocale,
): string {
  return translate(TASK_KEYS[status], undefined, locale);
}

export function getServerErrorMessage(
  code?: string | null,
  fallback?: string,
  locale: Locale = activeLocale,
): string | undefined {
  if (code) {
    const key = SERVER_ERROR_KEYS[code];
    if (key) return translate(key, undefined, locale);
  }
  return fallback;
}

export interface LocaleContextValue {
  locale: Locale;
  setLocale: (locale: Locale) => void;
  toggleLocale: () => void;
  t: (key: TranslationKey, params?: TranslationParams) => string;
}

const LocaleContext = createContext<LocaleContextValue>({
  locale: activeLocale,
  setLocale: () => {},
  toggleLocale: () => {},
  t: (key, params) => translate(key, params, activeLocale),
});

export function LocaleProvider({
  initialLocale,
  children,
}: {
  initialLocale?: Locale;
  children: ReactNode;
}) {
  const [locale, setLocaleState] = useState<Locale>(() =>
    applyLocale(initialLocale ?? resolveInitialLocale()),
  );

  const setLocale = useCallback((next: Locale) => {
    applyLocale(next);
    persistLocale(next);
    setLocaleState(next);
  }, []);

  const toggleLocale = useCallback(() => {
    setLocaleState((prev) => {
      const next: Locale = prev === "zh-CN" ? "en" : "zh-CN";
      applyLocale(next);
      persistLocale(next);
      return next;
    });
  }, []);

  useEffect(() => {
    applyLocale(locale);
  }, [locale]);

  const value = useMemo<LocaleContextValue>(
    () => ({
      locale,
      setLocale,
      toggleLocale,
      t: (key, params) => translate(key, params, locale),
    }),
    [locale, setLocale, toggleLocale],
  );

  return createElement(LocaleContext.Provider, { value }, children);
}

export function useLocale(): LocaleContextValue {
  return useContext(LocaleContext);
}
