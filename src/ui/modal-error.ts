import { translate, type Locale } from "./i18n";

export type PerformOptions = {
  silentGlobalError?: boolean;
};

const STACK_FRAME_LINE = /^\s+at\s+/;

export function formatModalError(
  error: unknown,
  fallback?: string,
  locale?: Locale,
): string {
  const raw =
    error instanceof Error
      ? error.message
      : typeof error === "string"
        ? error
        : "";
  const cleaned = raw
    .split(/\r?\n/)
    .filter((line) => !STACK_FRAME_LINE.test(line))
    .join("\n")
    .trim();
  return (
    cleaned || fallback || translate("common.operationFailed", undefined, locale)
  );
}
