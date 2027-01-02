import { useEffect, useState, useSyncExternalStore } from "react";
import { Link2, Loader2, X } from "lucide-react";
import { codexReferences, supportsCodexReferences } from "./api";
import { translate, useLocale } from "./i18n";

export function CodexReferenceBar() {
  const { t } = useLocale();
  const references = useSyncExternalStore(
    codexReferences.subscribe,
    codexReferences.getSnapshot,
  );
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  useEffect(() => {
    // A newly loaded view has no chips; clear the preceding view's host context.
    if (supportsCodexReferences())
      codexReferences.clear().catch((error) =>
        setError(
          translate("codex.ref.resetError", {
            message:
              error instanceof Error
                ? error.message
                : translate("common.retry"),
          }),
        ),
      );
  }, []);
  async function remove(task: () => Promise<void>) {
    setBusy(true);
    setError("");
    try {
      await task();
    } catch (error) {
      setError(
        error instanceof Error ? error.message : t("codex.ref.removeError"),
      );
    } finally {
      setBusy(false);
    }
  }
  if (!references.length && !error) return null;
  return (
    <aside className="codex-references" aria-label={t("codex.ref.barAria")}>
      <div className="codex-references-heading">
        <span>
          <Link2 size={14} />
          {t("codex.ref.heading")}
        </span>
        <button
          className="button small"
          disabled={busy}
          onClick={() => remove(() => codexReferences.clear())}
        >
          {t("codex.ref.clearAll")}
        </button>
      </div>
      <div className="codex-reference-chips">
        {references.map(({ key, context }) => {
          const label =
            context.selection.length === 1
              ? context.selection[0].title
              : t("codex.ref.multiLabel", {
                  canvas: context.canvas.name,
                  count: context.selection.length,
                });
          return (
            <div
              className="codex-reference-chip"
              key={key}
              title={`${context.project.name} / ${context.canvas.name}: ${context.selection.map((item) => item.title).join(", ")}`}
            >
              <Link2 size={12} />
              <span>{label}</span>
              <button
                className="icon-button"
                disabled={busy}
                aria-label={t("codex.ref.removeAria", { label })}
                onClick={() => remove(() => codexReferences.remove(key))}
              >
                <X size={12} />
              </button>
            </div>
          );
        })}
      </div>
      <p role="status">
        {busy ? (
          <>
            <Loader2 size={12} className="spin" />
            {t("codex.ref.updating")}
          </>
        ) : references.length ? (
          t("codex.ref.ready")
        ) : (
          t("codex.ref.retrySync")
        )}
      </p>
      {error && (
        <p className="handoff-error" role="alert">
          {error}
        </p>
      )}
    </aside>
  );
}
