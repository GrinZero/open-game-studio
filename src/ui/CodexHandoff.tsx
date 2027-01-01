import { useEffect, useRef, useState } from "react";
import {
  Check,
  Copy,
  FileText,
  Link2,
  Loader2,
  RefreshCw,
  X,
} from "lucide-react";
import {
  call,
  codexReferences,
  isEmbeddedApp,
  supportsCodexReferences,
} from "./api";
import { formatCodexContext, type CodexContext } from "./codex-context";
import { useLocale } from "./i18n";

export function CodexHandoff({
  projectId,
  canvasId,
  nodeIds,
  onClose,
  notify,
}: {
  projectId: string;
  canvasId: string;
  nodeIds: string[];
  onClose: () => void;
  notify: (message: string) => void;
}) {
  const { t } = useLocale();
  const dialog = useRef<HTMLDialogElement>(null);
  const preview = useRef<HTMLTextAreaElement>(null);
  const [context, setContext] = useState<CodexContext>();
  const [error, setError] = useState("");
  const [clipboardError, setClipboardError] = useState(false);
  const [busy, setBusy] = useState(false);
  const [copied, setCopied] = useState(false);
  const [expanded, setExpanded] = useState(false);
  const [attempt, setAttempt] = useState(0);
  const direct = supportsCodexReferences();
  useEffect(() => {
    dialog.current?.showModal();
  }, []);
  useEffect(() => {
    let active = true;
    setContext(undefined);
    setError("");
    setCopied(false);
    setClipboardError(false);
    call<CodexContext>("selection_context", { projectId, canvasId, nodeIds })
      .then((value) => {
        if (active) setContext(value);
      })
      .catch((error) => {
        if (active)
          setError(
            error instanceof Error
              ? error.message
              : t("codex.handoff.readError"),
          );
      });
    return () => {
      active = false;
    };
  }, [projectId, canvasId, nodeIds, attempt]);
  const text = context ? formatCodexContext(context) : "";
  const upstream =
    context?.inputSnapshot.items.filter(
      (item) => !item.nodeId || !nodeIds.includes(item.nodeId),
    ).length || 0;
  async function add() {
    if (!context || busy) return;
    setBusy(true);
    setError("");
    try {
      await codexReferences.add(context);
      notify(t("codex.handoff.addedToast"));
      onClose();
    } catch (error) {
      setError(
        error instanceof Error ? error.message : t("codex.handoff.addError"),
      );
    } finally {
      setBusy(false);
    }
  }
  async function copy() {
    if (!text || busy) return;
    setBusy(true);
    setClipboardError(false);
    try {
      await navigator.clipboard.writeText(text);
      setCopied(true);
      notify(t("codex.handoff.copiedToast"));
    } catch {
      setExpanded(true);
      setClipboardError(true);
    } finally {
      setBusy(false);
    }
  }
  useEffect(() => {
    if (clipboardError && expanded) {
      preview.current?.focus();
      preview.current?.select();
    }
  }, [clipboardError, expanded]);
  return (
    <dialog
      ref={dialog}
      className="codex-handoff"
      aria-label={t("codex.handoff.title")}
      onCancel={(event) => {
        if (busy) event.preventDefault();
        else onClose();
      }}
      onClick={(event) => {
        if (!busy && event.target === event.currentTarget) onClose();
      }}
    >
      <div className="modal-head">
        <h2>{t("codex.handoff.title")}</h2>
        <button
          className="icon-button"
          aria-label={t("common.close")}
          disabled={busy}
          onClick={onClose}
        >
          <X size={16} />
        </button>
      </div>
      <div className="handoff-body">
        <p className="handoff-description">{t("codex.handoff.description")}</p>
        {!direct && (
          <p className="handoff-description" role="status">
            {isEmbeddedApp()
              ? t("codex.handoff.unsupportedEmbedded")
              : t("codex.handoff.unsupportedBrowser")}
          </p>
        )}
        {!context && !error && (
          <div className="handoff-loading" role="status">
            <Loader2 size={16} className="spin" />
            {t("codex.handoff.loading")}
          </div>
        )}
        {error && (
          <div className="handoff-error" role="alert">
            <p>{error}</p>
            {!context && (
              <button
                className="button small"
                onClick={() => setAttempt((n) => n + 1)}
              >
                <RefreshCw size={13} />
                {t("codex.handoff.reload")}
              </button>
            )}
          </div>
        )}
        {context && (
          <>
            <div className="handoff-context">
              <div className="handoff-context-heading">
                <span>
                  {context.project.name} / {context.canvas.name}
                </span>
                <small>
                  {t("codex.handoff.selectedCount", {
                    count: context.selection.length,
                  })}
                  {upstream > 0
                    ? t("codex.handoff.upstreamCount", { count: upstream })
                    : ""}
                </small>
              </div>
              <div className="handoff-items">
                {context.selection.map((item) => {
                  const input = context.inputSnapshot.items.find(
                    (i) => i.nodeId === item.nodeId,
                  );
                  return (
                    <div className="handoff-item" key={item.nodeId}>
                      <FileText size={14} />
                      <span>{item.title}</span>
                      <small>
                        {input?.version
                          ? `v${input.version}`
                          : item.instanceId
                            ? t("common.workflow")
                            : t("common.note")}
                      </small>
                    </div>
                  );
                })}
              </div>
            </div>
            <details
              className="handoff-preview"
              open={expanded}
              onToggle={(event) => setExpanded(event.currentTarget.open)}
            >
              <summary>
                {t("codex.handoff.detailsSummary")}
                <span>
                  {t("codex.handoff.charCount", {
                    count: Array.from(text).length.toLocaleString(),
                  })}
                </span>
              </summary>
              <textarea
                ref={preview}
                aria-label={t("codex.handoff.detailsAria")}
                readOnly
                value={text}
                spellCheck={false}
              />
            </details>
          </>
        )}
        {clipboardError && (
          <p className="handoff-error" role="alert">
            {t("codex.handoff.clipboardError")}
          </p>
        )}
      </div>
      <div className="handoff-footer">
        <span role="status">
          {copied
            ? t("codex.handoff.statusCopied")
            : direct
              ? t("codex.handoff.statusDirect")
              : t("codex.handoff.statusCopy")}
        </span>
        <div className="handoff-buttons">
          <button
            className={`button ${direct ? "small" : "primary"}`}
            disabled={!context || busy}
            onClick={copy}
          >
            {copied ? <Check size={14} /> : <Copy size={14} />}
            {copied
              ? t("codex.handoff.copiedButton")
              : t("codex.handoff.copyButton")}
          </button>
          {direct && (
            <button
              className="button primary"
              disabled={!context || busy}
              onClick={add}
            >
              {busy ? (
                <Loader2 size={14} className="spin" />
              ) : (
                <Link2 size={14} />
              )}
              {t("codex.handoff.addButton")}
            </button>
          )}
        </div>
      </div>
    </dialog>
  );
}
