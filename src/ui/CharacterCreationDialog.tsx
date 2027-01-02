import { useState } from "react";
import { createPortal } from "react-dom";
import { Check, Image as ImageIcon, Link2, Search } from "lucide-react";
import type { Asset, ProjectSnapshot, WorkflowRun } from "../shared/types";
import type { MultiviewSlotKey } from "../shared/character-dag";
import { ResourceDialog } from "./ResourceComposer";
import {
  supportsCodexMessages,
  sendCodexMessage,
  request,
  useAssetFileUrl,
} from "./api";
import { formatCodexContext, type CodexContext } from "./codex-context";
import { characterCodexContext } from "./character-workflow-guidance";
import {
  characterProductionPrompt,
  characterSessionInput,
} from "../shared/codex-collaboration";
import { useLocale } from "./i18n";

function ImagePreview({
  projectId,
  revisionId,
  name,
}: {
  projectId: string;
  revisionId?: string;
  name: string;
}) {
  const { t } = useLocale();
  const { url, error } = useAssetFileUrl(projectId, revisionId, 0);
  return (
    <div className="character-library-image">
      {url && !error ? (
        <img src={url} alt={name} loading="lazy" />
      ) : (
        <ImageIcon size={22} aria-label={error || t("charDialog.imageLoading")} />
      )}
    </div>
  );
}

export function CharacterCodexActions({
  context,
  notify,
  actionContainer,
}: {
  context: CodexContext;
  actionContainer?: HTMLElement | null;
  notify: (message: string) => void;
}) {
  const { t } = useLocale();
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  const [result, setResult] = useState("");
  const direct = supportsCodexMessages();
  const text = formatCodexContext(context);
  async function start(mode: "current" | "new") {
    setBusy(true);
    setError("");
    setResult("");
    try {
      if (mode === "current") {
        await sendCodexMessage(characterProductionPrompt(context));
        const message = t("charDialog.sentCurrentToast");
        setResult(message);
        notify(message);
      } else {
        await request(
          `/api/projects/${context.project.id}/character-workflow/open-codex-session`,
          {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify(characterSessionInput(context)),
          },
        );
        const message = t("charDialog.openedNewToast");
        setResult(message);
        notify(message);
      }
    } catch (error) {
      setError(
        error instanceof Error ? error.message : t("charDialog.connectError"),
      );
    } finally {
      setBusy(false);
    }
  }
  const buttons = (
    <div className="character-dialog-buttons">
      {direct && (
        <button
          className="button primary"
          disabled={busy}
          onClick={() => start("current")}
        >
          <Link2 size={15} />
          {t("charDialog.sendCurrentButton")}
        </button>
      )}
      <button
        className={`button ${direct ? "" : "primary"}`}
        disabled={busy}
        onClick={() => start("new")}
      >
        <Link2 size={15} />
        {t("charDialog.openSessionButton")}
      </button>
    </div>
  );
  return (
    <div className="character-codex-actions">
      <p className="panel-hint">
        {direct ? t("charDialog.hintDirect") : t("charDialog.hintStandalone")}
      </p>
      {actionContainer ? createPortal(buttons, actionContainer) : buttons}
      {result && (
        <p role="status" className="character-dialog-success">
          <Check size={15} />
          {result}
        </p>
      )}
      {error && (
        <p role="alert" className="resource-error">
          {error}
        </p>
      )}
      <details className="character-context-preview">
        <summary>{t("charDialog.viewContextSummary")}</summary>
        <textarea
          aria-label={t("charDialog.contextDetailsAria")}
          readOnly
          value={text}
        />
      </details>
    </div>
  );
}

export function CharacterTaskDialog({
  snapshot,
  run,
  nodeKey,
  slotKey,
  onClose,
  notify,
  initialPrompt = "",
}: {
  snapshot: ProjectSnapshot;
  run: WorkflowRun;
  nodeKey: string;
  slotKey?: MultiviewSlotKey;
  initialPrompt?: string;
  onClose: () => void;
  notify: (message: string) => void;
}) {
  const { t } = useLocale();
  const [prompt, setPrompt] = useState(initialPrompt);
  const [actionContainer, setActionContainer] = useState<HTMLDivElement | null>(
    null,
  );
  const context = characterCodexContext(snapshot, run, nodeKey, {
    slotKey,
    prompt,
  });
  return (
    <ResourceDialog
      title={t("charDialog.taskTitle", { title: context.characterTarget!.title })}
      onClose={onClose}
      wide
    >
      <div className="modal-body character-task-dialog">
        <p>
          {t("charDialog.taskDestination", {
            character: run.dagState?.characterName ?? "",
            title: context.characterTarget!.title,
          })}
        </p>
        <p className="panel-hint">
          {run.dag?.find((item) => item.key === nodeKey)?.description}
        </p>
        <div className="character-input-summary">
          <strong>{t("charDialog.inputsHeading")}</strong>
          {context.inputSnapshot.items.length ? (
            context.inputSnapshot.items.map((item) => (
              <span key={item.revisionId}>
                {item.title} · v{item.version}
              </span>
            ))
          ) : (
            <span>{t("charDialog.noInputs")}</span>
          )}
        </div>
        <label className="field">
          {t("charDialog.extraBriefLabel")}
          <textarea
            aria-label={t("charDialog.extraBriefLabel")}
            rows={3}
            value={prompt}
            placeholder={t("charDialog.extraBriefPlaceholder")}
            onChange={(event) => setPrompt(event.target.value)}
          />
        </label>
        <CharacterCodexActions
          context={context}
          notify={notify}
          actionContainer={actionContainer}
        />
        <p className="panel-hint">{t("charDialog.autoSyncHint")}</p>
      </div>
      <div className="modal-footer">
        <button className="button" onClick={onClose}>
          {t("charDialog.backToWorkbench")}
        </button>
        <div ref={setActionContainer} />
      </div>
    </ResourceDialog>
  );
}

export function CharacterSourceDialog({
  snapshot,
  run,
  selectedRevisionId,
  onSelect,
  onUpload,
  onAdopt,
  onClose,
  busy,
  error,
  notify,
}: {
  snapshot: ProjectSnapshot;
  run: WorkflowRun;
  selectedRevisionId: string;
  onSelect: (id: string) => void;
  onUpload: (file: File) => Promise<void>;
  onAdopt: () => Promise<void>;
  onClose: () => void;
  busy: boolean;
  error: string;
  notify: (message: string) => void;
}) {
  const { t } = useLocale();
  const [tab, setTab] = useState<"existing" | "codex">("existing");
  const [actionContainer, setActionContainer] = useState<HTMLDivElement | null>(
    null,
  );
  const [query, setQuery] = useState("");
  const [limit, setLimit] = useState(24);
  const [references, setReferences] = useState<string[]>([]);
  const [prompt, setPrompt] = useState(() => t("charDialog.defaultPrompt"));
  const assets = snapshot.assets.filter(
    (asset) => !asset.archived && asset.kind === "image",
  );
  const filtered = assets.filter((asset) =>
    `${asset.name} ${asset.tags.join(" ")}`
      .toLowerCase()
      .includes(query.toLowerCase()),
  );
  const selectedAsset = assets.find((asset) =>
    asset.revisions.some((revision) => revision.id === selectedRevisionId),
  );
  const generationContext = characterCodexContext(
    snapshot,
    run,
    "source_illustration",
    { slotKey: "original", referenceRevisionIds: references, prompt },
  );
  function choose(asset: Asset) {
    if (tab === "existing") onSelect(asset.latestRevisionId);
    else
      setReferences((current) =>
        current.includes(asset.latestRevisionId)
          ? current.filter((id) => id !== asset.latestRevisionId)
          : [...current, asset.latestRevisionId],
      );
  }
  return (
    <ResourceDialog
      title={t("charDialog.replaceSourceTitle")}
      dismissible={!busy}
      onClose={onClose}
      wide
    >
      <div className="modal-body character-source-dialog">
        <p>
          {t("charDialog.replaceSourceIntro", {
            character: run.dagState?.characterName ?? "",
          })}
        </p>
        <div
          className="character-source-tabs"
          role="tablist"
          aria-label={t("charDialog.sourceTabsAria")}
        >
          <button
            role="tab"
            aria-selected={tab === "existing"}
            onClick={() => setTab("existing")}
          >
            {t("charDialog.tabExisting")}
          </button>
          <button
            role="tab"
            aria-selected={tab === "codex"}
            onClick={() => setTab("codex")}
          >
            {t("charDialog.tabCodex")}
          </button>
        </div>
        {tab === "codex" && (
          <div className="character-generate-brief">
            <label className="field">
              {t("charDialog.promptLabel")}
              <textarea
                aria-label={t("charDialog.promptAria")}
                rows={3}
                value={prompt}
                onChange={(event) => setPrompt(event.target.value)}
              />
            </label>
            <strong>{t("charDialog.referencesHeading")}</strong>
            <p className="panel-hint">
              {references.length
                ? t("charDialog.referencesSelected", {
                    count: references.length,
                  })
                : t("charDialog.referencesEmpty")}
            </p>
            {!!references.length && (
              <button
                className="button small"
                onClick={() => setReferences([])}
              >
                {t("charDialog.clearReferences")}
              </button>
            )}
          </div>
        )}
        <label className="character-library-search">
          <Search size={16} />
          <input
            aria-label={t("charDialog.searchExistingAria")}
            placeholder={t("charDialog.searchPlaceholder")}
            value={query}
            onChange={(event) => {
              setQuery(event.target.value);
              setLimit(24);
            }}
          />
        </label>
        <div
          className="character-image-library"
          aria-label={
            tab === "existing"
              ? t("charDialog.libraryExistingAria")
              : t("charDialog.libraryReferenceAria")
          }
        >
          {filtered.slice(0, limit).map((asset) => {
            const selected =
              tab === "existing"
                ? selectedAsset?.id === asset.id
                : references.includes(asset.latestRevisionId);
            return (
              <button
                key={asset.id}
                type="button"
                className={`character-image-option ${selected ? "selected" : ""}`}
                aria-label={
                  tab === "existing"
                    ? t("charDialog.optionUseAria", { name: asset.name })
                    : t("charDialog.optionRefAria", { name: asset.name })
                }
                aria-pressed={selected}
                disabled={busy}
                onClick={() => choose(asset)}
              >
                <ImagePreview
                  projectId={snapshot.project.id}
                  revisionId={asset.latestRevisionId}
                  name={asset.name}
                />
                <span>{asset.name}</span>
                <small>
                  {selected
                    ? t("charDialog.selectedBadge")
                    : `v${asset.revisions.find((rev) => rev.id === asset.latestRevisionId)?.number || 1}`}
                </small>
              </button>
            );
          })}
        </div>
        {!filtered.length && (
          <p className="panel-hint">
            {query
              ? t("charDialog.emptySearch")
              : t("charDialog.emptyLibrary")}
          </p>
        )}
        {filtered.length > limit && (
          <button
            className="button small"
            onClick={() => setLimit((value) => value + 24)}
          >
            {t("charDialog.showMore", { count: filtered.length - limit })}
          </button>
        )}
        {tab === "existing" ? (
          <div className="character-source-selection">
            <div>
              <label className="field">
                {t("charDialog.uploadLabel")}
                <input
                  aria-label={t("charDialog.uploadLabel")}
                  type="file"
                  accept="image/png,image/jpeg,image/webp"
                  disabled={busy}
                  onChange={(event) => {
                    const file = event.target.files?.[0];
                    event.target.value = "";
                    if (file) void onUpload(file);
                  }}
                />
              </label>
              {selectedAsset && (
                <label className="field">
                  {t("charDialog.revisionLabel")}
                  <select
                    aria-label={t("charDialog.revisionAria")}
                    value={selectedRevisionId}
                    disabled={busy}
                    onChange={(event) => onSelect(event.target.value)}
                  >
                    {selectedAsset.revisions.map((revision) => (
                      <option key={revision.id} value={revision.id}>
                        {selectedAsset.name} · v{revision.number}
                      </option>
                    ))}
                  </select>
                </label>
              )}
              <p className="panel-hint">{t("charDialog.replaceHint")}</p>
            </div>
            {selectedAsset && (
              <ImagePreview
                projectId={snapshot.project.id}
                revisionId={selectedRevisionId}
                name={t("charDialog.selectedPreviewAlt")}
              />
            )}
          </div>
        ) : (
          <CharacterCodexActions
            context={generationContext}
            notify={notify}
            actionContainer={actionContainer}
          />
        )}
        {error && (
          <p role="alert" className="resource-error">
            {error}
          </p>
        )}
      </div>
      <div className="modal-footer">
        <button className="button" disabled={busy} onClick={onClose}>
          {t("common.cancel")}
        </button>
        {tab === "existing" && (
          <button
            className="button primary"
            disabled={
              busy ||
              !selectedRevisionId ||
              selectedRevisionId === run.dagState?.views.original.revisionId
            }
            onClick={onAdopt}
          >
            {t("charDialog.adoptButton")}
          </button>
        )}
        <div ref={setActionContainer} />
      </div>
    </ResourceDialog>
  );
}
