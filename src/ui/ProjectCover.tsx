import { useEffect, useRef, useState } from "react";
import { Check, Loader2, Upload, X } from "lucide-react";
import type {
  AssetRevision,
  Project,
  ProjectCover,
  ProjectSnapshot,
} from "../shared/types";
import { call, request } from "./api";
import { useLocale } from "./i18n";
import { ProjectCoverImage } from "./ProjectCoverImage";

export { ProjectCoverImage };

type Choice = ProjectCover & { name: string };

export function ProjectCoverModal({
  project,
  onClose,
  onSaved,
}: {
  project: Project;
  onClose: () => void;
  onSaved: () => Promise<void>;
}) {
  const { t } = useLocale();
  const dialogRef = useRef<HTMLDialogElement>(null);
  const fileRef = useRef<HTMLInputElement>(null);
  const [selected, setSelected] = useState<ProjectCover | null>(
    project.cover || null,
  );
  const [choices, setChoices] = useState<Choice[]>([]);
  const [loading, setLoading] = useState(true);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  useEffect(() => {
    dialogRef.current?.showModal();
    let active = true;
    request<ProjectSnapshot>(`/api/projects/${project.id}`)
      .then((snapshot) => {
        if (!active) return;
        setChoices(
          snapshot.assets
            .filter((asset) => !asset.archived)
            .flatMap((asset) => {
              const revision = asset.revisions.find(
                (r) => r.id === asset.latestRevisionId,
              );
              return (
                revision?.files.flatMap((file, fileIndex) =>
                  file.mime.startsWith("image/")
                    ? [
                        {
                          revisionId: revision.id,
                          fileIndex,
                          name: `${asset.name} · ${file.name}`,
                        },
                      ]
                    : [],
                ) || []
              );
            }),
        );
      })
      .catch((e) => {
        if (active) setError(e.message);
      })
      .finally(() => {
        if (active) setLoading(false);
      });
    return () => {
      active = false;
    };
  }, [project.id]);

  async function upload(file: File) {
    setError("");
    if (!/\.(png|jpe?g|webp|gif)$/i.test(file.name)) {
      setError(t("cover.invalidFormat"));
      return;
    }
    if (file.size > 200 * 1024 * 1024) {
      setError(t("cover.imageTooLarge"));
      return;
    }
    setBusy(true);
    try {
      // Check that the browser can render the image before adding it to resources.
      const previewUrl = URL.createObjectURL(file);
      try {
        const image = new Image();
        image.src = previewUrl;
        await image.decode();
      } finally {
        URL.revokeObjectURL(previewUrl);
      }
      const form = new FormData();
      form.append("files", file);
      const revision = await request<AssetRevision>(
        `/api/projects/${project.id}/import`,
        { method: "POST", body: form },
      );
      const choice = { revisionId: revision.id, fileIndex: 0, name: file.name };
      setChoices((items) => [...items, choice]);
      setSelected({ revisionId: choice.revisionId, fileIndex: 0 });
    } catch (e) {
      setError(
        e instanceof Error && e.name === "EncodingError"
          ? t("cover.decodeError")
          : (e as Error).message,
      );
    } finally {
      setBusy(false);
    }
  }

  async function save() {
    setBusy(true);
    setError("");
    try {
      await call("project_manage", {
        action: "update",
        projectId: project.id,
        cover: selected,
      });
      await onSaved();
      onClose();
    } catch (e) {
      setError((e as Error).message);
    } finally {
      setBusy(false);
    }
  }

  return (
    <dialog
      ref={dialogRef}
      className="cover-modal"
      aria-labelledby="cover-modal-title"
      onCancel={(event) => {
        event.preventDefault();
        if (!busy) onClose();
      }}
      onClick={(event) => {
        if (event.target === event.currentTarget && !busy) onClose();
      }}
    >
      <div className="modal-head">
        <h2 id="cover-modal-title">{t("cover.modalTitle")}</h2>
        <button
          className="icon-button"
          aria-label={t("common.close")}
          disabled={busy}
          onClick={onClose}
        >
          <X size={16} />
        </button>
      </div>
      <div className="modal-body">
        <p className="modal-description">
          {t("cover.modalDescription", { name: project.name })}
        </p>
        <div className="cover-preview">
          <ProjectCoverImage
            projectId={project.id}
            projectName={project.name}
            cover={selected}
            alt={t("cover.previewAlt")}
          />
        </div>
        <div className="cover-picker-heading">
          <h3>{t("cover.projectImages")}</h3>
          <button
            className="button small"
            disabled={busy || loading}
            onClick={() => fileRef.current?.click()}
          >
            {busy ? (
              <Loader2 size={14} className="spin" />
            ) : (
              <Upload size={14} />
            )}
            {t("cover.uploadImage")}
          </button>
        </div>
        <input
          ref={fileRef}
          className="hidden"
          type="file"
          aria-label={t("cover.uploadAria")}
          accept=".png,.jpg,.jpeg,.webp,.gif"
          onChange={(e) => {
            const file = e.target.files?.[0];
            e.target.value = "";
            if (file) void upload(file);
          }}
        />
        <p className="cover-help">{t("cover.help")}</p>
        {loading ? (
          <p className="cover-help" role="status">
            {t("cover.loadingImages")}
          </p>
        ) : choices.length ? (
          <div className="cover-image-grid">
            {choices.map((choice) => {
              const active =
                selected?.revisionId === choice.revisionId &&
                selected.fileIndex === choice.fileIndex;
              return (
                <button
                  key={`${choice.revisionId}/${choice.fileIndex}`}
                  className={`cover-choice${active ? " selected" : ""}`}
                  aria-label={choice.name}
                  aria-pressed={active}
                  title={choice.name}
                  disabled={busy}
                  onClick={() =>
                    setSelected({
                      revisionId: choice.revisionId,
                      fileIndex: choice.fileIndex,
                    })
                  }
                >
                  <div className="cover-choice-image">
                    <ProjectCoverImage
                      projectId={project.id}
                      projectName={project.name}
                      cover={choice}
                      alt={choice.name}
                    />
                  </div>
                  <span className="cover-choice-name">{choice.name}</span>
                  {active && (
                    <span className="cover-choice-check">
                      <Check size={12} />
                    </span>
                  )}
                </button>
              );
            })}
          </div>
        ) : (
          <div className="cover-empty">{t("cover.emptyImages")}</div>
        )}
        {error && (
          <p className="cover-error" role="alert">
            {error}
          </p>
        )}
        <div className="modal-footer">
          <button
            className="text-button cover-remove"
            disabled={!selected || busy}
            onClick={() => setSelected(null)}
          >
            {t("cover.remove")}
          </button>
          <button className="button small" disabled={busy} onClick={onClose}>
            {t("common.cancel")}
          </button>
          <button
            className="button small primary"
            disabled={busy || loading}
            onClick={() => void save()}
          >
            {busy && <Loader2 size={14} className="spin" />}
            {t("cover.save")}
          </button>
        </div>
      </div>
    </dialog>
  );
}
