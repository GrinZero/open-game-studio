import {
  studioVersion,
  studioBuildTimestamp,
  studioVersionMarker,
} from "../shared/version";
import { useState } from "react";
import { Loader2, RefreshCw } from "lucide-react";
import { reloadWorkbench } from "./api";
import { useLocale } from "./i18n";

export function VersionBadge() {
  const { t } = useLocale();
  const [reloading, setReloading] = useState(false);
  const [error, setError] = useState("");
  return (
    <>
      <button
        type="button"
        className="studio-version"
        aria-label={`${reloading ? t("version.reloading") : t("version.reload")} · ${studioVersionMarker}`}
        title={t("version.title", { marker: studioVersionMarker })}
        disabled={reloading}
        onClick={async () => {
          if (reloading) return;
          setReloading(true);
          setError("");
          try {
            await reloadWorkbench();
          } catch {
            setReloading(false);
            setError(t("version.reloadFailed"));
          }
        }}
      >
        {reloading ? (
          <Loader2 size={12} className="spin" />
        ) : (
          <RefreshCw size={12} />
        )}
        <span>v{studioVersion}</span>
        <span className="studio-version-build">-{studioBuildTimestamp}</span>
      </button>
      {error && (
        <div className="error-toast" role="alert">
          <span>{error}</span>
          <button
            className="button small"
            aria-label={t("version.dismissReloadNotice")}
            onClick={() => setError("")}
          >
            {t("common.close")}
          </button>
        </div>
      )}
    </>
  );
}
