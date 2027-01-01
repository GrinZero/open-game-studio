import { Loader2 } from "lucide-react";
import { useLocale } from "./i18n";

export function WorkbenchLoadingFallback({ label }: { label?: string }) {
  const { t } = useLocale();
  return (
    <div className="workbench-lazy-fallback" role="status" aria-live="polite">
      <Loader2 className="spin" size={20} />
      <span>{label ?? t("fallback.loadingModule")}</span>
    </div>
  );
}
