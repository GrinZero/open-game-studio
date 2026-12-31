import { Loader2 } from "lucide-react";

export function WorkbenchLoadingFallback({
  label = "正在加载工作台模块…",
}: {
  label?: string;
}) {
  return (
    <div className="workbench-lazy-fallback" role="status" aria-live="polite">
      <Loader2 className="spin" size={20} />
      <span>{label}</span>
    </div>
  );
}
