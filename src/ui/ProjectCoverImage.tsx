import { useState, type CSSProperties } from "react";
import { Image as ImageIcon, Loader2 } from "lucide-react";
import type { ProjectCover } from "../shared/types";
import { useAssetFileUrl } from "./api";
import { useLocale } from "./i18n";

const coverPalettes = [
  { background: "#183d4b", accent: "#67d6cb", text: "#e5faf5" },
  { background: "#25395e", accent: "#85b7f5", text: "#edf4ff" },
  { background: "#41335d", accent: "#bda0ef", text: "#f5efff" },
  { background: "#563044", accent: "#f0a4ba", text: "#fff0f4" },
  { background: "#51402a", accent: "#eac17b", text: "#fff6e6" },
  { background: "#29463c", accent: "#98d3a9", text: "#effbf1" },
];

function ProjectNameCover({ name, alt }: { name: string; alt: string }) {
  const { t } = useLocale();
  const title = name.trim() || t("cover.untitledProject");
  const characters = Array.from(title);
  // Derive the palette from the name so it stays the same across views/reloads.
  let hash = 2166136261;
  for (const character of characters)
    hash = Math.imul(hash ^ character.codePointAt(0)!, 16777619);
  const palette = coverPalettes[(hash >>> 0) % coverPalettes.length];
  const style = {
    "--cover-background": palette.background,
    "--cover-accent": palette.accent,
    "--cover-text": palette.text,
    "--cover-title-size": characters.length > 18 ? "6cqw" : "9cqw",
  } as CSSProperties;
  return (
    <span
      className="project-name-cover"
      style={style}
      role="img"
      aria-label={alt}
    >
      <span className="project-name-cover-initials" aria-hidden="true">
        {characters.slice(0, 2).join("")}
      </span>
      <span
        className="project-name-cover-title"
        aria-hidden="true"
        title={title}
      >
        {title}
      </span>
    </span>
  );
}

export function ProjectCoverImage({
  projectId,
  projectName,
  cover,
  alt,
}: {
  projectId: string;
  projectName: string;
  cover?: ProjectCover | null;
  alt: string;
}) {
  const { t } = useLocale();
  const { url, error } = useAssetFileUrl(
    projectId,
    cover?.revisionId,
    cover?.fileIndex,
  );
  const [failedUrl, setFailedUrl] = useState<string>();
  if (!cover) return <ProjectNameCover name={projectName} alt={alt} />;
  if (cover && url && !error && failedUrl !== url)
    return <img src={url} alt={alt} onError={() => setFailedUrl(url)} />;
  return (
    <span className="project-cover-placeholder">
      {cover && !error && !url ? (
        <Loader2 size={22} className="spin" />
      ) : (
        <ImageIcon size={28} strokeWidth={1.3} />
      )}
      <span>
        {error || (url && failedUrl === url)
          ? t("cover.unreadable")
          : t("cover.loading")}
      </span>
    </span>
  );
}
