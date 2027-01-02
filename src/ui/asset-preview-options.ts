import type { AssetKind, AssetRevision } from "../shared/types";
import { translate, type Locale } from "./i18n";

export interface PreviewOption {
  kind: AssetKind;
  index: number;
  label: string;
}

// Resource bundles can contain playable media even when classified as images
// or models. Select the actual file rather than assuming file zero is playable.
export function assetPreviewOptions(
  kind: AssetKind,
  revision: AssetRevision,
  locale?: Locale,
): PreviewOption[] {
  const options: PreviewOption[] = [];
  const add = (
    kind: AssetKind,
    label: string,
    matches: (mime: string) => boolean,
  ) => {
    const index = revision.files.findIndex((file) => matches(file.mime));
    if (index >= 0) options.push({ kind, label, index });
  };
  if (kind === "model")
    add(
      "model",
      translate("kind.model", undefined, locale),
      (mime) => mime === "model/gltf-binary",
    );
  if (kind === "document")
    add(
      "document",
      translate("kind.document", undefined, locale),
      (mime) => mime === "text/plain",
    );
  add("video", translate("kind.video", undefined, locale), (mime) =>
    mime.startsWith("video/"),
  );
  if (kind === "audio")
    add("audio", translate("kind.audio", undefined, locale), (mime) =>
      mime.startsWith("audio/"),
    );
  add("image", translate("kind.image", undefined, locale), (mime) =>
    mime.startsWith("image/"),
  );
  return options;
}
