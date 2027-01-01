import { useState, type ReactNode } from "react";
import { ChevronDown, ChevronRight, Folder } from "lucide-react";
import type { Asset } from "../shared/types";
import {
  assetCategories,
  assetCategory,
  assetCategoryTags,
  explicitAssetCategory,
  inferAssetCategory,
  type AssetCategory,
} from "../shared/asset-categories";
import { getAssetCategoryLabel, useLocale } from "./i18n";

export function AssetGroups({
  assets,
  projectId,
  searching,
  renderAsset,
}: {
  assets: Asset[];
  projectId: string;
  searching: boolean;
  renderAsset: (asset: Asset) => ReactNode;
}) {
  const { locale, t } = useLocale();
  const storageKey = `studio:asset-groups:${projectId}`;
  const [expanded, setExpanded] = useState<AssetCategory[]>(() => {
    try {
      const saved = JSON.parse(localStorage.getItem(storageKey) || "[]");
      return Array.isArray(saved)
        ? assetCategories.filter((c) => saved.includes(c))
        : [];
    } catch {
      return [];
    }
  });
  const groups = assetCategories
    .map((category) => ({
      category,
      assets: assets.filter((asset) => assetCategory(asset) === category),
    }))
    .filter((group) => group.assets.length);
  const allExpanded = groups.every((group) =>
    expanded.includes(group.category),
  );
  function update(next: AssetCategory[]) {
    setExpanded(next);
    try {
      localStorage.setItem(storageKey, JSON.stringify(next));
    } catch {}
  }
  return (
    <>
      {!!groups.length && (
        <div className="dock-group-toolbar">
          <span>{t("category.groupByUsage")}</span>
          {!searching && (
            <button
              onClick={() =>
                update(allExpanded ? [] : groups.map((group) => group.category))
              }
            >
              {allExpanded
                ? t("category.collapseAll")
                : t("category.expandAll")}
            </button>
          )}
        </div>
      )}
      <div className="dock-assets">
        {groups.map((group) => {
          const open = searching || expanded.includes(group.category);
          const id = `asset-group-${projectId}-${assetCategories.indexOf(group.category)}`;
          const label = getAssetCategoryLabel(group.category, locale);
          return (
            <section className="dock-group" key={group.category}>
              <button
                className="dock-group-title"
                aria-expanded={open}
                aria-controls={id}
                aria-label={t("category.groupAria", {
                  category: label,
                  count: group.assets.length,
                })}
                onClick={() => {
                  if (searching) return;
                  update(
                    open
                      ? expanded.filter((c) => c !== group.category)
                      : [...expanded, group.category],
                  );
                }}
              >
                {open ? <ChevronDown size={13} /> : <ChevronRight size={13} />}
                <Folder size={14} />
                <strong>{label}</strong>
                <span>{group.assets.length}</span>
              </button>
              <div id={id} className="dock-group-items" hidden={!open}>
                {open && group.assets.map(renderAsset)}
              </div>
            </section>
          );
        })}
        {!assets.length && (
          <p className="dock-empty">
            {searching ? t("category.emptySearch") : t("category.emptyList")}
          </p>
        )}
      </div>
    </>
  );
}

export function AssetCategoryEditor({
  asset,
  projectId,
  mutate,
  notify,
}: {
  asset: Asset;
  projectId: string;
  mutate: (name: string, args: unknown) => Promise<any>;
  notify: (message: string) => void;
}) {
  const { locale, t } = useLocale();
  const [busy, setBusy] = useState(false);
  return (
    <label className="asset-category-editor">
      <span>{t("category.usageLabel")}</span>
      <select
        aria-label={t("category.usageLabel")}
        value={explicitAssetCategory(asset) ?? "auto"}
        disabled={busy}
        onChange={async (event) => {
          const category =
            event.target.value === "auto"
              ? undefined
              : (event.target.value as AssetCategory);
          setBusy(true);
          try {
            const result = await mutate("asset_manage", {
              projectId,
              assetId: asset.id,
              expectedRevision: asset.revision,
              tags: assetCategoryTags(asset, category),
            });
            if (result)
              notify(
                category
                  ? t("category.assignedToast", {
                      category: getAssetCategoryLabel(category, locale),
                    })
                  : t("category.restoredAutoToast"),
              );
          } catch (error) {
            notify(
              error instanceof Error
                ? error.message
                : t("category.saveFailed"),
            );
          } finally {
            setBusy(false);
          }
        }}
      >
        <option value="auto">
          {t("category.autoOption", {
            category: getAssetCategoryLabel(inferAssetCategory(asset), locale),
          })}
        </option>
        {assetCategories.map((category) => (
          <option key={category} value={category}>
            {getAssetCategoryLabel(category, locale)}
          </option>
        ))}
      </select>
    </label>
  );
}
