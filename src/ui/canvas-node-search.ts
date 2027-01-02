import type {
  GenerationTask,
  StudioNode,
  WorkflowInstance,
} from "../shared/types";
import type { AssetLookupIndex } from "./canvas-nodes";
import { translate, type Locale, type TranslationKey } from "./i18n";

export interface CanvasNodeSearchContext {
  assetIndex: AssetLookupIndex;
  taskById: Map<string, GenerationTask>;
  instances: WorkflowInstance[];
  locale: Locale;
}

export interface CanvasNodeSearchEntry {
  nodeId: string;
  nodeType: StudioNode["type"];
  title: string;
  typeLabel: string;
  typeSearchValues: string[];
  assetName: string;
  assetTags: string[];
  instanceName: string;
  taskName: string;
  noteText: string;
  taskPrompt: string;
  defaultSnippet: string;
}

export interface CanvasNodeSearchResult {
  nodeId: string;
  nodeType: StudioNode["type"];
  title: string;
  typeLabel: string;
  snippet: string;
  score: number;
}

const NODE_TYPE_I18N_KEY: Record<StudioNode["type"], TranslationKey> = {
  asset: "canvasSearch.nodeType.asset",
  note: "canvasSearch.nodeType.note",
  workflow: "canvasSearch.nodeType.workflow",
  generation: "canvasSearch.nodeType.generation",
};

const MAX_SNIPPET_LENGTH = 84;

export function getCanvasNodeTypeLabel(
  nodeType: StudioNode["type"],
  locale: Locale,
): string {
  return translate(NODE_TYPE_I18N_KEY[nodeType], undefined, locale);
}

function collapseWhitespace(value: string): string {
  return value.replace(/\s+/g, " ").trim();
}

function truncateText(value: string, maxLength = MAX_SNIPPET_LENGTH): string {
  const clean = collapseWhitespace(value);
  if (clean.length <= maxLength) return clean;
  return `${clean.slice(0, maxLength - 1).trimEnd()}…`;
}

function buildExcerpt(
  raw: string,
  query: string,
  maxLength = MAX_SNIPPET_LENGTH,
): string {
  const clean = collapseWhitespace(raw);
  if (!clean) return "";
  if (clean.length <= maxLength) return clean;

  const lower = clean.toLowerCase();
  const q = query.trim().toLowerCase();
  const idx = q ? lower.indexOf(q) : -1;
  if (idx < 0 || idx + q.length <= maxLength - 1) {
    return `${clean.slice(0, maxLength - 1).trimEnd()}…`;
  }

  const start = Math.max(0, idx - Math.floor((maxLength - q.length) / 3));
  const end = Math.min(clean.length, start + maxLength - 2);
  const prefix = start > 0 ? "…" : "";
  const suffix = end < clean.length ? "…" : "";
  return `${prefix}${clean.slice(start, end).trim()}${suffix}`;
}

function isWordBoundary(text: string, index: number): boolean {
  if (index <= 0) return true;
  const prev = text[index - 1];
  return /[\s\-_/:.,()[\]{}]/.test(prev);
}

/**
 * Scores a single normalized query against a candidate field string.
 * Returns 0 when no match is found, or a positive score where higher is better:
 * exact > prefix > word-boundary substring > substring > subsequence fuzzy match.
 */
function scoreFieldMatch(rawField: string, normalizedQuery: string): number {
  const field = collapseWhitespace(rawField).toLowerCase();
  if (!field || !normalizedQuery) return 0;

  if (field === normalizedQuery) return 100;
  if (field.startsWith(normalizedQuery)) return 82;

  const substringIdx = field.indexOf(normalizedQuery);
  if (substringIdx !== -1) {
    const boundaryBonus = isWordBoundary(field, substringIdx) ? 16 : 0;
    const positionPenalty = Math.min(18, Math.floor(substringIdx / 4));
    return 56 + boundaryBonus - positionPenalty;
  }

  // Subsequence fuzzy match (e.g. "hcr" -> "hero character")
  if (normalizedQuery.length < 2) return 0;
  let qi = 0;
  let consecutive = 0;
  let maxConsecutive = 0;
  let boundaryHits = 0;
  let firstMatch = -1;
  let lastMatch = -1;

  for (let fi = 0; fi < field.length && qi < normalizedQuery.length; fi++) {
    if (field[fi] === normalizedQuery[qi]) {
      if (firstMatch === -1) firstMatch = fi;
      lastMatch = fi;
      consecutive += 1;
      if (consecutive > maxConsecutive) maxConsecutive = consecutive;
      if (isWordBoundary(field, fi)) boundaryHits += 1;
      qi += 1;
    } else {
      consecutive = 0;
    }
  }

  if (qi !== normalizedQuery.length) return 0;

  const span = lastMatch - firstMatch + 1;
  const density = normalizedQuery.length / Math.max(span, 1);
  // Reject scattered mid-word coincidences (e.g. "hero" in "cHaractER prOduction")
  if (
    !isWordBoundary(field, firstMatch) &&
    maxConsecutive < normalizedQuery.length - 1
  ) {
    return 0;
  }
  if (
    normalizedQuery.length >= 3 &&
    boundaryHits < 2 &&
    density < 0.5 &&
    maxConsecutive < Math.ceil(normalizedQuery.length * 0.6)
  ) {
    return 0;
  }

  return Math.max(
    8,
    Math.round(
      14 +
        density * 14 +
        Math.min(10, maxConsecutive * 2) +
        Math.min(10, boundaryHits * 3),
    ),
  );
}

interface WeightedField {
  tierWeight: number;
  text: string;
  snippetSource?: string;
}

function buildWeightedFields(entry: CanvasNodeSearchEntry): WeightedField[] {
  const fields: WeightedField[] = [
    { tierWeight: 400, text: entry.title },
    ...(entry.assetName
      ? [
          {
            tierWeight: 300,
            text: entry.assetName,
            snippetSource: entry.assetName,
          },
        ]
      : []),
    ...(entry.instanceName
      ? [
          {
            tierWeight: 300,
            text: entry.instanceName,
            snippetSource: entry.instanceName,
          },
        ]
      : []),
    ...(entry.taskName
      ? [
          {
            tierWeight: 300,
            text: entry.taskName,
            snippetSource: entry.taskName,
          },
        ]
      : []),
    ...entry.typeSearchValues.map((value) => ({
      tierWeight: 260,
      text: value,
    })),
    ...entry.assetTags.map((tag) => ({
      tierWeight: 250,
      text: tag,
      snippetSource: entry.assetTags.join(" · "),
    })),
    ...(entry.noteText
      ? [
          {
            tierWeight: 150,
            text: entry.noteText,
            snippetSource: entry.noteText,
          },
        ]
      : []),
    ...(entry.taskPrompt
      ? [
          {
            tierWeight: 150,
            text: entry.taskPrompt,
            snippetSource: entry.taskPrompt,
          },
        ]
      : []),
  ];
  return fields;
}

export function buildCanvasNodeSearchEntries(
  nodes: StudioNode[],
  ctx: CanvasNodeSearchContext,
): CanvasNodeSearchEntry[] {
  const instanceById = new Map<string, WorkflowInstance>();
  for (const instance of ctx.instances) {
    instanceById.set(instance.id, instance);
  }

  return nodes.map((node) => {
    const asset = node.data.assetId
      ? ctx.assetIndex.assetById.get(node.data.assetId)
      : undefined;
    const task = node.data.taskId
      ? ctx.taskById.get(node.data.taskId)
      : undefined;
    const instance = node.data.instanceId
      ? instanceById.get(node.data.instanceId)
      : undefined;

    const typeLabel = getCanvasNodeTypeLabel(node.type, ctx.locale);
    const enTypeLabel = getCanvasNodeTypeLabel(node.type, "en");
    const zhTypeLabel = getCanvasNodeTypeLabel(node.type, "zh-CN");

    const rawTitle = collapseWhitespace(node.data.title || "");
    const assetName = collapseWhitespace(asset?.name || "");
    const assetTags = (asset?.tags || [])
      .map((tag) => collapseWhitespace(tag))
      .filter(Boolean);
    const instanceName = collapseWhitespace(instance?.name || "");
    const taskName = collapseWhitespace(task?.name || "");
    const noteText = collapseWhitespace(node.data.text || "");
    const taskPrompt = collapseWhitespace(task?.prompt || "");

    const title =
      rawTitle || assetName || instanceName || taskName || typeLabel;

    let defaultSnippet = "";
    if (node.type === "asset") {
      if (assetName && assetName.toLowerCase() !== title.toLowerCase()) {
        defaultSnippet = truncateText(assetName);
      } else if (assetTags.length > 0) {
        defaultSnippet = truncateText(assetTags.join(" · "));
      }
    } else if (node.type === "note") {
      defaultSnippet = truncateText(noteText);
    } else if (node.type === "workflow") {
      if (instanceName && instanceName.toLowerCase() !== title.toLowerCase()) {
        defaultSnippet = truncateText(instanceName);
      }
    } else if (node.type === "generation") {
      if (taskPrompt) {
        defaultSnippet = truncateText(taskPrompt);
      } else if (taskName && taskName.toLowerCase() !== title.toLowerCase()) {
        defaultSnippet = truncateText(taskName);
      }
    }

    return {
      nodeId: node.id,
      nodeType: node.type,
      title,
      typeLabel,
      typeSearchValues: Array.from(
        new Set([node.type, enTypeLabel, zhTypeLabel]),
      ),
      assetName,
      assetTags,
      instanceName,
      taskName,
      noteText,
      taskPrompt,
      defaultSnippet,
    };
  });
}

function evaluateEntry(
  entry: CanvasNodeSearchEntry,
  normalizedQuery: string,
  tokens: string[],
): { score: number; snippet: string } | null {
  const fields = buildWeightedFields(entry);

  let bestDirectScore = 0;
  let bestDirectSnippetSource = "";

  for (const field of fields) {
    const matchScore = scoreFieldMatch(field.text, normalizedQuery);
    if (matchScore > 0) {
      const total = field.tierWeight + matchScore;
      if (total > bestDirectScore) {
        bestDirectScore = total;
        bestDirectSnippetSource = field.snippetSource || "";
      }
    }
  }

  if (bestDirectScore > 0) {
    const snippet = bestDirectSnippetSource
      ? buildExcerpt(bestDirectSnippetSource, normalizedQuery)
      : entry.defaultSnippet;
    return { score: bestDirectScore, snippet };
  }

  if (tokens.length <= 1) return null;

  // Multi-token fallback: every token must match at least one field
  let combinedScore = 0;
  let bestTokenSnippetSource = "";
  let bestTokenSnippetToken = "";
  let bestTokenSnippetScore = 0;

  for (const token of tokens) {
    let bestForToken = 0;
    let tokenSnippetSource = "";
    for (const field of fields) {
      const matchScore = scoreFieldMatch(field.text, token);
      if (matchScore > 0) {
        const weighted = field.tierWeight + matchScore;
        if (weighted > bestForToken) {
          bestForToken = weighted;
          tokenSnippetSource = field.snippetSource || "";
        }
      }
    }
    if (bestForToken === 0) return null;
    combinedScore += bestForToken;
    if (tokenSnippetSource && bestForToken > bestTokenSnippetScore) {
      bestTokenSnippetScore = bestForToken;
      bestTokenSnippetSource = tokenSnippetSource;
      bestTokenSnippetToken = token;
    }
  }

  const avgScore = Math.round(combinedScore / tokens.length) - 10;
  const snippet = bestTokenSnippetSource
    ? buildExcerpt(bestTokenSnippetSource, bestTokenSnippetToken)
    : entry.defaultSnippet;
  return { score: Math.max(1, avgScore), snippet };
}

export function searchCanvasNodes(
  nodes: StudioNode[],
  query: string,
  ctx: CanvasNodeSearchContext,
): CanvasNodeSearchResult[] {
  if (nodes.length === 0) return [];
  const entries = buildCanvasNodeSearchEntries(nodes, ctx);
  const normalizedQuery = collapseWhitespace(query).toLowerCase();

  if (!normalizedQuery) {
    return entries.map((entry) => ({
      nodeId: entry.nodeId,
      nodeType: entry.nodeType,
      title: entry.title,
      typeLabel: entry.typeLabel,
      snippet: entry.defaultSnippet,
      score: 0,
    }));
  }

  const tokens = normalizedQuery.split(" ").filter(Boolean);
  const results: Array<CanvasNodeSearchResult & { order: number }> = [];

  for (let i = 0; i < entries.length; i++) {
    const entry = entries[i];
    const evaluated = evaluateEntry(entry, normalizedQuery, tokens);
    if (!evaluated) continue;
    results.push({
      nodeId: entry.nodeId,
      nodeType: entry.nodeType,
      title: entry.title,
      typeLabel: entry.typeLabel,
      snippet: evaluated.snippet,
      score: evaluated.score,
      order: i,
    });
  }

  results.sort((a, b) => b.score - a.score || a.order - b.order);
  return results.map(({ order: _order, ...result }) => result);
}

export interface ShortcutTargetLike {
  tagName?: string;
  isContentEditable?: boolean;
  getAttribute?: (name: string) => string | null;
  closest?: (selector: string) => unknown;
}

export function isEditableShortcutTarget(
  target: ShortcutTargetLike | null | undefined,
): boolean {
  if (!target) return false;
  const tag = (target.tagName || "").toUpperCase();
  if (tag === "INPUT" || tag === "TEXTAREA" || tag === "SELECT") {
    return true;
  }
  if (target.isContentEditable) return true;
  const ce = target.getAttribute?.("contenteditable");
  if (ce === "" || ce === "true") return true;
  if (
    target.closest?.(
      'input, textarea, select, [contenteditable="true"], [contenteditable=""]',
    )
  ) {
    return true;
  }
  return false;
}
