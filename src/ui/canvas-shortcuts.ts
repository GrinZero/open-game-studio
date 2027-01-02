export type CanvasShortcutAction =
  | "undo"
  | "redo"
  | "copy"
  | "paste"
  | "duplicate"
  | "select-all"
  | "tool-select"
  | "tool-pan"
  | "fit-view"
  | "pan-hold";

export type CanvasTool = "select" | "pan";

export interface SpacePanState {
  tool: CanvasTool;
  temporaryPan: boolean;
}

export interface ShortcutTargetLike {
  tagName?: string;
  nodeType?: number;
  parentElement?: ShortcutTargetLike | null;
  isContentEditable?: boolean;
  getAttribute?: (name: string) => string | null;
  closest?: (selector: string) => unknown;
}

export interface ShortcutEventLike {
  key: string;
  code?: string;
  ctrlKey?: boolean;
  metaKey?: boolean;
  shiftKey?: boolean;
  altKey?: boolean;
  isComposing?: boolean;
  keyCode?: number;
  repeat?: boolean;
  target?: unknown;
}

export interface CanvasShortcutOptions {
  isMac?: boolean;
  platform?: string;
}

export interface CanvasShortcutHints {
  undo: string;
  redo: string;
  copy: string;
  paste: string;
  duplicate: string;
  selectAll: string;
  toolSelect: string;
  toolPan: string;
  fitView: string;
  panHold: string;
}

const EDITABLE_TAGS = new Set(["INPUT", "TEXTAREA", "SELECT"]);
const BLOCKED_ANCESTOR_SELECTOR =
  'input, textarea, select, [contenteditable=""], [contenteditable="true"], [contenteditable="plaintext-only"], [role="dialog"], dialog';

export function isMacPlatform(platform?: string): boolean {
  const source =
    platform ??
    (typeof navigator !== "undefined"
      ? navigator.platform || navigator.userAgent || ""
      : "");
  return /mac|iphone|ipad|ipod/i.test(source);
}

function asElementLike(target: unknown): ShortcutTargetLike | null {
  if (!target || typeof target !== "object") return null;
  const candidate = target as ShortcutTargetLike;
  if (candidate.nodeType === 3 && candidate.parentElement) {
    return candidate.parentElement;
  }
  return candidate;
}

export function isShortcutTargetBlocked(target: unknown): boolean {
  const element = asElementLike(target);
  if (!element) return false;

  const tag = element.tagName?.toUpperCase();
  if (tag && (EDITABLE_TAGS.has(tag) || tag === "DIALOG")) return true;

  if (element.isContentEditable) return true;

  const contentEditableAttr = element.getAttribute?.("contenteditable");
  if (
    contentEditableAttr === "" ||
    contentEditableAttr === "true" ||
    contentEditableAttr === "plaintext-only"
  ) {
    return true;
  }

  if (element.getAttribute?.("role") === "dialog") return true;

  if (
    typeof element.closest === "function" &&
    element.closest(BLOCKED_ANCESTOR_SELECTOR)
  ) {
    return true;
  }

  return false;
}

export function isSpaceKeyEvent(
  event: Pick<ShortcutEventLike, "key" | "code">,
): boolean {
  return event.code === "Space" || event.key === " " || event.key === "Spacebar";
}

export function resolveCanvasShortcut(
  event: ShortcutEventLike,
  options?: CanvasShortcutOptions,
): CanvasShortcutAction | null {
  if (
    event.isComposing ||
    event.keyCode === 229 ||
    event.key === "Process"
  ) {
    return null;
  }

  if (isShortcutTargetBlocked(event.target)) {
    return null;
  }

  if (event.altKey) {
    return null;
  }

  const isMac = options?.isMac ?? isMacPlatform(options?.platform);
  const ctrl = Boolean(event.ctrlKey);
  const meta = Boolean(event.metaKey);
  const shift = Boolean(event.shiftKey);
  const primaryMod = isMac ? meta && !ctrl : ctrl && !meta;
  const noModifiers = !ctrl && !meta && !shift;
  const key = event.key.toLowerCase();

  if (primaryMod) {
    if (key === "z") {
      return shift ? "redo" : "undo";
    }
    if (!shift) {
      if (key === "y") return "redo";
      if (key === "c") return "copy";
      if (key === "v") return "paste";
      if (key === "d") return "duplicate";
      if (key === "a") return "select-all";
    }
    return null;
  }

  if (!noModifiers) {
    return null;
  }

  if (key === "v") return "tool-select";
  if (key === "h") return "tool-pan";
  if (event.key === ".") return "fit-view";
  if (isSpaceKeyEvent(event)) return "pan-hold";

  return null;
}

export function beginTemporarySpacePan(state: SpacePanState): SpacePanState {
  if (state.temporaryPan) return state;
  return { ...state, temporaryPan: true };
}

export function endTemporarySpacePan(state: SpacePanState): SpacePanState {
  if (!state.temporaryPan) return state;
  return { ...state, temporaryPan: false };
}

export function isPanningActive(state: SpacePanState): boolean {
  return state.tool === "pan" || state.temporaryPan;
}

export function getCanvasShortcutHints(
  isMac = isMacPlatform(),
): CanvasShortcutHints {
  if (isMac) {
    return {
      undo: "⌘Z",
      redo: "⇧⌘Z",
      copy: "⌘C",
      paste: "⌘V",
      duplicate: "⌘D",
      selectAll: "⌘A",
      toolSelect: "V",
      toolPan: "H",
      fitView: ".",
      panHold: "Space",
    };
  }
  return {
    undo: "Ctrl+Z",
    redo: "Ctrl+Shift+Z",
    copy: "Ctrl+C",
    paste: "Ctrl+V",
    duplicate: "Ctrl+D",
    selectAll: "Ctrl+A",
    toolSelect: "V",
    toolPan: "H",
    fitView: ".",
    panHold: "Space",
  };
}
