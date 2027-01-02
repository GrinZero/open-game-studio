import { test } from "node:test";
import assert from "node:assert/strict";
import {
  beginTemporarySpacePan,
  endTemporarySpacePan,
  getCanvasShortcutHints,
  isMacPlatform,
  isPanningActive,
  isShortcutTargetBlocked,
  isSpaceKeyEvent,
  resolveCanvasShortcut,
  type SpacePanState,
} from "../src/ui/canvas-shortcuts";

test("Windows 与 Linux 平台解析 Ctrl 修饰键快捷键并忽略 Meta", () => {
  for (const platform of ["Win32", "Linux x86_64"]) {
    assert.equal(isMacPlatform(platform), false);
    assert.equal(
      resolveCanvasShortcut({ key: "z", ctrlKey: true }, { platform }),
      "undo",
    );
    assert.equal(
      resolveCanvasShortcut(
        { key: "Z", ctrlKey: true, shiftKey: true },
        { platform },
      ),
      "redo",
    );
    assert.equal(
      resolveCanvasShortcut({ key: "y", ctrlKey: true }, { platform }),
      "redo",
    );
    assert.equal(
      resolveCanvasShortcut({ key: "c", ctrlKey: true }, { platform }),
      "copy",
    );
    assert.equal(
      resolveCanvasShortcut({ key: "v", ctrlKey: true }, { platform }),
      "paste",
    );
    assert.equal(
      resolveCanvasShortcut({ key: "d", ctrlKey: true }, { platform }),
      "duplicate",
    );
    assert.equal(
      resolveCanvasShortcut({ key: "a", ctrlKey: true }, { platform }),
      "select-all",
    );
    // Meta alone should not trigger primary shortcuts on Windows/Linux
    assert.equal(
      resolveCanvasShortcut({ key: "z", metaKey: true }, { platform }),
      null,
    );
    // Alt combinations should not trigger canvas shortcuts
    assert.equal(
      resolveCanvasShortcut(
        { key: "z", ctrlKey: true, altKey: true },
        { platform },
      ),
      null,
    );
  }
});

test("macOS 平台解析 Cmd 修饰键快捷键并忽略 Ctrl", () => {
  const options = { platform: "MacIntel" };
  assert.equal(isMacPlatform("MacIntel"), true);
  assert.equal(resolveCanvasShortcut({ key: "z", metaKey: true }, options), "undo");
  assert.equal(
    resolveCanvasShortcut({ key: "Z", metaKey: true, shiftKey: true }, options),
    "redo",
  );
  assert.equal(resolveCanvasShortcut({ key: "y", metaKey: true }, options), "redo");
  assert.equal(resolveCanvasShortcut({ key: "c", metaKey: true }, options), "copy");
  assert.equal(resolveCanvasShortcut({ key: "v", metaKey: true }, options), "paste");
  assert.equal(
    resolveCanvasShortcut({ key: "d", metaKey: true }, options),
    "duplicate",
  );
  assert.equal(
    resolveCanvasShortcut({ key: "a", metaKey: true }, options),
    "select-all",
  );
  // Ctrl alone should not trigger primary shortcuts on macOS
  assert.equal(resolveCanvasShortcut({ key: "z", ctrlKey: true }, options), null);
  assert.equal(resolveCanvasShortcut({ key: "c", ctrlKey: true }, options), null);
});

test("单键工具切换、适应画布与 Space 临时平移", () => {
  assert.equal(resolveCanvasShortcut({ key: "v" }), "tool-select");
  assert.equal(resolveCanvasShortcut({ key: "V" }), "tool-select");
  assert.equal(resolveCanvasShortcut({ key: "h" }), "tool-pan");
  assert.equal(resolveCanvasShortcut({ key: "H" }), "tool-pan");
  assert.equal(resolveCanvasShortcut({ key: "." }), "fit-view");
  assert.equal(resolveCanvasShortcut({ key: " ", code: "Space" }), "pan-hold");
  assert.equal(isSpaceKeyEvent({ key: " ", code: "Space" }), true);
  assert.equal(isSpaceKeyEvent({ key: "a", code: "KeyA" }), false);

  // Single keys with Shift or Alt should not trigger
  assert.equal(resolveCanvasShortcut({ key: "V", shiftKey: true }), null);
  assert.equal(resolveCanvasShortcut({ key: "h", altKey: true }), null);
  assert.equal(resolveCanvasShortcut({ key: ".", shiftKey: true }), null);
  assert.equal(resolveCanvasShortcut({ key: " ", shiftKey: true }), null);
});

test("Space 临时平移按住与松开/失焦恢复原工具状态", () => {
  const selectState: SpacePanState = { tool: "select", temporaryPan: false };
  assert.equal(isPanningActive(selectState), false);

  const held = beginTemporarySpacePan(selectState);
  assert.equal(isPanningActive(held), true);
  assert.equal(held.tool, "select");

  // Releasing Space or window blur restores select mode
  const released = endTemporarySpacePan(held);
  assert.equal(isPanningActive(released), false);
  assert.equal(released.tool, "select");

  // When already in pan mode, releasing Space keeps pan mode active
  const panState: SpacePanState = { tool: "pan", temporaryPan: false };
  const heldFromPan = beginTemporarySpacePan(panState);
  assert.equal(isPanningActive(heldFromPan), true);
  const releasedFromPan = endTemporarySpacePan(heldFromPan);
  assert.equal(isPanningActive(releasedFromPan), true);
  assert.equal(releasedFromPan.tool, "pan");
});

test("在输入框、可编辑区域、IME 组合及弹窗内抑制快捷键", () => {
  // IME composition suppression
  assert.equal(
    resolveCanvasShortcut({ key: "v", isComposing: true }),
    null,
  );
  assert.equal(
    resolveCanvasShortcut({ key: "z", ctrlKey: true, keyCode: 229 }, { isMac: false }),
    null,
  );
  assert.equal(resolveCanvasShortcut({ key: "Process" }), null);

  // Form controls
  for (const tagName of ["INPUT", "TEXTAREA", "SELECT"]) {
    const target = { tagName };
    assert.equal(isShortcutTargetBlocked(target), true);
    assert.equal(
      resolveCanvasShortcut({ key: "z", ctrlKey: true, target }, { isMac: false }),
      null,
    );
    assert.equal(resolveCanvasShortcut({ key: "v", target }), null);
    assert.equal(resolveCanvasShortcut({ key: " ", code: "Space", target }), null);
  }

  // contentEditable element & nested text node
  const editableTarget = { tagName: "DIV", isContentEditable: true };
  assert.equal(isShortcutTargetBlocked(editableTarget), true);
  assert.equal(resolveCanvasShortcut({ key: "h", target: editableTarget }), null);

  const textInsideEditable = {
    nodeType: 3,
    parentElement: {
      tagName: "SPAN",
      closest: (selector: string) =>
        selector.includes("contenteditable") ? {} : null,
    },
  };
  assert.equal(isShortcutTargetBlocked(textInsideEditable), true);
  assert.equal(
    resolveCanvasShortcut({ key: ".", target: textInsideEditable }),
    null,
  );

  // Dialog targets ([role="dialog"] and native <dialog>)
  const ariaDialogChild = {
    tagName: "BUTTON",
    closest: (selector: string) =>
      selector.includes('[role="dialog"]') ? {} : null,
  };
  assert.equal(isShortcutTargetBlocked(ariaDialogChild), true);
  assert.equal(
    resolveCanvasShortcut(
      { key: "c", ctrlKey: true, target: ariaDialogChild },
      { isMac: false },
    ),
    null,
  );

  const nativeDialog = { tagName: "DIALOG" };
  assert.equal(isShortcutTargetBlocked(nativeDialog), true);
  assert.equal(resolveCanvasShortcut({ key: "v", target: nativeDialog }), null);

  // Regular canvas div is not blocked
  const canvasDiv = {
    tagName: "DIV",
    isContentEditable: false,
    getAttribute: () => null,
    closest: () => null,
  };
  assert.equal(isShortcutTargetBlocked(canvasDiv), false);
  assert.equal(resolveCanvasShortcut({ key: "v", target: canvasDiv }), "tool-select");
});

test("返回平台对应的快捷键提示标签", () => {
  const macHints = getCanvasShortcutHints(true);
  assert.equal(macHints.undo, "⌘Z");
  assert.equal(macHints.redo, "⇧⌘Z");
  assert.equal(macHints.copy, "⌘C");
  assert.equal(macHints.paste, "⌘V");
  assert.equal(macHints.duplicate, "⌘D");
  assert.equal(macHints.selectAll, "⌘A");
  assert.equal(macHints.toolSelect, "V");
  assert.equal(macHints.toolPan, "H");
  assert.equal(macHints.fitView, ".");
  assert.equal(macHints.panHold, "Space");

  const winHints = getCanvasShortcutHints(false);
  assert.equal(winHints.undo, "Ctrl+Z");
  assert.equal(winHints.redo, "Ctrl+Shift+Z");
  assert.equal(winHints.copy, "Ctrl+C");
  assert.equal(winHints.paste, "Ctrl+V");
  assert.equal(winHints.duplicate, "Ctrl+D");
  assert.equal(winHints.selectAll, "Ctrl+A");
  assert.equal(winHints.toolSelect, "V");
  assert.equal(winHints.toolPan, "H");
  assert.equal(winHints.fitView, ".");
  assert.equal(winHints.panHold, "Space");
});
