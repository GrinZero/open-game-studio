const INVALID_DIR_CHARS = new RegExp(
  `[/\\\\:${String.fromCharCode(0)}-${String.fromCharCode(31)}${String.fromCharCode(127)}]`,
  "g",
);

// Keep the project name within one directory when a save location is chosen.
export function projectDirectoryName(name: string) {
  const directory = name
    .trim()
    .replace(INVALID_DIR_CHARS, "-")
    .replace(/^\.+|\.+$/g, "")
    .trim();
  return directory || "untitled-game";
}

export function projectPath(parent: string, name: string) {
  return `${parent.replace(/\/$/, "")}/${projectDirectoryName(name)}`;
}
