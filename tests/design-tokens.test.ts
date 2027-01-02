import test from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";

const REPO_ROOT = path.resolve(import.meta.dirname, "..");
const STYLE_CSS_PATH = path.join(REPO_ROOT, "src/ui/style.css");
const UI_DIR = path.join(REPO_ROOT, "src/ui");

const ALLOWED_DYNAMIC_VAR_PREFIXES = ["--cover-", "--xy-"];

// VRM / 3D preview studio stage intentionally uses a dark studio backdrop
// to showcase lighting and materials across both light and dark themes.
const EXEMPT_HEX_SELECTOR_PATTERNS = [
  /\.vrm-preview-viewport\b/,
  /\.vrm-playback-badge\b/,
  /\.vrm-viewport-hint\b/,
  /\.vrm-preview-message\b/,
];

// Neutral black/white/alpha hex values used for contrast text on dark/accent fills,
// neutral drop shadows, and modal backdrops.
const EXEMPT_NEUTRAL_HEX_VALUES = new Set([
  "#fff",
  "#ffffff",
  "#000",
  "#000000",
  "#0003",
  "#000a",
]);

interface ThemeBlock {
  tokens: Set<string>;
  startIndex: number;
  endIndex: number;
}

interface UndefinedVarViolation {
  file: string;
  line: number;
  variable: string;
}

interface HexColorViolation {
  line: number;
  selector: string;
  hex: string;
}

function stripCssComments(css: string): string {
  return css.replace(/\/\*[\s\S]*?\*\//g, (match) =>
    match.replace(/[^\n]/g, " "),
  );
}

function stripTsComments(source: string): string {
  let out = "";
  let quote: '"' | "'" | "`" | null = null;
  for (let i = 0; i < source.length; i += 1) {
    const ch = source[i];
    const next = source[i + 1];
    if (quote) {
      out += ch;
      if (ch === "\\" && i + 1 < source.length) {
        out += next;
        i += 1;
      } else if (ch === quote) {
        quote = null;
      }
      continue;
    }
    if (ch === '"' || ch === "'" || ch === "`") {
      quote = ch;
      out += ch;
      continue;
    }
    if (ch === "/" && next === "/") {
      out += "  ";
      i += 1;
      while (i + 1 < source.length && source[i + 1] !== "\n") {
        out += " ";
        i += 1;
      }
      continue;
    }
    if (ch === "/" && next === "*") {
      out += "  ";
      i += 1;
      while (i + 1 < source.length) {
        i += 1;
        if (source[i] === "*" && source[i + 1] === "/") {
          out += "  ";
          i += 1;
          break;
        }
        out += source[i] === "\n" ? "\n" : " ";
      }
      continue;
    }
    out += ch;
  }
  return out;
}

function collectDeclaredCssVariables(
  files: Array<{ file: string; content: string }>,
): Set<string> {
  const declared = new Set<string>();
  for (const { file, content } of files) {
    if (file.endsWith(".css")) {
      const clean = stripCssComments(content);
      for (const m of clean.matchAll(/(?:^|[;{\s])(--[a-z0-9-]+)\s*:/gim)) {
        declared.add(m[1]);
      }
    } else {
      const clean = stripTsComments(content);
      for (const m of clean.matchAll(/["'](--[a-z0-9-]+)["']\s*:/gi)) {
        declared.add(m[1]);
      }
    }
  }
  return declared;
}

function extractThemeBlock(css: string, selectorPattern: RegExp): ThemeBlock {
  const clean = stripCssComments(css);
  const match = selectorPattern.exec(clean);
  if (!match || match.index === undefined) {
    throw new Error(`Could not find theme block matching ${selectorPattern}`);
  }
  const openBrace = clean.indexOf("{", match.index);
  if (openBrace === -1) {
    throw new Error(`Could not find opening brace for ${selectorPattern}`);
  }
  let depth = 0;
  let closeBrace = -1;
  for (let i = openBrace; i < clean.length; i += 1) {
    if (clean[i] === "{") depth += 1;
    else if (clean[i] === "}") {
      depth -= 1;
      if (depth === 0) {
        closeBrace = i;
        break;
      }
    }
  }
  if (closeBrace === -1) {
    throw new Error(`Could not find closing brace for ${selectorPattern}`);
  }
  const body = clean.slice(openBrace + 1, closeBrace);
  const tokens = new Set<string>();
  for (const m of body.matchAll(/(--[a-z0-9-]+)\s*:/gi)) {
    tokens.add(m[1]);
  }
  return {
    tokens,
    startIndex: match.index,
    endIndex: closeBrace + 1,
  };
}

function compareThemeTokenSets(
  darkTokens: Set<string>,
  lightTokens: Set<string>,
): { darkOnly: string[]; lightOnly: string[] } {
  const darkOnly = [...darkTokens].filter((t) => !lightTokens.has(t)).sort();
  const lightOnly = [...lightTokens].filter((t) => !darkTokens.has(t)).sort();
  return { darkOnly, lightOnly };
}

function findUndefinedCssVariables(
  files: Array<{ file: string; content: string }>,
  definedTokens: Set<string>,
): UndefinedVarViolation[] {
  const allDefined = new Set([
    ...definedTokens,
    ...collectDeclaredCssVariables(files),
  ]);
  const violations: UndefinedVarViolation[] = [];
  for (const { file, content } of files) {
    const text = file.endsWith(".css")
      ? stripCssComments(content)
      : stripTsComments(content);
    const lines = text.split("\n");
    lines.forEach((line, idx) => {
      for (const match of line.matchAll(/var\(\s*(--[a-z0-9-]+)/gi)) {
        const variable = match[1];
        if (
          ALLOWED_DYNAMIC_VAR_PREFIXES.some((prefix) =>
            variable.startsWith(prefix),
          )
        ) {
          continue;
        }
        if (!allDefined.has(variable)) {
          violations.push({ file, line: idx + 1, variable });
        }
      }
    });
  }
  return violations;
}

function isExemptHexSelector(selector: string): boolean {
  return EXEMPT_HEX_SELECTOR_PATTERNS.some((pattern) => pattern.test(selector));
}

function findUnexemptedHexColors(
  css: string,
  scanStartIndex: number,
): HexColorViolation[] {
  const clean = stripCssComments(css);
  const violations: HexColorViolation[] = [];

  // Track selector stack so nested @media / @container blocks preserve inner rule selectors.
  const selectorStack: string[] = [];
  let buffer = "";
  let quote: '"' | "'" | null = null;
  let lineNumber = clean.slice(0, scanStartIndex).split("\n").length;

  for (let i = scanStartIndex; i < clean.length; i += 1) {
    const ch = clean[i];
    if (ch === "\n") {
      lineNumber += 1;
    }

    if (quote) {
      buffer += ch;
      if (ch === "\\" && i + 1 < clean.length) {
        i += 1;
        if (clean[i] === "\n") lineNumber += 1;
        buffer += clean[i];
      } else if (ch === quote) {
        quote = null;
      }
      continue;
    }

    if (ch === '"' || ch === "'") {
      quote = ch;
      buffer += ch;
      continue;
    }

    if (ch === "{") {
      const selector = buffer.trim().replace(/\s+/g, " ");
      selectorStack.push(selector);
      buffer = "";
      continue;
    }

    if (ch === "}") {
      checkDeclarationBuffer(
        buffer,
        selectorStack[selectorStack.length - 1] ?? "",
        lineNumber,
        violations,
      );
      selectorStack.pop();
      buffer = "";
      continue;
    }

    if (ch === ";") {
      checkDeclarationBuffer(
        buffer,
        selectorStack[selectorStack.length - 1] ?? "",
        lineNumber,
        violations,
      );
      buffer = "";
      continue;
    }

    buffer += ch;
  }

  return violations;
}

function checkDeclarationBuffer(
  declaration: string,
  selector: string,
  endLineNumber: number,
  violations: HexColorViolation[],
): void {
  if (!selector || isExemptHexSelector(selector)) {
    return;
  }
  const colonIdx = declaration.indexOf(":");
  if (colonIdx === -1) {
    return;
  }
  const valuePart = declaration
    .slice(colonIdx + 1)
    .replace(/url\([^)]*\)/gi, "")
    .replace(/"(?:\\.|[^"\\])*"|'(?:\\.|[^'\\])*'/g, "");
  const newlineCountAfter = (declaration.match(/\n/g) ?? []).length;
  const approxLine = Math.max(1, endLineNumber - newlineCountAfter);

  for (const match of valuePart.matchAll(/#[0-9a-f]{3,8}\b/gi)) {
    const hex = match[0];
    if (EXEMPT_NEUTRAL_HEX_VALUES.has(hex.toLowerCase())) {
      continue;
    }
    violations.push({
      line: approxLine,
      selector,
      hex,
    });
  }
}

function collectUiFiles(dir: string): Array<{ file: string; content: string }> {
  const results: Array<{ file: string; content: string }> = [];
  for (const entry of fs.readdirSync(dir, { withFileTypes: true })) {
    const fullPath = path.join(dir, entry.name);
    if (entry.isDirectory()) {
      results.push(...collectUiFiles(fullPath));
    } else if (/\.(css|ts|tsx)$/.test(entry.name)) {
      results.push({
        file: path.relative(REPO_ROOT, fullPath),
        content: fs.readFileSync(fullPath, "utf8"),
      });
    }
  }
  return results;
}

test("dark and light themes define identical semantic CSS token sets", () => {
  const css = fs.readFileSync(STYLE_CSS_PATH, "utf8");
  const darkTheme = extractThemeBlock(
    css,
    /:root\s*,\s*\[data-theme="dark"\]\s*,\s*\.dark\s*\{/,
  );
  const lightTheme = extractThemeBlock(
    css,
    /\[data-theme="light"\]\s*,\s*\.light\s*\{/,
  );

  assert.ok(darkTheme.tokens.size > 0, "dark theme must define tokens");
  assert.ok(lightTheme.tokens.size > 0, "light theme must define tokens");

  const { darkOnly, lightOnly } = compareThemeTokenSets(
    darkTheme.tokens,
    lightTheme.tokens,
  );
  assert.deepEqual(
    darkOnly,
    [],
    `Tokens defined only in dark theme: ${darkOnly.join(", ")}`,
  );
  assert.deepEqual(
    lightOnly,
    [],
    `Tokens defined only in light theme: ${lightOnly.join(", ")}`,
  );

  for (const requiredToken of [
    "--accent-purple",
    "--accent-purple-bg",
    "--accent-purple-border",
    "--font-mono",
  ]) {
    assert.ok(
      darkTheme.tokens.has(requiredToken),
      `Missing required token ${requiredToken} in dark theme`,
    );
    assert.ok(
      lightTheme.tokens.has(requiredToken),
      `Missing required token ${requiredToken} in light theme`,
    );
  }

  for (const forbiddenLegacyAlias of [
    "--bg-elevated",
    "--accent-orange",
    "--success",
    "--accent",
  ]) {
    assert.ok(
      !darkTheme.tokens.has(forbiddenLegacyAlias),
      `Legacy broken variable alias ${forbiddenLegacyAlias} must not be added to :root`,
    );
  }
});

test("src/ui CSS and TSX files contain no undefined var(--*) references", () => {
  const css = fs.readFileSync(STYLE_CSS_PATH, "utf8");
  const darkTheme = extractThemeBlock(
    css,
    /:root\s*,\s*\[data-theme="dark"\]\s*,\s*\.dark\s*\{/,
  );
  const lightTheme = extractThemeBlock(
    css,
    /\[data-theme="light"\]\s*,\s*\.light\s*\{/,
  );
  const definedTokens = new Set([...darkTheme.tokens, ...lightTheme.tokens]);
  const uiFiles = collectUiFiles(UI_DIR);

  const violations = findUndefinedCssVariables(uiFiles, definedTokens);
  assert.deepEqual(
    violations,
    [],
    `Found undefined CSS variable references:\n${violations
      .map((v) => `  ${v.file}:${v.line} -> ${v.variable}`)
      .join("\n")}`,
  );
});

test("src/ui/style.css contains no un-exempted hardcoded hex colors after theme definitions", () => {
  const css = fs.readFileSync(STYLE_CSS_PATH, "utf8");
  const lightTheme = extractThemeBlock(
    css,
    /\[data-theme="light"\]\s*,\s*\.light\s*\{/,
  );

  const violations = findUnexemptedHexColors(css, lightTheme.endIndex);
  assert.deepEqual(
    violations,
    [],
    `Found un-exempted hardcoded hex colors in src/ui/style.css:\n${violations
      .map((v) => `  L${v.line} (${v.selector}): ${v.hex}`)
      .join("\n")}`,
  );
});

test("static token validators accurately catch regressions and allow whitelisted patterns", () => {
  const defined = new Set(["--bg-surface-elevated", "--accent-red"]);

  const varViolations = findUndefinedCssVariables(
    [
      {
        file: "src/ui/example.css",
        content: [
          ".ok { background: var(--bg-surface-elevated); }",
          ".cover { color: var(--cover-text); }",
          ".scoped { --card-gap: 8px; gap: var(--card-gap); }",
          ".flow { color: var(--xy-node-color); }",
          ".broken { color: var(--nonexistent); }",
        ].join("\n"),
      },
      {
        file: "src/ui/example.tsx",
        content: [
          "// var(--comment-only) should be ignored",
          "/* var(--block-comment-only) should be ignored */",
          'const style = { "--local-step": "4px", gap: "var(--local-step)" };',
          'const bad = "var(--missing-in-tsx)";',
        ].join("\n"),
      },
    ],
    defined,
  );
  assert.equal(varViolations.length, 2);
  assert.equal(varViolations[0].variable, "--nonexistent");
  assert.equal(varViolations[0].line, 5);
  assert.equal(varViolations[1].variable, "--missing-in-tsx");
  assert.equal(varViolations[1].line, 4);

  const sampleCss = `
.vrm-preview-viewport {
  background: radial-gradient(ellipse at 50% 35%, #303640, #191d24 80%);
}
.button.danger:hover {
  color: #ffffff;
}
.svg-mask {
  clip-path: url(#fade);
  content: "keep; #beef";
  background-image: url("data:image/svg+xml;utf8,<svg fill='%23ff0000'/>");
}
.rogue-badge {
  color: #ef4444;
}
`;
  const hexViolations = findUnexemptedHexColors(sampleCss, 0);
  assert.equal(hexViolations.length, 1);
  assert.equal(hexViolations[0].selector, ".rogue-badge");
  assert.equal(hexViolations[0].hex, "#ef4444");

  const diff = compareThemeTokenSets(
    new Set(["--a", "--b"]),
    new Set(["--a", "--c"]),
  );
  assert.deepEqual(diff.darkOnly, ["--b"]);
  assert.deepEqual(diff.lightOnly, ["--c"]);
});
