import js from "@eslint/js";
import eslintConfigPrettier from "eslint-config-prettier";
import reactHooks from "eslint-plugin-react-hooks";
import globals from "globals";
import tseslint from "typescript-eslint";

export default tseslint.config(
  {
    ignores: [
      "node_modules/**",
      "dist/**",
      "packages/monster/dist/**",
      "skills/monster-workflow/**",
      "coverage/**",
      "var/**",
      "playwright-report/**",
      "test-results/**",
      "scratch/**",
    ],
  },
  js.configs.recommended,
  ...tseslint.configs.recommended,
  {
    files: [
      "src/server/**/*.{ts,tsx,js,mjs}",
      "src/shared/**/*.{ts,tsx,js,mjs}",
      "tests/**/*.{ts,tsx,js,mjs}",
      "scripts/**/*.{ts,tsx,js,mjs,mts}",
      "packages/monster/scripts/**/*.{js,mjs}",
      "vite.config.ts",
      "eslint.config.mjs",
    ],
    languageOptions: {
      globals: {
        ...globals.node,
      },
    },
  },
  {
    files: [
      "scripts/**/*-smoke.mjs",
      "scripts/capture-all.mjs",
      "scripts/node-sizing-check.mjs",
    ],
    languageOptions: {
      globals: {
        ...globals.browser,
      },
    },
  },
  {
    files: ["src/ui/**/*.{ts,tsx}"],
    plugins: {
      "react-hooks": reactHooks,
    },
    languageOptions: {
      globals: {
        ...globals.browser,
      },
    },
    rules: {
      ...reactHooks.configs.recommended.rules,
    },
  },
  {
    rules: {
      "no-empty": ["error", { allowEmptyCatch: true }],
      "@typescript-eslint/no-unused-vars": [
        "error",
        {
          argsIgnorePattern: "^_",
          varsIgnorePattern: "^_",
          caughtErrorsIgnorePattern: "^_",
        },
      ],
    },
  },
  eslintConfigPrettier,
);
