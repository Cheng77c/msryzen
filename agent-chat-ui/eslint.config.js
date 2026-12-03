import js from "@eslint/js";
import checkFile from "eslint-plugin-check-file";
import globals from "globals";
import reactHooks from "eslint-plugin-react-hooks";
import reactRefresh from "eslint-plugin-react-refresh";
import tseslint from "typescript-eslint";

export default tseslint.config(
  { ignores: ["dist", ".next/**", "next-env.d.ts", "src/generated/**"] },
  {
    linterOptions: {
      reportUnusedDisableDirectives: "off",
    },
  },
  {
    extends: [js.configs.recommended, ...tseslint.configs.recommended],
    files: ["**/*.{ts,tsx}"],
    languageOptions: {
      ecmaVersion: 2020,
      globals: globals.browser,
    },
    plugins: {
      "react-hooks": reactHooks,
      "react-refresh": reactRefresh,
      "check-file": checkFile,
    },
    rules: {
      ...reactHooks.configs.recommended.rules,
      "@typescript-eslint/no-explicit-any": "error",
      "@typescript-eslint/no-unused-vars": [
        "error",
        { args: "none", argsIgnorePattern: "^_", varsIgnorePattern: "^_" },
      ],
      "no-nested-ternary": "error",
      "max-lines": ["error", { max: 600, skipBlankLines: true, skipComments: true }],
      "max-lines-per-function": ["error", { max: 150, skipBlankLines: true, skipComments: true }],
      "complexity": ["error", 15],
      "max-params": ["error", 4],
      "max-depth": ["error", 3],
      "react-hooks/exhaustive-deps": "error",
      "react-refresh/only-export-components": [
        "error",
        { allowConstantExport: true },
      ],
      "check-file/filename-naming-convention": [
        "error",
        {
          "src/components/**/*.tsx": "PASCAL_CASE",
          "src/components/**/*.ts": "KEBAB_CASE",
          "src/hooks/**/*.{ts,tsx}": "use-+([a-z])*([a-z0-9])*(-+([a-z0-9]))",
          "src/{contracts,i18n,lib}/**/*.{ts,tsx}": "KEBAB_CASE",
          "src/providers/**/*.ts": "KEBAB_CASE",
        },
        { ignoreMiddleExtensions: true },
      ],
    },
  },
  {
    files: ["**/*.test.ts", "**/*.test.tsx", "src/**/tests/**"],
    rules: {
      "max-lines": ["error", { max: 1000, skipBlankLines: true, skipComments: true }],
      "max-lines-per-function": "off",
      "complexity": "off",
      "max-params": "off",
      "max-depth": "off",
    },
  },
);
