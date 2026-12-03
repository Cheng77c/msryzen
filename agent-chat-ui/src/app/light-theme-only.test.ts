// D97 (superseded for tokens): dark mode is now a token override on
// `html[data-theme="dark"]` (lib/theme.ts, globals.css). This test still bans
// Tailwind `dark:` utilities and `.dark` rules, so styling stays token-driven.
// The switch that used to turn dark styling on (`@custom-variant dark` plus a
// `.dark` variable block) is gone, which means a `dark:` utility added later
// would not simply be inert — Tailwind v4 falls back to its built-in
// `prefers-color-scheme: dark` media query, so it would light up on any
// machine whose OS is set to dark while the rest of the workbench stays
// parchment. This test keeps that from creeping back in.
import { readdirSync, readFileSync } from "node:fs";
import { join, relative, resolve } from "node:path";
import { describe, expect, it } from "vitest";

const SRC = resolve(__dirname, "..");

/** A dark variant inside a class string: `dark:` glued to the utility it modifies. */
const DARK_VARIANT = /\bdark:[a-z[]/;

/** A rule scoped to the `.dark` class, or the directive that defined the variant. */
const DARK_SELECTOR = /(?:^|[\s,>+~(])\.dark\b|@custom-variant\s+dark\b/;

function sourceFiles(dir: string): string[] {
  return readdirSync(dir, { withFileTypes: true }).flatMap((e) => {
    const p = join(dir, e.name);
    if (e.isDirectory()) return sourceFiles(p);
    return /\.(tsx?|css)$/.test(e.name) && !/\.test\./.test(e.name) ? [p] : [];
  });
}

describe("light-only theme", () => {
  it("has no dark variant or .dark rule left in src/", () => {
    const offenders = sourceFiles(SRC)
      .map((p) => relative(SRC, p).split("\\").join("/"))
      .filter((rel) => {
        const text = readFileSync(join(SRC, rel), "utf8");
        return DARK_VARIANT.test(text) || DARK_SELECTOR.test(text);
      });
    expect(offenders).toEqual([]);
  });

  it("the patterns catch real rules but not prose that names them", () => {
    // Assembled at run time, and out of utilities the light theme still uses:
    // Tailwind scans every non-ignored file for class candidates, this one
    // included, so a sample spelled out in full would compile the very rule
    // the test forbids straight back into the stylesheet. Caught by grepping
    // the built CSS — a grep of the sources alone would have missed it.
    const variant = (utility: string) => `dark${":"}${utility}`;

    expect(DARK_VARIANT.test(`className="p-2 ${variant("text-[#4d4c48]")}"`)).toBe(true);
    expect(DARK_VARIANT.test(variant("hover:bg-[#f0eee6]"))).toBe(true);
    expect(DARK_VARIANT.test(variant("aria-invalid:ring-destructive/20"))).toBe(true);
    expect(DARK_VARIANT.test("// 深色主题已裁定取消（D97），所以一条 `dark:` 都没有。")).toBe(false);

    expect(DARK_SELECTOR.test(".dark .bu-shell {")).toBe(true);
    expect(DARK_SELECTOR.test(".dark {")).toBe(true);
    expect(DARK_SELECTOR.test("@custom-variant dark (&:is(.dark *));")).toBe(true);
    expect(DARK_SELECTOR.test("const shade = palette.darkest;")).toBe(false);
  });
});
