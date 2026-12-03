/**
 * 漂移测试：界面文案只许住在词典里。
 *
 * 两件事：
 *  1. `src/**` 的源码里不得再出现中文**字面量**——用 TypeScript 自己的语法树找
 *     字符串、模板串与 JSX 文本，注释不算（注释不是界面文案，仓里的中文注释记着
 *     事故与设计缘由，本轨道一条都不动）。
 *  2. `zh` 与 `en` 的键集合必须相等，且没有空值。类型上已经由
 *     `Record<TranslationKey, string>` 盯住，这里再从运行时盯一次。
 */
import { describe, expect, it } from "vitest";
import fs from "node:fs";
import path from "node:path";
import ts from "typescript";

import { en } from "./en";
import { zh } from "./zh";

const SRC = path.resolve(__dirname, "..");
const HAN = /[㐀-䶿一-鿿豈-﫿]/;

/** 不扫的地方：词典自己、测试、生成物。 */
function skipped(rel: string): boolean {
  if (rel.startsWith("i18n/")) return true;
  if (rel.startsWith("generated/")) return true;
  return /\.(test|spec)\.tsx?$/.test(rel);
}

/**
 * 显式白名单：确实该留中文字面量的文件写在这里，一条一个理由。
 * 空着就是空着——要加先想清楚它为什么不是界面文案。
 */
const ALLOWLIST: Record<string, string> = {
  // 原型页（文件头自己写着 PROTOTYPE），不是产品界面的一部分：把它的文案放进
  // 产品词典只会让词典多几条没人读的译文。它若哪天转正，删掉这条即可。
  "app/playground/rf-bu-spike/page.tsx": "BU 面板迁移原型（X6 spike）",
};

function sourceFiles(dir: string, out: string[] = []): string[] {
  for (const entry of fs.readdirSync(dir, { withFileTypes: true })) {
    const full = path.join(dir, entry.name);
    if (entry.isDirectory()) {
      if (entry.name === "node_modules") continue;
      sourceFiles(full, out);
    } else if (/\.tsx?$/.test(entry.name)) {
      out.push(full);
    }
  }
  return out;
}

/** 文件里所有含中文的字面量（字符串 / 模板串 / JSX 文本），带行号。 */
function chineseLiterals(file: string): string[] {
  const text = fs.readFileSync(file, "utf8");
  if (!HAN.test(text)) return [];
  const sf = ts.createSourceFile(
    file,
    text,
    ts.ScriptTarget.Latest,
    true,
    file.endsWith(".tsx") ? ts.ScriptKind.TSX : ts.ScriptKind.TS,
  );
  const hits: string[] = [];
  const visit = (node: ts.Node) => {
    const literal =
      ts.isStringLiteral(node) ||
      ts.isNoSubstitutionTemplateLiteral(node) ||
      ts.isTemplateHead(node) ||
      ts.isTemplateMiddle(node) ||
      ts.isTemplateTail(node) ||
      ts.isJsxText(node);
    if (literal && HAN.test((node as ts.LiteralLikeNode).text)) {
      const { line } = sf.getLineAndCharacterOfPosition(node.getStart(sf));
      hits.push(
        `${path.relative(SRC, file)}:${line + 1}  ${(node as ts.LiteralLikeNode).text.trim().slice(0, 40)}`,
      );
    }
    ts.forEachChild(node, visit);
  };
  visit(sf);
  return hits;
}

describe("i18n 漂移", () => {
  it("src 里没有中文界面文案（注释除外）", () => {
    const offenders: string[] = [];
    for (const file of sourceFiles(SRC)) {
      const rel = path.relative(SRC, file).split(path.sep).join("/");
      if (skipped(rel) || rel in ALLOWLIST) continue;
      offenders.push(...chineseLiterals(file));
    }
    expect(offenders).toEqual([]);
  }, 60_000);

  it("zh 与 en 的键集合相等", () => {
    const zhKeys = Object.keys(zh).sort();
    const enKeys = Object.keys(en).sort();
    expect(enKeys).toEqual(zhKeys);
  });

  /**
   * 轨道并行期的临时词典（`m10b.ts`、`settings-shell.ts`、`settings-skills.ts`
   * 这一类）同样要中英对齐。
   *
   * 它们存在的理由写在各自文件头：主词典留给集成负责人串行改，并行轨道各自新增
   * 一个文件免得冲突。但 `skipped()` 第 24 行对整个 `i18n/` 目录放行，上面那条
   * 「zh 与 en 键集合相等」又只比主词典的两个导出——**于是这些文件的中英对齐
   * 没有任何检查在管**。折回主词典要等所有前端轨道落地，而漏译不必等到那时才
   * 暴露。这条按文本解析，不 import，所以新增一份临时词典会自动被它盯上，
   * 不需要谁记得来改这个测试。
   */
  it("临时词典的 zh 与 en 也必须键集合相等", () => {
    const dir = path.join(SRC, "i18n");
    for (const name of fs.readdirSync(dir)) {
      if (!name.endsWith(".ts") || /\.(test|spec)\.ts$/.test(name)) continue;
      if (name === "zh.ts" || name === "en.ts") continue;
      const text = fs.readFileSync(path.join(dir, name), "utf8");
      const keysOf = (which: string): string[] | null => {
        const m = new RegExp(`const ${which}[^=]*=\\s*\\{(.*?)\\n\\}`, "s").exec(text);
        if (!m) return null;
        return [
          ...m[1].matchAll(/^\s+(?:"([^"]+)"|([A-Za-z_][\w.]*)):/gm),
        ].map((k) => k[1] ?? k[2]).sort();
      };
      const zhKeys = keysOf("zh");
      const enKeys = keysOf("en");
      if (zhKeys === null && enKeys === null) continue;
      expect(zhKeys, `${name}: 有 en 却没有 zh`).not.toBeNull();
      expect(enKeys, `${name}: 有 zh 却没有 en`).not.toBeNull();
      expect(enKeys, `${name} 的 zh/en 键集合不等`).toEqual(zhKeys);
    }
  });

  it("两份词典都没有空值", () => {
    for (const [key, value] of Object.entries({ ...zh })) {
      expect(value.trim(), `zh[${key}]`).not.toBe("");
    }
    for (const [key, value] of Object.entries(en)) {
      expect(value.trim(), `en[${key}]`).not.toBe("");
    }
  });
});
