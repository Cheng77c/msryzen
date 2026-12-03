// 设计稿 §12：界面里不出现蓝、青。这里扫描界面源码里的硬编码颜色：蓝 / 青 / 天蓝 / 靛色的
// tailwind 类，以及色相落在 170°–260° 且有一定饱和度的十六进制色。语法高亮主题、第三方图表调色板等
// 明确列入豁免（下面的 ALLOWED）。
import fs from "node:fs";
import path from "node:path";
import { describe, expect, it } from "vitest";

const ROOT = path.resolve(__dirname);
const EXT = /\.(tsx?|css|svg)$/;
const SKIP_FILE = /\.test\.tsx?$|generated/;
// 豁免：文件（相对 src）→ 原因
const ALLOWED: Record<string, string> = {};

function walk(dir: string, out: string[] = []): string[] {
  for (const name of fs.readdirSync(dir)) {
    const p = path.join(dir, name);
    if (fs.statSync(p).isDirectory()) walk(p, out);
    else if (EXT.test(name) && !SKIP_FILE.test(p)) out.push(p);
  }
  return out;
}

function hue(hex: string): { h: number; s: number } {
  const n = parseInt(hex.length === 3 ? hex.replace(/./g, "$&$&") : hex, 16);
  const r = ((n >> 16) & 255) / 255,
    g = ((n >> 8) & 255) / 255,
    b = (n & 255) / 255;
  const max = Math.max(r, g, b),
    min = Math.min(r, g, b),
    d = max - min;
  if (d === 0 || max < 0.15) return { h: 0, s: 0 }; // 灰与近黑不算
  const l = (max + min) / 2;
  const s = d / (1 - Math.abs(2 * l - 1));
  let h = max === r ? ((g - b) / d) % 6 : max === g ? (b - r) / d + 2 : (r - g) / d + 4;
  h = (h * 60 + 360) % 360;
  return { h, s };
}

describe("界面无蓝无青（设计稿 §12）", () => {
  const offenders: string[] = [];
  for (const file of walk(ROOT)) {
    const rel = path.relative(ROOT, file);
    if (ALLOWED[rel]) continue;
    const text = fs.readFileSync(file, "utf8");
    for (const m of text.matchAll(/\b(?:bg|text|border|ring|from|to|via|fill|stroke|outline|divide|shadow|decoration|accent)-(?:blue|cyan|sky|teal|indigo)-\d+/g))
      offenders.push(`${rel}: ${m[0]}`);
    for (const m of text.matchAll(/#([0-9a-fA-F]{6}|[0-9a-fA-F]{3})\b/g)) {
      const { h, s } = hue(m[1]);
      if (s > 0.2 && h >= 170 && h <= 260) offenders.push(`${rel}: ${m[0]}`);
    }
    for (const m of text.matchAll(/rgba?\(\s*(\d+)\s*,\s*(\d+)\s*,\s*(\d+)/g)) {
      const hex = [m[1], m[2], m[3]].map((v) => Number(v).toString(16).padStart(2, "0")).join("");
      const { h, s } = hue(hex);
      if (s > 0.2 && h >= 170 && h <= 260) offenders.push(`${rel}: ${m[0]})`);
    }
  }
  it("源码里没有蓝 / 青色硬编码", () => {
    expect(offenders).toEqual([]);
  });
});
