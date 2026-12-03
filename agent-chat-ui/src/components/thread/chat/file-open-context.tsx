"use client";

import { createContext, useContext } from "react";

/**
 * 消息里的文件引用（chip）点击后打开右栏「文件」标签的入口。由聊天列提供；不在聊天列
 * 里渲染的 markdown（预览、测试）取到 null，chip 退化为不可点的标签。
 */
const FileOpenContext = createContext<((path: string) => void) | null>(null);

export const FileOpenProvider = FileOpenContext.Provider;

export function useFileOpen(): ((path: string) => void) | null {
  return useContext(FileOpenContext);
}

/** 值得做成文件 chip 的扩展名：只认数据 / 结果 / 文档类，避免把 `os.path` 之类的代码当文件。 */
const FILE_EXT =
  "tsv|csv|txt|json|jsonl|ya?ml|toml|xml|md|log|pdf|png|jpe?g|svg|html?|xlsx?|docx?|pptx?|zip|gz|tar|mzml|mzxml|raw|d|mgf|ms2|msalign|feature|fasta|fa|faa|fas|pepxml|protxml|pin|pout|idx|mzid|mzidentml|tif|tiff|py|r|sh|ipynb";
const FILE_RE = new RegExp(
  `^(?:[\\w.~:\\-]*[\\\\/])*[\\w\\-. ]*[\\w\\-]\\.(?:${FILE_EXT})$`,
  "i",
);

/** 行内代码是不是一个文件名 / 路径（无换行、不含代码里常见的括号引号等）。 */
export function looksLikeFile(text: string): boolean {
  return text.length <= 260 && !/[\n()[\]{}"'`;,=*?<>|]/.test(text) && FILE_RE.test(text.trim());
}

const ABS_FILE_RE = new RegExp(
  `(?<![\\w/\\\\:])((?:[A-Za-z]:[\\\\/]|/)[^\\s"'<>|*?]*?\\.(?:${FILE_EXT}))(?![\\w])`,
  "gi",
);

export type TextPart = { kind: "text"; text: string } | { kind: "file"; path: string };

/** 把文本里的绝对文件路径切出来（给用户消息显示成文件 chip）；其余原样保留。 */
export function splitFileRefs(text: string): TextPart[] {
  const parts: TextPart[] = [];
  let last = 0;
  for (const m of text.matchAll(ABS_FILE_RE)) {
    const start = m.index ?? 0;
    if (start > last) parts.push({ kind: "text", text: text.slice(last, start) });
    parts.push({ kind: "file", path: m[1] });
    last = start + m[1].length;
  }
  if (last < text.length) parts.push({ kind: "text", text: text.slice(last) });
  return parts;
}

/** 路径的最后一段，用作 chip 上显示的名字。 */
export function fileBaseName(path: string): string {
  return path.split(/[\\/]/).filter(Boolean).pop() ?? path;
}
