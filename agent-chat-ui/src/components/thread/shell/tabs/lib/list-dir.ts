"use client";

import { apiError } from "@/lib/api-error";

export interface DirEntry {
  name: string;
  is_dir: boolean;
  /** 只有请求里带了 `stat: true` 才有。 */
  size?: number;
  mtime?: number;
}

/** The conversation selected in the browser, when one is open. */
export function browseThreadId(): string | null {
  return new URLSearchParams(window.location.search).get("threadId");
}

/**
 * 列一个目录（后端 `POST /list-dir`）。
 *
 * 为什么不直接用 `file-tree-browser.tsx`：那是个 **模态选择器**（portal 到
 * body、`onSelect`/`onCancel` 结束生命周期），7 个调用点都按模态用它。把它改造
 * 成可内嵌组件会同时动那 7 处，远超本轨道范围。这里只抽出列目录逻辑
 * （设计稿 §4.3）。
 *
 * `stat` 默认关：后端每项一次 `stat` 在 NFS / bind-mount 上会拖垮大目录，只有
 * 要大小那一列的「文件」标签页才传。
 */
export async function fetchDirListing(
  path: string,
  stat = false,
): Promise<DirEntry[]> {
  const res = await fetch("/api/list-dir", {
    method: "POST",
    headers: { "content-type": "application/json" },
    body: JSON.stringify({ path, stat, thread_id: browseThreadId() }),
  });
  const body = await res.json();
  if (!res.ok) throw new Error(apiError(body, `HTTP ${res.status}`));
  return Array.isArray(body.entries) ? body.entries : [];
}
