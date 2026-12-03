/**
 * 长对话瘦加载开关（docs/design/long-thread-loading.md §4.4 P1/P2）。
 * 一个开关管两件事：`useLiteThreadState`（瘦状态注入）与 `useThreadDigest`
 * （聚合摘要）。默认关；关着时一切与改造前完全一致。
 *
 * 优先级：URL 查询 `?liteThread=1|0` > localStorage `topdown.liteThread` >
 * 构建期 `NEXT_PUBLIC_LITE_THREAD_STATE`。
 */
export const LITE_THREAD_QUERY = "liteThread";
export const LITE_THREAD_STORAGE_KEY = "topdown.liteThread";

const on = (v: string | null | undefined): boolean | null =>
  v === "1" || v === "true" ? true : v === "0" || v === "false" ? false : null;

export function isLiteThreadEnabled(): boolean {
  if (typeof window !== "undefined") {
    try {
      const q = on(new URLSearchParams(window.location.search).get(LITE_THREAD_QUERY));
      if (q !== null) return q;
    } catch {
      /* 取不到就看下一级 */
    }
    try {
      const s = on(window.localStorage.getItem(LITE_THREAD_STORAGE_KEY));
      if (s !== null) return s;
    } catch {
      /* 隐私模式等：忽略 */
    }
  }
  return on(process.env.NEXT_PUBLIC_LITE_THREAD_STATE) === true;
}
