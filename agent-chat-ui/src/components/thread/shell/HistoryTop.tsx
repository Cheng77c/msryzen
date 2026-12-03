"use client";

import { useEffect, useRef } from "react";
import { useStickToBottomContext } from "use-stick-to-bottom";

import { useT } from "@/i18n";

import type { MessageWindow } from "./useMessageWindow";

/** 距顶多少像素算「滚到顶了」。 */
const TOP_SLACK = 200;

/**
 * 消息列表顶部的「还有更早的对话」提示，兼滚到顶的取数触发点。
 *
 * `useMessageWindow` 只渲染最后一页，更旧的要有人去要——设计稿把这个触发点排给
 * 了 m10-a 的 `index.tsx` / `MessageList.tsx`，但那一版的窗口是直通、`hasMore`
 * 恒为 false，所以触发点没有落地。缺了它窗口化就等于「更早的对话看不到了」，
 * 因此补在这里：一个独立组件，宿主只多一行。
 *
 * 用滚动事件而不是 IntersectionObserver：首屏那一两帧里列表还没被粘到底部，
 * 哨兵正好在视口里，observer 会立刻多取一页（实测首屏因此变成 80 条）。
 *
 * 光有「距顶 200 px」还不够：`use-stick-to-bottom` 是**动画**滚到底部的，头几
 * 帧的 scrollTop 就在 0 附近，照样会白取一页。所以只认**往上滚**——自动吸底
 * 是往下滚的。
 *
 * 取完一页要补偿滚动位置：往上插内容会把已读的位置顶下去，所以按 scrollHeight
 * 的差值把 scrollTop 加回来，视觉上停在原处。
 */
export function HistoryTop({ window: win }: { window: MessageWindow }) {
  const t = useT();
  const { scrollRef } = useStickToBottomContext();
  // 监听器只装一次，读的永远是最新那份窗口状态。
  const winRef = useRef(win);
  winRef.current = win;

  useEffect(() => {
    const root = scrollRef.current;
    if (!root) return;
    let lastTop = root.scrollTop;
    // 取一页并把滚动位置补回去。取完仍贴着顶部（这一页画出来很矮——工具调用
    // 多的历史一页常只折成一两行）就接着取：此时列表已滚不动，不会再有「往上滚」
    // 的滚动事件，原来就卡在顶部不再加载（cai2019 BU 线程）。
    const load = () => {
      const current = winRef.current;
      if (!current.hasMore || current.isLoadingMore) return;
      const heightBefore = root.scrollHeight;
      lastTop = Number.MAX_SAFE_INTEGER; // 补偿那一跳不算「往上滚」
      void current.loadMore().then(() => {
        requestAnimationFrame(() => {
          root.scrollTop += root.scrollHeight - heightBefore;
          lastTop = root.scrollTop;
          if (root.scrollTop <= TOP_SLACK) load();
        });
      });
    };
    const onScroll = () => {
      const top = root.scrollTop;
      const movedUp = top < lastTop;
      lastTop = top;
      if (top > TOP_SLACK || !movedUp) return;
      load();
    };
    // 已在顶部时再往上滚，浏览器不发滚动事件；用滚轮 / 触摸的意图兜底。
    const onWheel = (e: WheelEvent) => {
      if (e.deltaY < 0 && root.scrollTop <= TOP_SLACK) load();
    };
    let touchY: number | null = null;
    const onTouchStart = (e: TouchEvent) => {
      touchY = e.touches[0]?.clientY ?? null;
    };
    const onTouchMove = (e: TouchEvent) => {
      const y = e.touches[0]?.clientY;
      if (touchY !== null && y !== undefined && y > touchY && root.scrollTop <= TOP_SLACK) load();
    };
    root.addEventListener("scroll", onScroll, { passive: true });
    root.addEventListener("wheel", onWheel, { passive: true });
    root.addEventListener("touchstart", onTouchStart, { passive: true });
    root.addEventListener("touchmove", onTouchMove, { passive: true });
    return () => {
      root.removeEventListener("scroll", onScroll);
      root.removeEventListener("wheel", onWheel);
      root.removeEventListener("touchstart", onTouchStart);
      root.removeEventListener("touchmove", onTouchMove);
    };
  }, [scrollRef]);

  // 一页没铺满视口时列表根本滚不动，上面的滚动触发永远不来：隐藏工具调用后，
  // 最后 40 条可能只剩几行字（一条 204 条消息的线程就卡在了首屏）。那就接着往前
  // 取，直到列表能滚、或者历史取完。
  //
  // 前提是**已经有东西画出来了**：消息要等流把当前状态送到才铺（长对话上是 8–12 s），
  // 这段时间列表是空的、当然「铺不满」，照此取下去会在等待期间把整段历史一页一页
  // 拉下来（每页 0.35 MB，一页回来 `win` 变了又取下一页），而且这些页此刻一条也
  // 看不到。
  useEffect(() => {
    const root = scrollRef.current;
    if (!root || !win.hasMore || win.isLoadingMore) return;
    if (win.items.length === 0) return;
    if (root.scrollHeight > root.clientHeight + TOP_SLACK) return;
    void win.loadMore();
  }, [scrollRef, win, win.hasMore, win.isLoadingMore, win.items.length]);

  if (!win.hasMore && !win.isLoadingMore) return null;
  return (
    <div data-testid="history-top" className="py-2 text-center text-xs text-fg-muted">
      {win.isLoadingMore ? (
        t("history.loadingOlder")
      ) : (
        // 滚动之外的兜底：点一下也能取。
        <button
          type="button"
          onClick={() => void win.loadMore()}
          className="rounded px-1.5 py-0.5 hover:bg-muted hover:text-secondary-foreground focus-visible:ring-2 focus-visible:ring-line-strong focus-visible:outline-none"
        >
          {t("history.scrollForOlder")}
        </button>
      )}
    </div>
  );
}
