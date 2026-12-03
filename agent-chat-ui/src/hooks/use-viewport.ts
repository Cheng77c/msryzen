/**
 * useViewportWidth — track window width with throttled resize listener.
 * Backing for the shell's width budget (`thread/shell/useShellLayout.ts`),
 * which decides when the dock stops sharing horizontal space with the chat.
 * That used to be a fixed 1280px breakpoint; it is a budget now.
 */
"use client";

import { useEffect, useState } from "react";

export function useViewportWidth(): number {
  // 0 = 还没量到。**服务端与客户端首帧必须给同一个值**：React 在 hydration 时
  // 不会为属性不匹配去改 DOM，服务端按假想视口算出来的那份行内样式会一直留在
  // 页面上，直到别的状态变化顺手把它带下来。本轨道实测过这一幕——1366 的屏上
  // 坞的轨道一直是按 1920 算出来的 960px（聊天列因此被挤到下限），改一次真实
  // 视口大小才会被纠正。
  const [width, setWidth] = useState(0);
  useEffect(() => {
    if (typeof window === "undefined") return;
    let raf = 0;
    const handler = () => {
      cancelAnimationFrame(raf);
      raf = requestAnimationFrame(() => setWidth(window.innerWidth));
    };
    handler();
    window.addEventListener("resize", handler, { passive: true });
    return () => {
      cancelAnimationFrame(raf);
      window.removeEventListener("resize", handler);
    };
  }, []);
  return width;
}
