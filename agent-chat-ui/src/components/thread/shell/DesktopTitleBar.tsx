"use client";

import { useEffect, useState } from "react";

import { MsryzenMark } from "@/components/brand";
import { getDesktopShell, type DesktopShell } from "@/lib/desktop-shell";


/** 桌面外壳里才有的值；服务端渲染与浏览器里都是 null。挂载后再读，避免 hydration 不一致。 */
export function useDesktopShell(): DesktopShell | null {
  const [shell, setShell] = useState<DesktopShell | null>(null);
  useEffect(() => setShell(getDesktopShell()), []);
  return shell;
}

/**
 * 全局挂一次（layout）：给 <html> 打上桌面标记（标题栏占位、控件不可选中等样式据此生效），
 * 禁止 Ctrl+滚轮缩放页面，并在没有完整标题栏的页面（设置向导等）补一条可拖动的窄条。
 */
export function DesktopChrome() {
  const shell = useDesktopShell();
  useEffect(() => {
    if (!shell) return;
    const root = document.documentElement;
    root.dataset.desktop = "1";
    if (shell.mica) root.dataset.mica = "1";
    root.style.setProperty("--titlebar-h", `${shell.titlebarHeight}px`);
    // 页面缩放交给应用自己的「界面缩放」：Ctrl+滚轮不再缩放页面
    const onWheel = (e: WheelEvent) => {
      if (e.ctrlKey) e.preventDefault();
    };
    window.addEventListener("wheel", onWheel, { passive: false });
    return () => window.removeEventListener("wheel", onWheel);
  }, [shell]);
  if (!shell) return null;
  return (
    <div
      data-testid="desktop-titlebar-strip"
      className="desktop-titlebar desktop-strip fixed inset-x-0 top-0 z-[99] flex select-none items-center gap-2 pl-3"
      style={{
        height: "var(--titlebar-h, 36px)",
      }}
    >
      <MsryzenMark className="size-[18px] shrink-0" />
      <span className="text-[12px] font-semibold tracking-wide">MSRyzen</span>
    </div>
  );
}

/**
 * 融合式标题栏：不再画面包屑（品牌在侧栏顶部、对话标题在对话头），只剩一层透明的拖拽层，
 * 横跨侧栏与对话区，高度沿用 `--titlebar-h`（36px，与主进程 titleBarOverlay 一致）。
 * 它压在页面内容**下面**（-z-10）：拖拽区域只看几何范围，不看层叠，而内容在上才能正常接收点击——
 * 按钮等控件再用 no-drag 从拖拽区里挖出去（globals.css）。挂载时给 <html> 打 `data-titlebar-full`：全局那条窄条据此让位，页面占位与 no-drag 规则
 * 也据此生效（globals.css）。右侧系统窗口按钮的避让由 `--titlebar-inset` 提供。
 */
export function DesktopTitleBar() {
  useEffect(() => {
    document.documentElement.dataset.titlebarFull = "1";
    return () => {
      delete document.documentElement.dataset.titlebarFull;
    };
  }, []);
  return (
    <div
      data-testid="desktop-titlebar"
      aria-hidden="true"
      className="desktop-titlebar desktop-titlebar-full fixed inset-x-0 top-0 -z-10 select-none"
      style={{ height: "var(--titlebar-h, 36px)" }}
    />
  );
}
