"use client";

import { useEffect, useMemo, useState } from "react";

import { useViewportWidth } from "@/hooks/use-viewport";

import { UI_SCALE_EVENT } from "../../settings/ui-scale";

/**
 * 外壳的**唯一**宽度预算。
 *
 * 改造前三层各算各的：外层栅格按 `1fr 6px {坞宽}px` 分配，聊天列自己再减一遍
 * 侧栏的 248px（`marginLeft` + `calc(100% - 248px)`），侧栏又是绝对定位不占位。
 * 三份算术互不知情，坞拖到上限时聊天列只剩 414px，正文被裁掉（见轨道报告 §1）。
 *
 * 现在只有这一处把视口切成四条轨道：侧栏 · 聊天 · 分隔条 · 坞。谁也不许再自己
 * 算宽度。尺寸一律以 rem 记，乘当前根字号得像素——这样「界面缩放」一改，最小宽
 * 跟着一起变（设计目标 4）。
 */

/** 侧栏宽（248px @ 16px 根字号）。 */
export const SIDEBAR_REM = 15.5;
/** 聊天列的下限：低于它正文就开始难读（520px @ 16px）。 */
export const CHAT_MIN_REM = 32.5;
/** 坞的下限（360px @ 16px）。 */
export const DOCK_MIN_REM = 22.5;
/** 聊天列与坞之间的分隔条。 */
export const SPLITTER_REM = 0.375;
/**
 * 坞切覆盖层时给左边留出的一条沟：折叠态下对话头左侧的两个按钮（展开侧栏 / 新建对话）
 * 就挂在那里，盖住它们等于让用户没有任何入口（fe-i18n §3.1 的教训）。
 */
export const RAIL_GUTTER_REM = 5.5;

/** 坞宽按视口比例记，不按像素——换台电脑、换个缩放都还是同一个观感。 */
export const DOCK_DEFAULT_FRAC = 0.5;
export const DOCK_FRAC_MIN = 0.15;
export const DOCK_FRAC_MAX = 0.9;

export interface ShellLayoutInput {
  viewportWidth: number;
  /** 1rem 是多少像素（= 根字号，受「界面缩放」影响）。 */
  rootFontSize: number;
  /** ≥ lg 才有侧栏；再窄侧栏是抽屉，不占栅格。 */
  isLargeScreen: boolean;
  sidebarOpen: boolean;
  dockOpen: boolean;
  /** 用户记下的坞宽偏好（占视口的比例）。 */
  dockFrac: number;
}

export interface ShellLayout {
  sidebarPx: number;
  splitterPx: number;
  /** 坞在栅格里占的宽；覆盖层模式下是 0（它不再与聊天分享横向空间）。 */
  dockPx: number;
  dockMinPx: number;
  /** 拖动上限：再宽就会把聊天列压到 `CHAT_MIN_REM` 以下。 */
  dockMaxPx: number;
  chatMinPx: number;
  /** 预算不够，坞改成盖住聊天的覆盖层。 */
  overlay: boolean;
  /** 覆盖层的左边界：侧栏开着就让开侧栏，否则让开折叠轨那条沟。 */
  overlayLeftPx: number;
  /** 摆在栅格上的 CSS 变量（全是 rem / 无单位数，与视口无关，服务端渲染安全）。 */
  cssVars: Record<string, string>;
  /**
   * 预算已经容不下侧栏（**与侧栏当前开没开无关**）。外壳据此自动收起它——
   * 退让第一步。故意不看当前状态：看了的话用户手动开回来就会被立刻再收一次，
   * 变成跟用户对着干；这个信号只随视口 / 坞开关变化，所以「每一轮只让一次」
   * 的记号才留得住，用户坚持要侧栏时就轮到坞让路（`overlay`）。
   */
  sidebarMustYield: boolean;
  gridTemplateColumns: string;
}

function clamp(value: number, min: number, max: number): number {
  return Math.min(max, Math.max(min, value));
}

/**
 * 预算与退让顺序（设计目标 2）：视口 − 侧栏 − 坞下限 < 聊天下限时，
 * **先**自动折叠侧栏；折叠了仍不够（或用户又把侧栏开回来）才让坞切覆盖层。
 */
export function resolveShellLayout(input: ShellLayoutInput): ShellLayout {
  const { viewportWidth, rootFontSize, isLargeScreen, sidebarOpen, dockOpen } =
    input;
  const rem = (value: number) => value * rootFontSize;

  const chatMinPx = rem(CHAT_MIN_REM);
  const dockMinPx = rem(DOCK_MIN_REM);
  // 侧栏开着时会占的宽（< lg 时侧栏是抽屉，不占栅格）。
  const sidebarSlotPx = isLargeScreen ? rem(SIDEBAR_REM) : 0;
  const sidebarPx = sidebarOpen ? sidebarSlotPx : 0;
  const railGutterPx = rem(RAIL_GUTTER_REM);

  const sidebarTrack = sidebarOpen && isLargeScreen ? "var(--sidebar-w)" : "0px";

  if (!dockOpen) {
    return {
      sidebarPx,
      splitterPx: 0,
      dockPx: 0,
      dockMinPx,
      dockMaxPx: Math.max(dockMinPx, viewportWidth - sidebarPx - chatMinPx),
      chatMinPx,
      overlay: false,
      overlayLeftPx: Math.max(sidebarPx, railGutterPx),
      sidebarMustYield: false,
      cssVars: CSS_VARS,
      gridTemplateColumns: columns(sidebarTrack, "0px", "0px"),
    };
  }

  const splitterPx = rem(SPLITTER_REM);
  const roomNow = viewportWidth - sidebarPx - splitterPx;
  const roomCollapsed = viewportWidth - splitterPx;

  // 视口还没量到（服务端渲染与客户端首帧）：一律按「放得下」处理，宽度交给
  // CSS 的 clamp 去算；量到之后退让该怎么走再由下面这几个判据说了算。
  const measured = viewportWidth > 0;
  const shortNow = measured && roomNow - dockMinPx < chatMinPx;
  const shortCollapsed = measured && roomCollapsed - dockMinPx < chatMinPx;
  const shortWithSidebar =
    measured &&
    viewportWidth - sidebarSlotPx - splitterPx - dockMinPx < chatMinPx;

  const dockMaxPx = Math.max(dockMinPx, roomNow - chatMinPx);
  const dockPx = shortNow
    ? 0
    : Math.round(clamp(input.dockFrac * viewportWidth, dockMinPx, dockMaxPx));

  // 预算上限写成 CSS：视口减去侧栏、分隔条与聊天列的下限。
  const dockTrack = shortNow
    ? "0px"
    : `clamp(var(--dock-min), calc(var(--dock-frac) * 100vw), ` +
      `max(var(--dock-min), calc(100vw - ${sidebarTrack} - var(--splitter-w) - var(--chat-min))))`;

  return {
    sidebarPx,
    splitterPx: shortNow ? 0 : splitterPx,
    dockPx,
    dockMinPx,
    dockMaxPx,
    chatMinPx,
    overlay: shortNow,
    overlayLeftPx: Math.max(sidebarPx, railGutterPx),
    sidebarMustYield: shortWithSidebar && !shortCollapsed && sidebarSlotPx > 0,
    cssVars: { ...CSS_VARS, "--dock-frac": String(input.dockFrac) },
    gridTemplateColumns: columns(
      sidebarTrack,
      shortNow ? "0px" : "var(--splitter-w)",
      dockTrack,
    ),
  };
}

/**
 * 四条轨道，**全部用 CSS 表达式写**，一个像素数字都不进这个字符串。
 *
 * 这不是洁癖：把算好的像素写进行内样式，服务端就得按一个假想视口去算，而
 * React 在 hydration 时不修属性不匹配——那份陈旧的宽度会一直挂在页面上（见
 * `useViewportWidth` 的注释）。写成 `100vw` / `rem` 的表达式，浏览器在首帧
 * 自己就算对了，服务端与客户端渲染出的字符串也完全一样。
 *
 * 聊天那条写成 `minmax(min(var(--chat-min), 100%), 1fr)`：下限在栅格里声明出来
 * 好让 DevTools 一眼看见，`min(…, 100%)` 则保证比下限还窄的视口不会被一条硬
 * 轨道撑出横向滚动。坞那条 `clamp(下限, 比例·100vw, 预算上限)`——`clamp` 在
 * 上限小于下限时取下限，那种「连下限都放不下」的局面由覆盖层接手。
 */
function columns(sidebar: string, splitter: string, dock: string): string {
  return `${sidebar} minmax(min(var(--chat-min), 100%), 1fr) ${splitter} ${dock}`;
}

const CSS_VARS: Record<string, string> = {
  "--sidebar-w": `${SIDEBAR_REM}rem`,
  "--chat-min": `${CHAT_MIN_REM}rem`,
  "--dock-min": `${DOCK_MIN_REM}rem`,
  "--splitter-w": `${SPLITTER_REM}rem`,
};

/** 当前根字号（像素）。读实际计算值，而不是假定 16——浏览器默认字号是用户设置。 */
function useRootFontSize(): number {
  const [size, setSize] = useState(16);
  useEffect(() => {
    const read = () => {
      const parsed = Number.parseFloat(
        window.getComputedStyle(document.documentElement).fontSize,
      );
      setSize(Number.isFinite(parsed) && parsed > 0 ? parsed : 16);
    };
    read();
    window.addEventListener("resize", read, { passive: true });
    window.addEventListener(UI_SCALE_EVENT, read);
    return () => {
      window.removeEventListener("resize", read);
      window.removeEventListener(UI_SCALE_EVENT, read);
    };
  }, []);
  return size;
}

export function useShellLayout(input: {
  isLargeScreen: boolean;
  sidebarOpen: boolean;
  dockOpen: boolean;
  dockFrac: number;
}): ShellLayout {
  const viewportWidth = useViewportWidth();
  const rootFontSize = useRootFontSize();
  const { isLargeScreen, sidebarOpen, dockOpen, dockFrac } = input;
  return useMemo(
    () =>
      resolveShellLayout({
        viewportWidth,
        rootFontSize,
        isLargeScreen,
        sidebarOpen,
        dockOpen,
        dockFrac,
      }),
    [viewportWidth, rootFontSize, isLargeScreen, sidebarOpen, dockOpen, dockFrac],
  );
}
