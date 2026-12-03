// 外壳的唯一宽度预算：四条轨道怎么切、预算不够时按什么顺序退让、拖动上限。
// 这里全是纯函数断言；真浏览器那一层由 scripts/e2e/workbench_e2e/layout_matrix.py 盯。
import { describe, expect, it } from "vitest";

import {
  CHAT_MIN_REM,
  DOCK_MIN_REM,
  SIDEBAR_REM,
  resolveShellLayout,
  type ShellLayoutInput,
} from "./useShellLayout";

const base: ShellLayoutInput = {
  viewportWidth: 1920,
  rootFontSize: 16,
  isLargeScreen: true,
  sidebarOpen: true,
  dockOpen: true,
  dockFrac: 0.5,
};

const resolve = (over: Partial<ShellLayoutInput> = {}) =>
  resolveShellLayout({ ...base, ...over });

describe("resolveShellLayout", () => {
  it("坞关着时只有侧栏与聊天两条轨道有宽", () => {
    const l = resolve({ dockOpen: false });
    expect(l.gridTemplateColumns).toBe(
      "var(--sidebar-w) minmax(min(var(--chat-min), 100%), 1fr) 0px 0px",
    );
    expect(l.sidebarPx).toBe(248);
    expect(l.splitterPx).toBe(0);
    expect(l.dockPx).toBe(0);
    expect(l.overlay).toBe(false);
    expect(l.sidebarMustYield).toBe(false);
  });

  it("侧栏收起来它那条轨道就是 0", () => {
    const l = resolve({ sidebarOpen: false });
    expect(l.sidebarPx).toBe(0);
    expect(l.gridTemplateColumns.startsWith("0px ")).toBe(true);
  });

  it("< lg 的视口没有侧栏轨道（那时它是抽屉）", () => {
    expect(resolve({ isLargeScreen: false, viewportWidth: 900 }).sidebarPx).toBe(
      0,
    );
  });

  it("坞宽按比例给，四条轨道都是 CSS 表达式（服务端渲染不会算错一个像素）", () => {
    const l = resolve();
    expect(l.dockPx).toBe(960);
    expect(l.gridTemplateColumns).toBe(
      "var(--sidebar-w) minmax(min(var(--chat-min), 100%), 1fr) var(--splitter-w) " +
        "clamp(var(--dock-min), calc(var(--dock-frac) * 100vw), " +
        "max(var(--dock-min), calc(100vw - var(--sidebar-w) - var(--splitter-w) - var(--chat-min))))",
    );
    expect(l.cssVars).toMatchObject({
      "--sidebar-w": "15.5rem",
      "--chat-min": "32.5rem",
      "--dock-min": "22.5rem",
      "--splitter-w": "0.375rem",
      "--dock-frac": "0.5",
    });
  });

  it("视口还没量到时不退让——宽度全交给 CSS 的 clamp", () => {
    const l = resolve({ viewportWidth: 0 });
    expect(l.overlay).toBe(false);
    expect(l.sidebarMustYield).toBe(false);
    expect(l.gridTemplateColumns).toContain("clamp(var(--dock-min)");
  });

  it("拖动上限由预算算出：再宽一像素聊天列就低于下限", () => {
    const l = resolve();
    expect(l.dockMaxPx).toBe(1920 - 248 - 6 - 520);
    expect(1920 - 248 - 6 - l.dockMaxPx).toBe(l.chatMinPx);
  });

  it("比例给得再大，坞也被上限挡住——聊天列永远不低于下限", () => {
    const l = resolve({ dockFrac: 0.9 });
    expect(l.dockPx).toBe(l.dockMaxPx);
    expect(1920 - l.sidebarPx - l.splitterPx - l.dockPx).toBe(l.chatMinPx);
  });

  it("比例给得再小，坞也不低于自己的下限", () => {
    const l = resolve({ dockFrac: 0.01 });
    expect(l.dockPx).toBe(l.dockMinPx);
    expect(l.dockMinPx).toBe(360);
  });

  // ── 退让顺序 ────────────────────────────────────────────────────────────
  it("退让第一步：视口 − 侧栏 − 坞下限 < 聊天下限 → 先折叠侧栏", () => {
    // 1120 < 248 + 6 + 360 + 520 = 1134
    const l = resolve({ viewportWidth: 1120 });
    expect(l.sidebarMustYield).toBe(true);
  });

  it("侧栏已经收起来了，「容不下侧栏」这个信号仍然成立——它不看当前状态", () => {
    const l = resolve({ viewportWidth: 1120, sidebarOpen: false });
    expect(l.sidebarMustYield).toBe(true);
    // 收起之后预算够用了，所以不该退到覆盖层
    expect(l.overlay).toBe(false);
    expect(l.dockPx).toBe(Math.round(0.5 * 1120)); // 比例还够用，没撞上限
    expect(l.dockMaxPx).toBe(1120 - 6 - 520);
  });

  it("用户又把侧栏开回来：退让第二步，坞切覆盖层", () => {
    const l = resolve({ viewportWidth: 1120, sidebarOpen: true });
    expect(l.overlay).toBe(true);
    expect(l.dockPx).toBe(0);
    expect(l.splitterPx).toBe(0);
    expect(l.gridTemplateColumns).toBe(
      "var(--sidebar-w) minmax(min(var(--chat-min), 100%), 1fr) 0px 0px",
    );
    // 覆盖层让开侧栏，侧栏里的新建 / 设置入口仍够得着
    expect(l.overlayLeftPx).toBe(248);
  });

  it("窄到连收起侧栏都救不回来：直接覆盖层，且让开折叠轨那条沟", () => {
    // 880 < 6 + 360 + 520 = 886
    const l = resolve({ viewportWidth: 880, isLargeScreen: false });
    expect(l.overlay).toBe(true);
    expect(l.sidebarMustYield).toBe(false); // 侧栏本来就不在栅格里，收它没用
    expect(l.overlayLeftPx).toBe(88); // 5.5rem：折叠态对话头左侧的两个按钮还露在外面
  });

  it("恰好够用的那一格不退让", () => {
    const l = resolve({ viewportWidth: 1134 });
    expect(l.sidebarMustYield).toBe(false);
    expect(l.overlay).toBe(false);
    expect(l.dockPx).toBe(360);
  });

  // ── 界面缩放 ────────────────────────────────────────────────────────────
  it("根字号变大，三个最小宽跟着一起变（rem 的意义）", () => {
    const l = resolve({ rootFontSize: 18 });
    expect(l.chatMinPx).toBe(CHAT_MIN_REM * 18);
    expect(l.dockMinPx).toBe(DOCK_MIN_REM * 18);
    expect(l.sidebarPx).toBe(SIDEBAR_REM * 18);
  });

  it("125% 缩放下 1366 的屏就容不下侧栏了——退让按同一套规则走", () => {
    const l = resolve({ viewportWidth: 1366, rootFontSize: 20 });
    expect(l.sidebarMustYield).toBe(true);
  });

  it("聊天那条轨道把下限写进栅格，但不会在比下限还窄的视口上撑出横向滚动", () => {
    expect(resolve().gridTemplateColumns).toContain(
      "minmax(min(var(--chat-min), 100%), 1fr)",
    );
  });
});
