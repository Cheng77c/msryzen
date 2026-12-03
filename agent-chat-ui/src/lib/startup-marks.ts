/**
 * 启动打点（桌面外壳）：把「界面可交互」「工作台就绪」两个只有前端知道的节点报给主进程，
 * 主进程把它们和自己的节点一起写进启动记录（desktop/STARTUP-MARKS.md）。
 *
 * - 可交互 = 对话列表首次加载成功（后端健康检查由主进程那边合并判定）。
 * - 工作台就绪 = 工具列表、画布文档、模板列表三项都首次加载成功，只报一次；任何一项失败不算就绪，
 *   并按项报一次失败节点。
 * - 模板列表平时只在打开「模板」页签时才请求；这里在 ui_interactive 报出之后补一次同样的请求来判定（模板接口较重，不能抢在可交互之前）。
 * - 浏览器里（没有桌面外壳）什么都不做，也不发请求。
 */
import { getDesktopShell } from "@/lib/desktop-shell";

export type StartupItem = "thread_list" | "tools" | "canvas" | "templates";
type Send = (node: string, item?: string, detail?: string) => Promise<unknown> | void;

const WORKBENCH_ITEMS = ["tools", "canvas", "templates"] as const;

export function createStartupTracker(send: Send | null, probeTemplates: () => Promise<boolean>) {
  const state: Partial<Record<(typeof WORKBENCH_ITEMS)[number], boolean>> = {};
  const failedReported = new Set<string>();
  let uiSent = false;
  let readySent = false;
  let probed = false;

  const emit = (node: string, item?: string, detail?: string) => {
    if (!send) return;
    try {
      void Promise.resolve(send(node, item, detail)).catch(() => undefined);
    } catch {
      /* 打点不能影响界面 */
    }
  };

  /** 模板接口较重：必须等 ui_interactive 已报出，才补发探测，免得拖慢可交互 */
  function maybeProbe(): void {
    if (!uiSent || probed || state.templates !== undefined) return;
    probed = true;
    probeTemplates().then((r) => report("templates", r), () => report("templates", false));
  }

  /** detail：没有打开会话时画布显示的是空画布，报到时带 "no_thread" */
  function report(item: StartupItem, ok: boolean, detail?: "no_thread"): void {
    if (!send) return;
    if (item === "thread_list") {
      if (ok && !uiSent) {
        uiSent = true;
        emit("ui_interactive");
        maybeProbe();
      }
      return;
    }
    if (ok && state[item] !== true) emit("workbench_item", item, detail);
    state[item] = ok;
    if (!ok && !failedReported.has(item)) {
      failedReported.add(item);
      emit("workbench_failed", item);
    }
    maybeProbe();
    if (!readySent && WORKBENCH_ITEMS.every((k) => state[k] === true)) {
      readySent = true;
      emit("workbench_ready");
    }
  }

  return { report };
}

async function fetchTemplates(): Promise<boolean> {
  try {
    const r = await fetch("/api/templates", { cache: "no-store" });
    return r.ok;
  } catch {
    return false;
  }
}

let uiInteractiveSent: () => void = () => undefined;
const uiInteractive = new Promise<void>((r) => {
  uiInteractiveSent = r;
});
/** ui_interactive 报出之后才 resolve：预取类请求（DEC-020）等它再发，免得抢在可交互之前 */
export function whenUiInteractive(): Promise<void> {
  return uiInteractive;
}

let shared: ReturnType<typeof createStartupTracker> | null = null;

/** 各加载点调用：一行 `reportStartupItem("tools", true)`；不在桌面外壳里就是空操作 */
export function reportStartupItem(item: StartupItem, ok: boolean, detail?: "no_thread"): void {
  try {
    if (!shared) {
      const mark = getDesktopShell()?.markStartup;
      shared = createStartupTracker(mark ? (n, i, d) => mark(n, i, d) : null, fetchTemplates);
    }
    shared.report(item, ok, detail);
    if (item === "thread_list" && ok) uiInteractiveSent();
  } catch {
    /* 打点不能影响界面 */
  }
}
