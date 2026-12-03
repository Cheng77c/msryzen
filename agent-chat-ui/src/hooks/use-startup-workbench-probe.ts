/**
 * 桌面启动记录用的工作台探测。工作台在工作区坞里，坞默认关着，面板从不挂载，
 * 工具列表和画布就永远不会自己加载、不会报到，`workbench_ready` 也就出不来。
 * 外壳始终挂着，在这里首次渲染时替它们探一次（只在桌面外壳里，只一次）：
 * 请求一律等 ui_interactive 报出之后再发（DEC-020：预取放在可交互之后）；空画布的报到不是请求，不用等。
 * - 工具列表：照常 loadRegistry（面板之后再用就是缓存）；
 * - 画布：没有会话 id 时就是空画布，直接报到并标 no_thread；有会话 id 时读一次画布文档。
 */
"use client";

import { useEffect, useRef } from "react";

import { getDesktopShell } from "@/lib/desktop-shell";
import { fetchGraphDoc } from "@/lib/graph-doc";
import { reportStartupItem, whenUiInteractive } from "@/lib/startup-marks";
import { loadRegistry } from "@/lib/tool-registry/registry";

let probed = false;

export function useStartupWorkbenchProbe(threadId: string | null): void {
  const latest = useRef(threadId);
  latest.current = threadId;
  useEffect(() => {
    if (probed || !getDesktopShell()?.markStartup) return;
    probed = true;
    if (!threadId) reportStartupItem("canvas", true, "no_thread");
    void whenUiInteractive().then(() => {
      const tid = latest.current;
      void loadRegistry(tid);
      if (tid) void fetchGraphDoc(tid).then((r) => reportStartupItem("canvas", !r.failed));
    });
  }, [threadId]);
}
