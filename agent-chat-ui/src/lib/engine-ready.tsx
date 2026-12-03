"use client";

/**
 * 分析引擎（agent）与结果查看器（viewer）的就绪状态（「界面优先」启动）。
 *
 * 桌面版外壳在界面服务一就绪就显示主界面，引擎与查看器还在后台启动：这段时间界面不该报错，
 * 也不该永远转圈，而是显示一个平静的等待状态，就绪后自动恢复。
 *
 *   - 桌面外壳：读外壳的运行时状态，并订阅它的就绪通知（不轮询）。
 *   - 其他情形（浏览器直接访问、旧版外壳）：对 /ok 做带退避的轮询，通了即停。
 *
 * 没有 Provider 时（组件单测）视为就绪，行为与此前完全一致。
 */
import { createContext, useContext, useEffect, useMemo, useState, type ReactNode } from "react";

import { ModelFirstRunGate } from "@/components/settings/ModelFirstRunGate";
import { getDesktopShell, type ShellServiceState } from "@/lib/desktop-shell";
import { resolveBrowserApiBase } from "@/lib/backend-url";

/** checking：还没问到；waiting：引擎在启动；failed：外壳报告引擎启动失败；ready：可用 */
export type EngineState = "checking" | "waiting" | "failed" | "ready";

export interface EngineReady {
  engine: EngineState;
  /** 结果查看器可用（没有信息时按可用算：浏览器访问时界面看不到它的状态） */
  viewerReady: boolean;
}

const READY: EngineReady = { engine: "ready", viewerReady: true };
const EngineReadyContext = createContext<EngineReady>(READY);

export function useEngineReady(): EngineReady {
  return useContext(EngineReadyContext);
}

/** 轮询间隔（毫秒）：先密后疏，封顶 5 秒 */
export function probeDelay(attempt: number): number {
  return Math.min(5000, 500 * 2 ** Math.min(attempt, 4));
}

export function fromServices(services: ShellServiceState[] | undefined): EngineReady {
  if (!services?.length) return READY; // 旧版外壳没有服务状态：不拦
  const agent = services.find((s) => s.name === "agent")?.state;
  const viewer = services.find((s) => s.name === "viewer")?.state;
  return {
    engine: agent === "ok" ? "ready" : agent === "failed" ? "failed" : "waiting",
    viewerReady: viewer === undefined || viewer === "ok",
  };
}

async function probeAgent(): Promise<boolean> {
  const base = resolveBrowserApiBase();
  try {
    const res = await fetch(`${base}${base ? "/ok" : "/api/ok"}`, { cache: "no-store" });
    return res.ok;
  } catch {
    return false;
  }
}

export function EngineReadyProvider({ children }: { children: ReactNode }) {
  const [value, setValue] = useState<EngineReady>({ engine: "checking", viewerReady: true });

  useEffect(() => {
    let cancelled = false;
    const shell = getDesktopShell();
    if (shell?.onServicesChanged && shell.runtimeStatus) {
      const off = shell.onServicesChanged((s) => !cancelled && setValue(fromServices(s)));
      shell
        .runtimeStatus()
        .then((st) => !cancelled && setValue((cur) => (cur.engine === "checking" ? fromServices(st.services) : cur)))
        .catch(() => !cancelled && setValue(READY));
      return () => {
        cancelled = true;
        off();
      };
    }
    let timer: ReturnType<typeof setTimeout> | undefined;
    const tick = async (attempt: number) => {
      const ok = await probeAgent();
      if (cancelled) return;
      if (ok) {
        setValue(READY);
        return;
      }
      setValue({ engine: "waiting", viewerReady: true });
      timer = setTimeout(() => void tick(attempt + 1), probeDelay(attempt));
    };
    void tick(0);
    return () => {
      cancelled = true;
      if (timer) clearTimeout(timer);
    };
  }, []);

  const memo = useMemo(() => value, [value.engine, value.viewerReady]); // eslint-disable-line react-hooks/exhaustive-deps
  return (
    <EngineReadyContext.Provider value={memo}>
      <ModelFirstRunGate engineReady={memo.engine === "ready"}>{children}</ModelFirstRunGate>
    </EngineReadyContext.Provider>
  );
}
