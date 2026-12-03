"use client";

/**
 * 终端标签页（设计稿 §7）。v1 **只读**展示 agent 自己的会话。
 *
 * 输出区复用 `jobs-panel/log-terminal.tsx`（带搜索 / 复制 / 跳到底部，本来就是
 * 只读日志视图，一行都不用改）。**注意它在 `thread/jobs-panel/`，不是计划卡里
 * 写的 `panels/jobs-panel/`。**
 *
 * 多会话用标签内的次级选择器，不往坞标签条上加（设计稿 §7）。选中哪个会话进
 * URL 的 `ws.terminal.session`，刷新与分享都回得到同一个。
 *
 * 会话状态的来源与它够不着的那部分，见 `lib/terminal-sessions.ts` 的文件头。
 * 历史不再指望直播消息里有全部：打开标签时按 `tool=terminal` 懒加载
 * （`lib/useTerminalHistory.ts`），直播消息续接。
 */
import { useMemo } from "react";

import { useM10bT, type M10bKey } from "@/i18n/m10b";
import { cn } from "@/lib/utils";
import { useStreamContext } from "@/providers/Stream";

import { LogTerminal } from "../../jobs-panel/log-terminal";
import type { DockTabProps } from "../dock-types";
import {
  deriveTerminalSessions,
  mergeTerminalMessages,
  type TerminalSessionState,
} from "./lib/terminal-sessions";
import { useTerminalHistory } from "./lib/useTerminalHistory";

const STATE_LABEL: Record<TerminalSessionState, M10bKey> = {
  open: "terminal.state.open",
  exited: "terminal.state.exited",
  closed: "terminal.state.closed",
};

export function TerminalTab({ threadId, active, params, setParams }: DockTabProps) {
  const t = useM10bT();
  const stream = useStreamContext();
  // 聊天只持有消息尾部：打开标签时懒加载终端相关的历史，再用直播消息续接。
  const history = useTerminalHistory(threadId, active);
  const sessions = useMemo(
    () => deriveTerminalSessions(mergeTerminalMessages(history.messages, stream.messages)),
    [history.messages, stream.messages],
  );

  // 深链指的会话没了（清理过历史、或链接来自别的线程）就退回最近那个，
  // 而不是渲染一块空白。
  const selected =
    sessions.find((session) => session.sessionId === params.session) ??
    sessions[0];

  if (!selected && history.loading) {
    return (
      <div
        data-testid="terminal-loading"
        className="text-muted-foreground flex flex-1 items-center justify-center p-6 text-xs"
      >
        {t("terminal.loading")}
      </div>
    );
  }

  if (!selected) {
    return (
      <div
        data-testid="terminal-empty"
        className="flex flex-1 flex-col items-center justify-center gap-1 p-6 text-center"
      >
        <p className="text-foreground text-sm">{t("terminal.empty")}</p>
        <p className="text-muted-foreground max-w-sm text-xs">
          {t("terminal.emptyHint")}
        </p>
      </div>
    );
  }

  return (
    <div className="flex min-h-0 flex-1 flex-col gap-2 p-2">
      {sessions.length > 1 ? (
        <div
          role="tablist"
          aria-label={t("terminal.sessionAria")}
          className="flex shrink-0 flex-wrap gap-1"
        >
          {sessions.map((session) => {
            const active = session.sessionId === selected.sessionId;
            return (
              <button
                key={session.sessionId}
                type="button"
                role="tab"
                aria-selected={active}
                data-testid={`terminal-session-${session.sessionId}`}
                onClick={() => setParams({ session: session.sessionId })}
                className={cn(
                  "rounded-md border px-2 py-1 font-mono text-[11px] transition-colors",
                  active
                    ? "border-[var(--brand)] bg-[var(--brand)]/10 text-foreground font-semibold"
                    : "border-border text-muted-foreground hover:bg-muted",
                )}
              >
                {session.sessionId}
              </button>
            );
          })}
        </div>
      ) : null}

      <div
        data-testid="terminal-header"
        data-state={selected.state}
        className="text-muted-foreground shrink-0 text-[11px]"
      >
        <span className="text-foreground font-mono">{selected.sessionId}</span>
        {selected.command ? (
          <>
            <span className="mx-1.5">·</span>
            <span>{t("terminal.command")}</span>
            <code className="text-foreground ml-1 font-mono break-all">
              {selected.command}
            </code>
          </>
        ) : null}
        <span className="mx-1.5">·</span>
        {/* 状态给文字，不给色点：色点在灰度与色觉障碍下都读不出来。 */}
        <span className="text-foreground">{t(STATE_LABEL[selected.state])}</span>
      </div>

      <LogTerminal
        logs={selected.lines}
        fill
      />

      <p className="text-muted-foreground shrink-0 text-[11px]">
        {t("terminal.readOnly")}
        {selected.state === "open" ? (
          <span className="ml-1">{t("terminal.stateUnknownHint")}</span>
        ) : null}
      </p>
    </div>
  );
}
