/**
 * m10-b 轨道新增的界面文案，**暂放**在这里。
 *
 * 与 `settings-shell.ts` 同一个理由，原样复述一遍免得下一个人再推一次：
 * 轨道卡把 `zh.ts` / `en.ts` 留给集成负责人串行修改（本轨道与 settings-shell
 * 并行，同时改必冲突）；但 `TranslationKey` 就是 `keyof typeof zh`，一个不在
 * 主词典里的键连 `tsc` 都过不去，而 `drift.test.ts` 又禁止 `src/**` 出现中文
 * 界面字面量——两条合起来使「新壳子要新文案」与「不碰主词典」互斥。
 *
 * 折中：新键先住在这个只属于本轨道的文件里。`drift.test.ts` 的 `skipped()` 对
 * `i18n/` 前缀整目录放行，主词典的两个导出与键集合相等断言都不受影响；新文件
 * 与他人的改动也不可能冲突。集成时把下面这些折进 `zh.ts` / `en.ts`、把引用改回
 * `useT()`、删掉本文件即可——键名已按主词典的命名习惯取好。
 *
 * 注：`dock.tab.plan` 已在主词典里（`f04dd9b5` 加的），所以这里只有
 * `dock.tab.terminal`。
 */
"use client";

import { useLang } from "./index";

const zh = {
  // ── 坞标签 ──
  "dock.tab.terminal": "终端",

  // ── 计划标签页 ──
  "plan.empty": "本次对话还没有计划。",
  "plan.emptyHint": "agent 在需要分多步完成的任务里会列出计划，并随进度更新。",
  "plan.listAria": "计划清单",
  "plan.progress": "已完成",
  "plan.remaining": "未完成",
  "plan.note": "本次改动说明",
  "plan.current": "当前步骤",
  "plan.tray.title": "计划",
  "plan.status.pending": "待办",
  "plan.status.in_progress": "进行中",
  "plan.status.completed": "已完成",
  "plan.status.skipped": "已跳过",
  "plan.status.failed": "失败",
  "plan.status.blocked": "受阻",
  "plan.status.stopped": "已停止",
  "plan.status.waiting_background": "等待后台",
  "plan.status.waiting_approval": "等待审批",

  // ── 终端标签页 ──
  "terminal.loading": "正在加载终端历史。",
  "terminal.empty": "本次对话还没有终端会话。",
  "terminal.emptyHint": "agent 需要与程序交互时会开启终端会话，这里展示它的输出。",
  "terminal.sessionAria": "终端会话",
  "terminal.readOnly": "只读展示 agent 的会话，暂不支持直接输入。",
  "terminal.command": "命令",
  "terminal.state.open": "已开启",
  "terminal.state.exited": "命令已退出",
  "terminal.state.closed": "已关闭",
  "terminal.stateUnknownHint": "会话是否仍在运行以 agent 的下一次读取为准。",

  // ── 声明式组件目录 ──
  "block.fallbackTitle": "结果无法按预期展示",
  "block.fallbackUnknown": "前端没有这个展示组件，可能是版本不一致。",
  "block.fallbackInvalid": "结果的数据不符合该组件的预期格式。",
  "block.rawToggle": "查看原始结果",
  "block.truncated": "仅显示前若干行",
  "block.emptyTable": "无数据行。",
  "block.openViewer": "打开可视化",
  "block.viewerFallback": "可视化链接不可用。",
  "block.intent.info": "提示",
  "block.intent.warn": "注意",
  "block.intent.error": "错误",
  "block.intent.success": "完成",

  // ── 对话菜单与清理历史（D33）──
  "thread.menu": "更多",
  "thread.prune": "清理历史记录",
  "thread.pruneTitle": "清理本次对话的历史记录",
  "thread.pruneBody":
    "将删除本次对话的中间检查点，仅保留最新状态。消息内容保留，但较早的消息将无法再编辑。此操作不可撤销。",
  "thread.pruneConfirm": "确认清理",
  "thread.pruneCancel": "取消",
  "thread.pruning": "正在清理…",
  "thread.pruneDone": "已清理历史记录。",
  "thread.pruneUnsupported": "当前部署不支持清理历史记录。",
  "thread.pruneFailed": "清理失败。",
  "thread.pruneNoThread": "请先开始一次对话。",
} as const;

export type M10bKey = keyof typeof zh;

const en: Record<M10bKey, string> = {
  "dock.tab.terminal": "Terminal",

  "plan.empty": "No plan for this conversation yet.",
  "plan.emptyHint":
    "The agent lists a plan for tasks that take several steps, and updates it as it goes.",
  "plan.listAria": "Plan steps",
  "plan.progress": "Completed",
  "plan.remaining": "Outstanding",
  "plan.note": "Note on this change",
  "plan.current": "Current step",
  "plan.tray.title": "Plan",
  "plan.status.pending": "To do",
  "plan.status.in_progress": "In progress",
  "plan.status.completed": "Completed",
  "plan.status.skipped": "Skipped",
  "plan.status.failed": "Failed",
  "plan.status.blocked": "Blocked",
  "plan.status.stopped": "Stopped",
  "plan.status.waiting_background": "Waiting for background",
  "plan.status.waiting_approval": "Awaiting approval",

  "terminal.loading": "Loading terminal history.",
  "terminal.empty": "No terminal session in this conversation yet.",
  "terminal.emptyHint":
    "The agent opens a terminal session when it needs to interact with a program; its output appears here.",
  "terminal.sessionAria": "Terminal sessions",
  "terminal.readOnly":
    "A read-only view of the agent's session; typing into it is not supported yet.",
  "terminal.command": "Command",
  "terminal.state.open": "Opened",
  "terminal.state.exited": "Command exited",
  "terminal.state.closed": "Closed",
  "terminal.stateUnknownHint":
    "Whether the session is still running is only known from the agent's next read.",

  "block.fallbackTitle": "This result cannot be displayed as intended",
  "block.fallbackUnknown":
    "The front end has no such display component; the versions may differ.",
  "block.fallbackInvalid":
    "The result's data does not match what this component expects.",
  "block.rawToggle": "Show the raw result",
  "block.truncated": "showing the first rows only",
  "block.emptyTable": "No rows.",
  "block.openViewer": "Open the visualisation",
  "block.viewerFallback": "The visualisation link is unavailable.",
  "block.intent.info": "Note",
  "block.intent.warn": "Caution",
  "block.intent.error": "Error",
  "block.intent.success": "Done",

  "thread.menu": "More",
  "thread.prune": "Clear history",
  "thread.pruneTitle": "Clear this conversation's history",
  "thread.pruneBody":
    "This removes the intermediate checkpoints of this conversation and keeps only the latest state. Messages are kept, but earlier ones can no longer be edited. This cannot be undone.",
  "thread.pruneConfirm": "Clear",
  "thread.pruneCancel": "Cancel",
  "thread.pruning": "Clearing…",
  "thread.pruneDone": "History cleared.",
  "thread.pruneUnsupported": "This deployment does not support clearing history.",
  "thread.pruneFailed": "Could not clear the history.",
  "thread.pruneNoThread": "Start a conversation first.",
};

/** 用法与 `useT()` 一致，只是认的是上面这些键。 */
export function useM10bT(): (key: M10bKey) => string {
  const { lang } = useLang();
  return (key) => (lang === "en" ? en[key] : zh[key]);
}
