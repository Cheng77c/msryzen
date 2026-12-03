/**
 * L4-S6a UI strings: background jobs dock tab, legacy data cleanup dialog, and workspace UI.
 *
 * Kept separate from zh.ts and en.ts because both reached their size.json line caps;
 * copy follows TS-9 written style.
 */
"use client";

import { interpolate, useLang } from "./index";

const zh = {
  // Dock tab label
  "dock.tab.jobs": "后台作业",

  // Background jobs panel (L4 9.1)
  "jobs.title": "后台作业",
  "jobs.empty": "当前对话暂无后台作业。",
  "jobs.willWake": "完成后唤醒",
  "jobs.noWake": "不唤醒",
  "jobs.elapsed": "已运行 {time}",
  "jobs.kind.workflow": "工作流",
  "jobs.kind.conversion": "格式转换",
  "jobs.kind.autosearch": "自动研究",
  "jobs.kind.bash": "命令",
  "jobs.kind.subagent": "子代理",
  "jobs.kind.other": "作业",
  "jobs.state.QUEUED": "排队中",
  "jobs.state.RUNNING": "运行中",
  "jobs.state.NEEDS_DECISION": "待决定",
  "jobs.state.CANCEL_REQUESTED": "正在取消",
  "jobs.state.COMPLETED": "已完成",
  "jobs.state.FAILED": "失败",
  "jobs.state.CANCELLED": "已取消",
  "jobs.state.INTERRUPTED": "已中断",
  "jobs.state.PAUSED": "已暂停",
  "jobs.state.AWAITING_APPROVAL": "待批准",
  "jobs.state.unknown": "未知状态",
  "jobs.action.log": "日志",
  "jobs.action.closeLog": "关闭日志",
  "jobs.action.cancel": "取消",
  "jobs.cancel.confirm": "确认取消",
  "jobs.cancel.abort": "保留",
  "jobs.cancel.confirmPrompt": "确认取消「{label}」？取消后当前运行将停止。",
  "jobs.cancel.failed": "取消作业失败",
  "jobs.cancel.done": "已发送取消请求",
  "jobs.log.title": "作业日志 · {label}",
  "jobs.log.loading": "正在加载日志……",
  "jobs.log.empty": "暂无日志输出。",
  "jobs.log.error": "无法读取日志：{error}",
  "jobs.log.done": "作业已结束",

  // Legacy version data dialog (L4 9.4)
  "legacy.title": "检测到旧版本的数据",
  "legacy.body":
    "检测到旧版本的数据，新版本无法读取，界面不再显示其中的会话；删除后不可恢复，工作区中的文件不受影响。",
  "legacy.listLabel": "待清理的旧版本数据目录：",
  "legacy.versionRow": "版本 {version} · {size}",
  "legacy.versionUnknown": "版本未知",
  "legacy.action.delete": "删除",
  "legacy.action.defer": "暂不删除",
  "legacy.action.deleting": "正在删除……",
  "legacy.deleteFailed": "删除旧版本数据失败",
  "legacy.deleteDone": "已删除旧版本数据",

  // Workspace UI adjustments (L4 9.5)
  "workspace.locked": "会话开始后不能更换工作区",
  "composer.addDataDir": "添加数据目录",
  "composer.addDataDirDesc": "选择数据文件夹，登记供本次对话读取",

  // Foreground tool progress and subagent integration (L4 9.3)
  "toolProgress.subagentRound": "第 {round} 轮",
  "toolProgress.subagentRoundStep": "第 {round} 轮 · {step}",
  "toolProgress.workflowSteps": "已完成 {done}/{total} 步",
  "toolProgress.workflowStepsRunning": "已完成 {done}/{total} 步 · 进行中：{steps}",
  "toolProgress.backgrounded": "已转入后台",
  "toolProgress.viewInJobs": "查看后台作业",
  "subagentResult.readyToRegister": "已可注册，等待批准",
  "subagentResult.readyToRegisterNamed": "{tool}：已可注册，等待批准",
  "subagentResult.needsUser": "需要确认信息",
  "subagentResult.needsUserNamed": "{tool}：需要确认信息",
  "subagentResult.needsUserCount": "需要回答 {count} 个问题",
  "subagentResult.needsUserCountNamed": "{tool}：需要回答 {count} 个问题",
  "subagentResult.needsParent": "需要主代理继续处理",
  "subagentResult.needsParentNamed": "{tool}：需要主代理继续处理",
  "subagentResult.cannotIntegrate": "无法完成集成",
  "subagentResult.cannotIntegrateNamed": "{tool}：无法完成集成",
  "subagentResult.partial": "部分完成",
  "subagentResult.partialNamed": "{tool}：部分完成",
  "subagentResult.other": "子代理已结束（{status}）",
  "subagentResult.otherNamed": "{tool}：已结束（{status}）",
} as const;

export type JobsKey = keyof typeof zh;

const en: Record<JobsKey, string> = {
  "dock.tab.jobs": "Background jobs",

  "jobs.title": "Background jobs",
  "jobs.empty": "No background jobs in this conversation.",
  "jobs.willWake": "Wakes conversation",
  "jobs.noWake": "No wake",
  "jobs.elapsed": "Elapsed {time}",
  "jobs.kind.workflow": "Workflow",
  "jobs.kind.conversion": "Conversion",
  "jobs.kind.autosearch": "AutoSearch",
  "jobs.kind.bash": "Command",
  "jobs.kind.subagent": "Subagent",
  "jobs.kind.other": "Job",
  "jobs.state.QUEUED": "Queued",
  "jobs.state.RUNNING": "Running",
  "jobs.state.NEEDS_DECISION": "Needs decision",
  "jobs.state.CANCEL_REQUESTED": "Cancelling",
  "jobs.state.COMPLETED": "Completed",
  "jobs.state.FAILED": "Failed",
  "jobs.state.CANCELLED": "Cancelled",
  "jobs.state.INTERRUPTED": "Interrupted",
  "jobs.state.PAUSED": "Paused",
  "jobs.state.AWAITING_APPROVAL": "Awaiting approval",
  "jobs.state.unknown": "Unknown",
  "jobs.action.log": "Log",
  "jobs.action.closeLog": "Close log",
  "jobs.action.cancel": "Cancel",
  "jobs.cancel.confirm": "Confirm cancel",
  "jobs.cancel.abort": "Keep",
  "jobs.cancel.confirmPrompt": "Cancel \"{label}\"? The active run will stop.",
  "jobs.cancel.failed": "Could not cancel job",
  "jobs.cancel.done": "Cancellation requested",
  "jobs.log.title": "Job log · {label}",
  "jobs.log.loading": "Loading log…",
  "jobs.log.empty": "No log output yet.",
  "jobs.log.error": "Could not load log: {error}",
  "jobs.log.done": "Job finished",

  "legacy.title": "Legacy version data detected",
  "legacy.body":
    "Data from older versions was found. This version cannot read it and will not display those conversations. Deletion cannot be undone; files in workspaces are unaffected.",
  "legacy.listLabel": "Legacy data directories found:",
  "legacy.versionRow": "Version {version} · {size}",
  "legacy.versionUnknown": "Unknown version",
  "legacy.action.delete": "Delete",
  "legacy.action.defer": "Not now",
  "legacy.action.deleting": "Deleting…",
  "legacy.deleteFailed": "Could not delete legacy data",
  "legacy.deleteDone": "Legacy data deleted",

  "workspace.locked": "Workspace cannot be changed after the conversation has started",
  "composer.addDataDir": "Add data directory",
  "composer.addDataDirDesc": "Select a data folder to make available to this conversation",

  "toolProgress.subagentRound": "Round {round}",
  "toolProgress.subagentRoundStep": "Round {round} · {step}",
  "toolProgress.workflowSteps": "Completed {done}/{total} steps",
  "toolProgress.workflowStepsRunning": "Completed {done}/{total} steps · running: {steps}",
  "toolProgress.backgrounded": "Moved to background",
  "toolProgress.viewInJobs": "View in background jobs",
  "subagentResult.readyToRegister": "Ready to register, awaiting approval",
  "subagentResult.readyToRegisterNamed": "{tool}: ready to register, awaiting approval",
  "subagentResult.needsUser": "Confirmation required",
  "subagentResult.needsUserNamed": "{tool}: confirmation required",
  "subagentResult.needsUserCount": "Answers required for {count} question(s)",
  "subagentResult.needsUserCountNamed": "{tool}: answers required for {count} question(s)",
  "subagentResult.needsParent": "Main agent follow-up required",
  "subagentResult.needsParentNamed": "{tool}: main agent follow-up required",
  "subagentResult.cannotIntegrate": "Unable to integrate",
  "subagentResult.cannotIntegrateNamed": "{tool}: unable to integrate",
  "subagentResult.partial": "Partially completed",
  "subagentResult.partialNamed": "{tool}: partially completed",
  "subagentResult.other": "Subagent ended ({status})",
  "subagentResult.otherNamed": "{tool}: ended ({status})",
};

export type JobsT = (
  key: JobsKey,
  params?: Record<string, string | number>,
) => string;

export function isJobsKey(key: string): key is JobsKey {
  return key in zh;
}

export function currentUiLang(): "zh" | "en" {
  if (typeof window === "undefined") return "zh";
  try {
    return window.localStorage.getItem("td.lang") === "en" ? "en" : "zh";
  } catch {
    return "zh";
  }
}

export function workspaceLockedMessage(lang: "zh" | "en" = currentUiLang()): string {
  return (lang === "en" ? en : zh)["workspace.locked"];
}

export function useJobsT(): JobsT {
  const { lang } = useLang();
  const table: Record<JobsKey, string> = lang === "en" ? en : zh;
  return (key, params) => interpolate(table[key], params);
}
