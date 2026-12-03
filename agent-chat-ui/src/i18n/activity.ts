/**
 * 对话运行状态（侧栏指示）与完成通知的界面文案。单独成片，理由同 `permissions.ts`：
 * 避开主词典的并行改动。
 */
"use client";

import { interpolate, useLang } from "./index";

const zh = {
  "activity.running": "运行中",
  "activity.approval": "待批准",
  "activity.error": "出错",
  "activity.unread": "有新结果",
  "activity.groupRunning": "组内有对话正在运行",
  "activity.groupUnread": "组内有新结果",
  "activity.doneAnon": "对话已完成",
  "activity.failedAnon": "对话出错",
  "activity.needsApprovalAnon": "对话需要批准",
  "activity.done": "「{title}」已完成",
  "activity.failed": "「{title}」出错",
  "activity.needsApproval": "「{title}」需要批准",
  "activity.autosearchDone": "AutoSearch 已完成",
  "activity.autosearchInterrupted": "AutoSearch 已中断",
  "activity.many": "{n} 个对话有新结果",
  "activity.view": "查看",
  "settings.notify.group": "通知",
  "settings.notify.system": "系统通知",
  "settings.notify.systemHint":
    "窗口不在前台时，对话运行结束、出错或需要批准会发送系统通知。首次开启时浏览器会请求通知权限。",
  "settings.notify.systemHintShell": "窗口不在前台时，对话运行结束、出错、需要批准或 AutoSearch 结束会发送系统通知。",
  "settings.notify.denied": "浏览器已拒绝通知权限，需在浏览器的网站设置中重新允许。",
  "settings.notify.unsupported": "当前浏览器不支持系统通知。",
  "settings.notify.showTitle": "通知中显示对话标题",
  "settings.notify.showTitleHint": "关闭后系统通知只写明运行结果，不显示对话标题，适合屏幕可能被他人看到的场合。",
} as const;

export type ActivityKey = keyof typeof zh;

const en: Record<ActivityKey, string> = {
  "activity.running": "Running",
  "activity.approval": "Awaiting approval",
  "activity.error": "Failed",
  "activity.unread": "New results",
  "activity.groupRunning": "A conversation in this group is running",
  "activity.groupUnread": "New results in this group",
  "activity.doneAnon": "A conversation finished",
  "activity.failedAnon": "A conversation failed",
  "activity.needsApprovalAnon": "A conversation needs approval",
  "activity.done": "{title} finished",
  "activity.failed": "{title} failed",
  "activity.needsApproval": "{title} needs approval",
  "activity.autosearchDone": "AutoSearch finished",
  "activity.autosearchInterrupted": "AutoSearch was interrupted",
  "activity.many": "New results in {n} conversations",
  "activity.view": "View",
  "settings.notify.group": "Notifications",
  "settings.notify.system": "System notifications",
  "settings.notify.systemHint":
    "When the window is in the background, a system notification is sent when a conversation finishes, fails or needs approval. The browser asks for permission the first time this is turned on.",
  "settings.notify.systemHintShell":
    "When the window is in the background, a system notification is sent when a conversation finishes, fails or needs approval, or when an AutoSearch ends.",
  "settings.notify.denied": "The browser has blocked notifications; allow them again in the browser's site settings.",
  "settings.notify.unsupported": "This browser does not support system notifications.",
  "settings.notify.showTitle": "Show the conversation title in notifications",
  "settings.notify.showTitleHint":
    "When off, system notifications state only the outcome, not the conversation title — for screens others may see.",
};

export type ActivityT = (key: ActivityKey, params?: Record<string, string | number>) => string;

export function useActivityT(): ActivityT {
  const { lang } = useLang();
  return (key, params) => interpolate((lang === "en" ? en : zh)[key], params);
}

export const activityDictionaries = { zh, en };
