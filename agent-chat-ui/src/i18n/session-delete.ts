/**
 * 删除会话的界面文案（E-P11）。暂放在这里的理由与 `m10b.ts` 相同：主词典由集成负责人串行修改，
 * 新键先住在本文件，集成时折进 `zh.ts` / `en.ts`。
 *
 * 文案规则：书面，不用「你」和语气词，不出现函数名、接口名；后端原始信息里的路径和数字原样附在说明后面。
 */
"use client";

import { useLang } from "./index";

const zh = {
  "sd.menu.delete": "删除会话",
  "sd.menu.actions": "会话操作",
  "sd.row.deleting": "正在删除",
  "sd.row.untitled": "正在删除的会话",
  "sd.stage.stopping": "正在停止运行",
  "sd.stage.cleaning": "正在清理文件",
  "sd.stage.cleaningLeft": "正在清理文件，剩余 {n} 项",
  "sd.stage.unknown": "正在处理",
  "sd.stage.retryLater": "部分文件暂时无法删除，将在下次启动时继续清理",

  "sd.dialog.title": "删除会话",
  "sd.dialog.named": "即将删除「{name}」。删除后无法恢复。",
  "sd.dialog.loading": "正在统计将删除的内容……",
  "sd.dialog.cancel": "取消",
  "sd.dialog.confirm": "确认删除",
  "sd.dialog.confirming": "正在提交……",
  "sd.dialog.reload": "重新统计",
  "sd.dialog.close": "关闭",

  "sd.will.title": "将删除",
  "sd.will.conversation": "对话记录、作业记录、目标与运行产物（.msryzen/ 下属于该会话的目录）",
  "sd.will.activeJobsStop": "如有在途后台作业，删除前将先停止运行",
  "sd.will.counts": "流程 {workflows} 个，运行 {runs} 次，节点 {nodes} 个",
  "sd.will.autosearch": "AutoSearch 运行 {n} 次",
  "sd.will.dirs": "产物目录 {n} 个，合计 {size}",
  "sd.will.more": "另有 {n} 项未列出",
  "sd.keep.title": "将保留",
  "sd.keep.raw": "客户目录中的原始数据文件（不会被删除或修改）",
  "sd.keep.releaseBackup": "此前的发版备份中可能仍含该会话",
  "sd.keep.diskResidual": "文件系统或磁盘层面的物理残留不在保证范围内",
  "sd.keep.shared": "被其他会话引用的文件 {n} 个：",
  "sd.keep.sharedBy": "（被 {sessions} 引用）",
  "sd.keep.skipped": "不在会话自己的目录内、因此不删除的路径 {n} 个：",

  "sd.blockers.title": "暂时不能删除",
  "sd.blockers.intro": "存在以下限制，处理之前无法确认删除：",

  "sd.err.RUN_NOT_STOPPABLE": "会话中仍有无法停止的运行，未删除任何数据。请先在对应面板停止运行后再删除。",
  "sd.err.CROSS_SESSION_REFERENCE": "其他会话正在使用本会话的节点或文件，未删除任何数据。请先处理引用方，或保留本会话。",
  "sd.err.ALREADY_DELETING": "该会话已在删除中，无需重复操作。",
  "sd.err.CHANGED_DURING_DELETE": "确认期间会话内容发生了变化，未删除任何数据。请重新统计后再确认。",
  "sd.err.BAD_THREAD_ID": "会话编号无效，未执行删除。",
  "sd.err.INVALID_THREAD_ID": "会话编号无效，未执行删除。",
  "sd.err.THREAD_NOT_FOUND": "未找到该会话，可能已被删除。",
  "sd.err.THREAD_DELETED": "该会话已被删除。",
  "sd.err.THREAD_DELETING": "该会话正在删除中。",
  "sd.err.INTERNAL_ERROR": "删除过程中发生内部错误，未能确认结果。",
  "sd.err.generic": "删除失败",
  "sd.err.network": "无法连接后端服务，删除结果未知。请刷新会话列表确认该会话是否仍在。",
  "sd.err.originalLabel": "涉及：",

  "sd.done": "会话已删除",
  "sd.done.refused": "会话已删除，但以下路径未能删除：",
  "sd.gone.title": "该会话已被删除",
  "sd.gone.body": "该会话已在其他窗口中删除，已返回新对话页。",
  "sd.gone.deletingTitle": "该会话正在删除",
  "sd.gone.deletingBody": "该会话正在被删除，已返回新对话页。",
  "sd.status.failedTitle": "会话未能删除",
} as const;

export type SessionDeleteKey = keyof typeof zh;

const en: Record<SessionDeleteKey, string> = {
  "sd.menu.delete": "Delete conversation",
  "sd.menu.actions": "Conversation actions",
  "sd.row.deleting": "Deleting",
  "sd.row.untitled": "Conversation being deleted",
  "sd.stage.stopping": "Stopping runs",
  "sd.stage.cleaning": "Cleaning up files",
  "sd.stage.cleaningLeft": "Cleaning up files, {n} left",
  "sd.stage.unknown": "Working",
  "sd.stage.retryLater": "Some files cannot be removed yet; cleanup resumes at the next start",

  "sd.dialog.title": "Delete conversation",
  "sd.dialog.named": "\"{name}\" will be deleted. This cannot be undone.",
  "sd.dialog.loading": "Working out what will be deleted...",
  "sd.dialog.cancel": "Cancel",
  "sd.dialog.confirm": "Delete",
  "sd.dialog.confirming": "Submitting...",
  "sd.dialog.reload": "Check again",
  "sd.dialog.close": "Close",

  "sd.will.title": "Will be deleted",
  "sd.will.conversation": "Conversation history, job records, goals, and run artifacts (.msryzen/ directories belonging to this conversation)",
  "sd.will.activeJobsStop": "Any in-flight background jobs will be stopped before deletion",
  "sd.will.counts": "{workflows} workflows, {runs} runs, {nodes} nodes",
  "sd.will.autosearch": "{n} AutoSearch runs",
  "sd.will.dirs": "{n} output folders, {size} in total",
  "sd.will.more": "{n} more not listed",
  "sd.keep.title": "Will be kept",
  "sd.keep.raw": "Original data files in customer directories (never deleted or modified)",
  "sd.keep.releaseBackup": "Previous release backups may still contain this conversation",
  "sd.keep.diskResidual": "Physical residual data at the file system or disk level is not covered by this guarantee",
  "sd.keep.shared": "{n} files used by other conversations:",
  "sd.keep.sharedBy": " (used by {sessions})",
  "sd.keep.skipped": "{n} paths outside the conversation's own folders, not deleted:",

  "sd.blockers.title": "Cannot be deleted for now",
  "sd.blockers.intro": "The following prevents deletion until it is resolved:",

  "sd.err.RUN_NOT_STOPPABLE": "A run in this conversation could not be stopped. Nothing was deleted. Stop the run in its panel first.",
  "sd.err.CROSS_SESSION_REFERENCE": "Another conversation uses nodes or files of this one. Nothing was deleted. Resolve the reference or keep this conversation.",
  "sd.err.ALREADY_DELETING": "This conversation is already being deleted.",
  "sd.err.CHANGED_DURING_DELETE": "The conversation changed while waiting for confirmation. Nothing was deleted. Check again and confirm.",
  "sd.err.BAD_THREAD_ID": "The conversation id is invalid. Nothing was deleted.",
  "sd.err.INVALID_THREAD_ID": "The conversation id is invalid. Nothing was deleted.",
  "sd.err.THREAD_NOT_FOUND": "The conversation was not found; it may already be deleted.",
  "sd.err.THREAD_DELETED": "This conversation has been deleted.",
  "sd.err.THREAD_DELETING": "This conversation is being deleted.",
  "sd.err.INTERNAL_ERROR": "An internal error occurred; the outcome could not be confirmed.",
  "sd.err.generic": "Deletion failed",
  "sd.err.network": "The backend could not be reached, so the outcome is unknown. Refresh the conversation list to check whether this conversation still exists.",
  "sd.err.originalLabel": "Involved: ",

  "sd.done": "Conversation deleted",
  "sd.done.refused": "Conversation deleted, but these paths could not be removed:",
  "sd.gone.title": "This conversation was deleted",
  "sd.gone.body": "It was deleted in another window. Returned to the new conversation page.",
  "sd.gone.deletingTitle": "This conversation is being deleted",
  "sd.gone.deletingBody": "This conversation is being deleted. Returned to the new conversation page.",
  "sd.status.failedTitle": "The conversation could not be deleted",
};

export type SessionDeleteT = (key: SessionDeleteKey, params?: Record<string, string | number>) => string;

export function useSessionDeleteT(): SessionDeleteT {
  const { lang } = useLang();
  return (key, params) => {
    const text = (lang === "en" ? en : zh)[key];
    return params ? text.replace(/\{(\w+)\}/g, (m, k: string) => (k in params ? String(params[k]) : m)) : text;
  };
}

/** 错误码对应的书面说明键；不认识的码返回 null（界面只显示原始信息）。 */
export function errorKeyFor(code: string): SessionDeleteKey | null {
  const key = `sd.err.${code}` as SessionDeleteKey;
  return code && key in zh ? key : null;
}
