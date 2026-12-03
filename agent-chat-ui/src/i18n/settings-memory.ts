// Localized strings for Settings -> Memory (kept out of main zh/en dictionaries to stay within Q1 budget).
"use client";

import { useLang } from "./index";

const zh = {
  "settings.nav.memory": "记忆",

  "memory.title": "记忆",
  "memory.counts": "共 {total} 条",
  "memory.loading": "正在载入…",
  "memory.empty": "尚无记忆条目。对话中记录的偏好与工作区要点将显示在此。",
  "memory.emptyFiltered": "当前筛选条件下没有条目。",
  "memory.unavailable": "记忆条目暂时无法读取。",
  "memory.note": "可在此查阅、编辑或删除长期记忆条目。",
  "memory.workspaceUnavailable": "当前无活动会话或未选定工作区，本工作区记忆暂不可用，仅显示用户偏好。",

  "memory.filterAria": "按类别筛选",
  "memory.filter.all": "全部",
  "memory.filter.user": "用户偏好",
  "memory.filter.workspace": "本工作区",
  "memory.filter.stale": "长期未更新",

  "memory.column.title": "名称",
  "memory.column.summary": "摘要",
  "memory.column.origin": "归属",
  "memory.column.author": "记录方",
  "memory.column.status": "状态",
  "memory.column.updated": "最近更新",

  "memory.origin.user": "用户偏好",
  "memory.origin.workspace": "本工作区",

  "memory.author.agent": "agent",
  "memory.author.user": "用户",

  "memory.status.active": "在用",
  "memory.status.stale": "长期未更新",

  "memory.detail.back": "返回列表",
  "memory.detail.description": "摘要",
  "memory.detail.author": "记录方",
  "memory.detail.sourceThread": "来源会话",
  "memory.detail.sourceThreadOpen": "前往来源会话",
  "memory.detail.sourceThreadDeleted": "来源会话已删除",
  "memory.detail.created": "建立时间",
  "memory.detail.updated": "最近更新",
  "memory.detail.content": "内容",
  "memory.detail.unavailable": "无法读取该记忆条目。",
  "memory.detail.staleNote": "该条目已超过 90 天未更新，不再自动注入对话上下文，仍可在此查阅或编辑。",

  "memory.action.edit": "编辑",
  "memory.action.delete": "删除",
  "memory.action.save": "保存",
  "memory.action.saving": "正在保存…",
  "memory.action.cancel": "取消",
  "memory.action.reload": "重新加载最新版本",

  "memory.edit.descriptionLabel": "摘要",
  "memory.edit.bodyLabel": "正文",

  "memory.delete.title": "删除记忆条目",
  "memory.delete.description": "确定删除「{name}」？删除后无法恢复。",
  "memory.delete.confirm": "确认删除",
  "memory.delete.deleting": "正在删除…",

  "memory.error.conflict": "该记忆已被其他修改更新，请重新加载最新版本后再编辑。",
  "memory.error.sensitive": "内容包含密钥或敏感凭据，已拒绝保存。",
  "memory.error.unsafe": "内容触发安全校验，已拒绝保存。",
  "memory.error.infra": "内容属于开发或运维信息，不能保存为长期记忆。",
  "memory.error.full": "超出记忆长度上限，请精简后再保存。",
  "memory.error.badDescription": "摘要须为单行且不超过 120 个字符。",
  "memory.error.empty": "正文不能为空。",
  "memory.error.notFound": "该记忆条目已不存在。",
  "memory.error.saveFailed": "保存失败，请稍后重试。",
  "memory.error.deleteFailed": "删除失败，请稍后重试。",
  "memory.error.exists": "同名记忆已存在，请换一个文件名。",
  "memory.error.badEvidence": "关联的运行证据未通过校验（运行不存在、未完成或不属于当前工作区），已拒绝保存。",
  "memory.error.badName": "文件名不合规：需为小写字母、数字与连字符，以 .md 结尾。",
  "memory.error.noWorkspace": "当前会话没有绑定工作区，无法写入工作区记忆。",
  "memory.error.createFailed": "存入失败，请稍后重试。",

  "memory.evidence.title": "关联运行证据",
  "memory.evidence.missingRun": "引用运行已删除",
  "memory.evidence.dataChanged": "输入数据已变更",
  "memory.evidence.missingRunNote": "所引用的运行已不存在，该条记忆仅作历史参考。",
  "memory.evidence.dataChangedNote": "所引用运行的输入文件已缺失或发生变化，结论可能不再适用于当前数据。",
  "memory.evidence.run": "运行",
  "memory.evidence.tool": "工具",
  "memory.evidence.metric": "指标",
  "memory.evidence.constraint": "口径",
  "memory.evidence.noConstraint": "无约束口径",
  "memory.evidence.kind.autosearch": "AutoSearch",
  "memory.evidence.kind.workflow_node": "工作流节点",

  "memory.save.title": "存入记忆",
  "memory.save.desc": "写入当前工作区的长期记忆，并关联本次运行作为证据。确认前可修改下面的内容。",
  "memory.save.scope": "保存位置",
  "memory.save.scopeWorkspace": "本工作区",
  "memory.save.name": "文件名",
  "memory.save.summary": "摘要",
  "memory.save.body": "正文",
  "memory.save.errName": "文件名不合规：需为小写字母、数字与连字符，以 .md 结尾，且不超过 51 个字符。",
  "memory.save.errSummary": "摘要不能为空，须为单行且不超过 120 个字符。",
  "memory.save.errBody": "正文不能为空。",
  "memory.save.noThread": "需先打开一个已绑定工作区的会话才能存入记忆。",
} as const;

export type SettingsMemoryKey = keyof typeof zh;

const en: Record<SettingsMemoryKey, string> = {
  "settings.nav.memory": "Memory",

  "memory.title": "Memory",
  "memory.counts": "{total} in total",
  "memory.loading": "Loading…",
  "memory.empty": "No memory entries yet. Saved preferences and workspace notes appear here.",
  "memory.emptyFiltered": "No entries match the current filter.",
  "memory.unavailable": "Memory entries cannot be read right now.",
  "memory.note": "Inspect, edit, or delete long-term memory entries here.",
  "memory.workspaceUnavailable":
    "No active conversation with a workspace; workspace memories are unavailable and only user preferences are shown.",

  "memory.filterAria": "Filter entries",
  "memory.filter.all": "All",
  "memory.filter.user": "User preferences",
  "memory.filter.workspace": "This workspace",
  "memory.filter.stale": "Stale",

  "memory.column.title": "Name",
  "memory.column.summary": "Summary",
  "memory.column.origin": "Scope",
  "memory.column.author": "Written by",
  "memory.column.status": "Status",
  "memory.column.updated": "Last updated",

  "memory.origin.user": "User preference",
  "memory.origin.workspace": "This workspace",

  "memory.author.agent": "Agent",
  "memory.author.user": "User",

  "memory.status.active": "Active",
  "memory.status.stale": "Stale",

  "memory.detail.back": "Back to list",
  "memory.detail.description": "Summary",
  "memory.detail.author": "Written by",
  "memory.detail.sourceThread": "Source conversation",
  "memory.detail.sourceThreadOpen": "Open source conversation",
  "memory.detail.sourceThreadDeleted": "Source conversation deleted",
  "memory.detail.created": "Created",
  "memory.detail.updated": "Last updated",
  "memory.detail.content": "Content",
  "memory.detail.unavailable": "This entry cannot be read.",
  "memory.detail.staleNote":
    "Not updated for over 90 days; no longer injected into conversations, but still readable and editable here.",

  "memory.action.edit": "Edit",
  "memory.action.delete": "Delete",
  "memory.action.save": "Save",
  "memory.action.saving": "Saving…",
  "memory.action.cancel": "Cancel",
  "memory.action.reload": "Reload latest version",

  "memory.edit.descriptionLabel": "Summary",
  "memory.edit.bodyLabel": "Content",

  "memory.delete.title": "Delete memory entry",
  "memory.delete.description": "Permanently delete \"{name}\"? This action cannot be undone.",
  "memory.delete.confirm": "Confirm delete",
  "memory.delete.deleting": "Deleting…",

  "memory.error.conflict":
    "This entry was modified elsewhere. Reload the latest version before saving.",
  "memory.error.sensitive": "Refused to save content containing secrets or credentials.",
  "memory.error.unsafe": "Refused to save content flagged by safety validation.",
  "memory.error.infra": "Development or infrastructure notes cannot be stored in memory.",
  "memory.error.full": "Memory length limit exceeded. Shorten the content before saving.",
  "memory.error.badDescription": "Summary must be a single line of at most 120 characters.",
  "memory.error.empty": "Content cannot be empty.",
  "memory.error.notFound": "This memory entry no longer exists.",
  "memory.error.saveFailed": "Failed to save changes. Please try again.",
  "memory.error.deleteFailed": "Failed to delete entry. Please try again.",
  "memory.error.exists": "A memory with this name already exists. Choose another file name.",
  "memory.error.badEvidence":
    "The linked run evidence failed validation (run missing, unfinished, or in another workspace). Nothing was saved.",
  "memory.error.badName": "Invalid file name: use lowercase letters, digits and hyphens, ending in .md.",
  "memory.error.noWorkspace": "This conversation has no bound workspace, so workspace memory cannot be written.",
  "memory.error.createFailed": "Failed to save to memory. Please try again.",

  "memory.evidence.title": "Linked run evidence",
  "memory.evidence.missingRun": "Referenced run deleted",
  "memory.evidence.dataChanged": "Input data changed",
  "memory.evidence.missingRunNote": "The referenced run no longer exists; treat this entry as historical reference only.",
  "memory.evidence.dataChangedNote":
    "Input files of the referenced run are missing or changed; the conclusion may no longer apply to the current data.",
  "memory.evidence.run": "Run",
  "memory.evidence.tool": "Tool",
  "memory.evidence.metric": "Metric",
  "memory.evidence.constraint": "Constraint",
  "memory.evidence.noConstraint": "No constraint recorded",
  "memory.evidence.kind.autosearch": "AutoSearch",
  "memory.evidence.kind.workflow_node": "Workflow node",

  "memory.save.title": "Save to memory",
  "memory.save.desc": "Writes to this workspace's long-term memory, linked to this run as evidence. Edit the text below before confirming.",
  "memory.save.scope": "Saved to",
  "memory.save.scopeWorkspace": "This workspace",
  "memory.save.name": "File name",
  "memory.save.summary": "Summary",
  "memory.save.body": "Content",
  "memory.save.errName": "Invalid file name: lowercase letters, digits and hyphens, ending in .md, at most 51 characters.",
  "memory.save.errSummary": "Summary is required: a single line of at most 120 characters.",
  "memory.save.errBody": "Content cannot be empty.",
  "memory.save.noThread": "Open a conversation with a bound workspace to save to memory.",
};

const fill = (text: string, params?: Record<string, string | number>): string => {
  if (!params) return text;
  return text.replace(/\{(\w+)\}/g, (whole, key: string) =>
    key in params ? String(params[key]) : whole,
  );
};

export function useSettingsMemoryT(): (
  key: SettingsMemoryKey,
  params?: Record<string, string | number>,
) => string {
  const { lang } = useLang();
  return (key, params) => fill(lang === "en" ? en[key] : zh[key], params);
}
