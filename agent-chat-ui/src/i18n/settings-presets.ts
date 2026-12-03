// Localized strings for Settings -> Presets & templates and the preset issuance approval card
// (kept out of the main zh/en dictionaries to stay within the Q1 file budget).
"use client";

import { interpolate, useLang } from "./index";

const zh = {
  "settings.nav.presets": "预设与模板",

  "presets.title": "预设与模板",
  "presets.counts": "共 {total} 条",
  "presets.note": "这里列出由证据签发的参数预设与流程模板。停用或过期的条目不会再被召回，可在此启停、查看证据或删除。",
  "presets.loading": "正在载入…",
  "presets.empty": "尚无预设或模板。可在 AutoSearch 结论卡中签发预设，或在工作台把跑通的流程保存为模板。",
  "presets.unavailable": "预设与模板暂时无法读取。",
  "presets.workspaceUnavailable": "当前无活动会话或未选定工作区，本工作区条目暂不可用，仅显示全局条目。",

  "presets.kind.param_preset": "参数预设",
  "presets.kind.workflow_template": "流程模板",
  "presets.scope.workspace": "本工作区",
  "presets.scope.global": "全局",

  "presets.status.enabled": "已启用",
  "presets.status.disabled": "已停用",
  "presets.toggleAria": "启用或停用 {label}",
  "presets.stale": "已过期",
  "presets.staleHint": "{reason}。已退出召回，可删除或重新签发。",
  "presets.staleNoReason": "工具参数结构已变化",

  "presets.evidence.title": "证据",
  "presets.evidence.show": "查看证据",
  "presets.evidence.hide": "收起证据",
  "presets.evidence.source.autosearch": "AutoSearch 留出验证",
  "presets.evidence.source.workflow_run": "工作流运行完成",
  "presets.evidence.validation.holdout": "留出验证",
  "presets.evidence.validation.workflow_completed": "全部步骤已完成",
  "presets.evidence.run": "来源运行",
  "presets.evidence.verifiedAt": "验证时间",
  "presets.evidence.paired": "留出配对：增 {gained} / 减 {lost}，p={p}",
  "presets.evidence.metric": "{id}：{value}",
  "presets.evidence.withConstraint": "{metric}（{constraint}）",
  "presets.evidence.fdr": "{pct}% FDR",
  "presets.evidence.fdrLevel": "{pct}% FDR，{level}",
  "presets.evidence.noMetrics": "无指标记录",
  "presets.unconstrained": "无约束口径",
  "presets.unconstrainedHint": "该指标没有 FDR 等约束口径，不能据此排序或比较。",
  "presets.configs": "非默认参数",

  "presets.action.delete": "删除",
  "presets.delete.title": "删除{kind}",
  "presets.delete.description": "将永久删除{scope}的「{label}」（{id}），无法恢复。",
  "presets.delete.confirm": "确认删除",
  "presets.delete.deleting": "正在删除…",
  "presets.action.cancel": "取消",
  "presets.error.toggleFailed": "启停失败：{message}",
  "presets.error.deleteFailed": "删除失败：{message}",
  "presets.error.issueFailed": "签发失败：{message}",

  "presets.issue.scope": "作用域",
  "presets.issue.scopeWorkspace": "本工作区（仅当前工作区可用）",
  "presets.issue.scopeGlobal": "全局（所有工作区可用）",
  "presets.issue.submitting": "正在签发…",

  "presets.approval.badge": "签发",
  "presets.approval.title": "签发流程模板 {label}",
  "presets.approval.confirm": "批准签发",
  "presets.approval.hint": "批准后才会写入；之后可在设置中停用或删除",
  "presets.approval.id": "标识",
  "presets.approval.scope": "作用域",
  "presets.approval.run": "关联运行",
  "presets.approval.validation": "验证",
  "presets.approval.metrics": "指标与口径",
  "presets.approval.slots": "待填槽位",
  "presets.approval.overwrite": "同名模板已存在，批准后将被覆盖。",

  "presets.as.issue": "签发为预设",
  "presets.as.title": "签发为参数预设",
  "presets.as.subtitle": "把本次采纳的配置存为带验证证据的预设；证据由后端核验，确认后才写入。",
  "presets.as.fieldId": "标识",
  "presets.as.fieldIdHint": "小写字母、数字、点、下划线或连字符，最长 64 位。",
  "presets.as.fieldLabel": "名称",
  "presets.as.fieldDescription": "说明",
  "presets.as.submit": "签发",
  "presets.as.success": "已签发预设「{label}」",
  "presets.as.badId": "标识不合规：需以小写字母或数字开头，只含小写字母、数字、点、下划线、连字符。",
  "presets.as.failed": "签发失败：{message}",
  "presets.as.ineligible": "暂不可签发为预设：{reason}",
} as const;

export type SettingsPresetsKey = keyof typeof zh;

const en: Record<SettingsPresetsKey, string> = {
  "settings.nav.presets": "Presets & templates",

  "presets.title": "Presets & templates",
  "presets.counts": "{total} total",
  "presets.note": "Evidence-backed parameter presets and workflow templates. Disabled or stale entries are no longer recalled; enable, inspect evidence or delete them here.",
  "presets.loading": "Loading…",
  "presets.empty": "No presets or templates yet. Issue a preset from an AutoSearch outcome, or save a finished workflow as a template in the workbench.",
  "presets.unavailable": "Presets and templates cannot be read right now.",
  "presets.workspaceUnavailable": "There is no active conversation or workspace, so workspace entries are unavailable; only global entries are shown.",

  "presets.kind.param_preset": "Parameter preset",
  "presets.kind.workflow_template": "Workflow template",
  "presets.scope.workspace": "This workspace",
  "presets.scope.global": "Global",

  "presets.status.enabled": "Enabled",
  "presets.status.disabled": "Disabled",
  "presets.toggleAria": "Enable or disable {label}",
  "presets.stale": "Stale",
  "presets.staleHint": "{reason}. It is no longer recalled; delete it or issue it again.",
  "presets.staleNoReason": "The tool parameter schema has changed",

  "presets.evidence.title": "Evidence",
  "presets.evidence.show": "Show evidence",
  "presets.evidence.hide": "Hide evidence",
  "presets.evidence.source.autosearch": "AutoSearch held-out verification",
  "presets.evidence.source.workflow_run": "Workflow run completed",
  "presets.evidence.validation.holdout": "Held-out verification",
  "presets.evidence.validation.workflow_completed": "All steps completed",
  "presets.evidence.run": "Source run",
  "presets.evidence.verifiedAt": "Verified at",
  "presets.evidence.paired": "Held-out pairs: +{gained} / -{lost}, p={p}",
  "presets.evidence.metric": "{id}: {value}",
  "presets.evidence.withConstraint": "{metric} ({constraint})",
  "presets.evidence.fdr": "{pct}% FDR",
  "presets.evidence.fdrLevel": "{pct}% FDR, {level}",
  "presets.evidence.noMetrics": "No metrics recorded",
  "presets.unconstrained": "No constraint",
  "presets.unconstrainedHint": "This metric has no FDR or similar constraint, so it must not be ranked or compared.",
  "presets.configs": "Non-default parameters",

  "presets.action.delete": "Delete",
  "presets.delete.title": "Delete {kind}",
  "presets.delete.description": "This permanently deletes \"{label}\" ({id}) from {scope}. It cannot be undone.",
  "presets.delete.confirm": "Delete",
  "presets.delete.deleting": "Deleting…",
  "presets.action.cancel": "Cancel",
  "presets.error.toggleFailed": "Could not change the setting: {message}",
  "presets.error.deleteFailed": "Could not delete: {message}",
  "presets.error.issueFailed": "Could not issue: {message}",

  "presets.issue.scope": "Scope",
  "presets.issue.scopeWorkspace": "This workspace (only usable here)",
  "presets.issue.scopeGlobal": "Global (usable in every workspace)",
  "presets.issue.submitting": "Issuing…",

  "presets.approval.badge": "Issue",
  "presets.approval.title": "Issue workflow template {label}",
  "presets.approval.confirm": "Approve issuing",
  "presets.approval.hint": "Nothing is written until you approve; you can disable or delete it later in Settings",
  "presets.approval.id": "ID",
  "presets.approval.scope": "Scope",
  "presets.approval.run": "Source run",
  "presets.approval.validation": "Verification",
  "presets.approval.metrics": "Metrics and constraints",
  "presets.approval.slots": "Slots to fill",
  "presets.approval.overwrite": "A template with this ID already exists and will be overwritten.",

  "presets.as.issue": "Issue as preset",
  "presets.as.title": "Issue as parameter preset",
  "presets.as.subtitle": "Save the adopted configuration as a preset backed by its verification evidence. The backend verifies the evidence; nothing is written until you confirm.",
  "presets.as.fieldId": "ID",
  "presets.as.fieldIdHint": "Lowercase letters, digits, dots, underscores or hyphens, up to 64 characters.",
  "presets.as.fieldLabel": "Name",
  "presets.as.fieldDescription": "Description",
  "presets.as.submit": "Issue",
  "presets.as.success": "Preset \"{label}\" issued",
  "presets.as.badId": "Invalid ID: start with a lowercase letter or digit; use only lowercase letters, digits, dots, underscores and hyphens.",
  "presets.as.failed": "Could not issue: {message}",
  "presets.as.ineligible": "Cannot be issued as a preset yet: {reason}",
};

export type SettingsPresetsT = (key: SettingsPresetsKey, params?: Record<string, string | number>) => string;

export function useSettingsPresetsT(): SettingsPresetsT {
  const { lang } = useLang();
  const table: Record<SettingsPresetsKey, string> = lang === "en" ? en : zh;
  return (key, params) => interpolate(table[key], params);
}

export { zh as settingsPresetsZh, en as settingsPresetsEn };
