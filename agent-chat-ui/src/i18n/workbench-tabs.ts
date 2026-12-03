/**
 * 工作台「图」切换（标题行 + 快捷标签 + 全部图面板）的界面文案。单独成片，理由同
 * `permissions.ts`：避开主词典的并行改动；键名按 `wbTabs.*` 取好，集成时可直接折进
 * `zh.ts` / `en.ts`。
 *
 * 占位写法与主词典一致：`{name}`，英文复数 `{name|one|other}`（中文不写）。
 */
"use client";

import { interpolate, useLang } from "./index";

const zh = {
  "wbTabs.allGraphs": "全部图",
  "wbTabs.openAll": "查看全部图",
  "wbTabs.more": "另有 {count} 个",
  "wbTabs.newGraph": "新建图",
  "wbTabs.search": "按名称筛选",
  "wbTabs.noMatch": "没有名称匹配的图。",
  "wbTabs.group.user": "我的图",
  "wbTabs.group.agent": "agent 生成",
  "wbTabs.group.template": "模板",
  "wbTabs.origin.user": "手动创建",
  "wbTabs.origin.agent": "agent 生成",
  "wbTabs.origin.template": "模板",
  "wbTabs.steps": "{count} 步",
  "wbTabs.rename": "重命名",
  "wbTabs.renameTitle": "双击或按 F2 重命名",
  "wbTabs.renameInput": "图的名称",
  "wbTabs.close": "关闭",
  "wbTabs.closeNamed": "关闭 {name}",
  "wbTabs.closed": "已关闭「{name}」",
  "wbTabs.undo": "撤销",
  "wbTabs.status.running": "运行中",
  "wbTabs.status.recorded": "记录为运行中",
  "wbTabs.status.failed": "运行失败",
  "wbTabs.status.needsData": "待选数据",
  "wbTabs.status.decision": "待决策",
  "wbTabs.status.completed": "已完成",
  "wbTabs.status.notRun": "未运行",
  "wbTabs.status.modified": "已修改，未重新运行",
  "wbTabs.hover.notRun": "尚未运行",
  "wbTabs.keyHint": "↑↓ 选择 · Enter 切换 · Delete 关闭 · F2 重命名",
} as const;

export type WorkbenchTabsKey = keyof typeof zh;

const en: Record<WorkbenchTabsKey, string> = {
  "wbTabs.allGraphs": "All graphs",
  "wbTabs.openAll": "Show all graphs",
  "wbTabs.more": "{count} more",
  "wbTabs.newGraph": "New graph",
  "wbTabs.search": "Filter by name",
  "wbTabs.noMatch": "No graph name matches.",
  "wbTabs.group.user": "My graphs",
  "wbTabs.group.agent": "From the agent",
  "wbTabs.group.template": "Templates",
  "wbTabs.origin.user": "Created manually",
  "wbTabs.origin.agent": "From the agent",
  "wbTabs.origin.template": "Template",
  "wbTabs.steps": "{count} {count|step|steps}",
  "wbTabs.rename": "Rename",
  "wbTabs.renameTitle": "Double-click or press F2 to rename",
  "wbTabs.renameInput": "Graph name",
  "wbTabs.close": "Close",
  "wbTabs.closeNamed": "Close {name}",
  "wbTabs.closed": "Closed “{name}”",
  "wbTabs.undo": "Undo",
  "wbTabs.status.running": "Running",
  "wbTabs.status.recorded": "Recorded as running",
  "wbTabs.status.failed": "Run failed",
  "wbTabs.status.needsData": "Data to choose",
  "wbTabs.status.decision": "Decision needed",
  "wbTabs.status.completed": "Completed",
  "wbTabs.status.notRun": "Not run",
  "wbTabs.status.modified": "Modified since the last run",
  "wbTabs.hover.notRun": "Not run yet",
  "wbTabs.keyHint": "↑↓ select · Enter switch · Delete close · F2 rename",
};

export type WorkbenchTabsT = (
  key: WorkbenchTabsKey,
  params?: Record<string, string | number>,
) => string;

export function useWorkbenchTabsT(): WorkbenchTabsT {
  const { lang } = useLang();
  const table: Record<WorkbenchTabsKey, string> = lang === "en" ? en : zh;
  return (key, params) => interpolate(table[key], params);
}

export const workbenchTabsZh = zh;
export const workbenchTabsEn = en;
