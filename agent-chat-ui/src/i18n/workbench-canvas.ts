/**
 * 工作台画布与运行控制（空画布引导、运行总览、视图控件）的界面文案。单独成片，
 * 理由同 `workbench-tabs.ts`：避开主词典的并行改动；键名按 `wbCanvas.*` 取好，
 * 集成时可直接折进 `zh.ts` / `en.ts`。
 *
 * 占位写法与主词典一致：`{name}`，英文复数 `{name|one|other}`（中文不写）。
 */
"use client";

import { interpolate, useLang } from "./index";

const zh = {
  "wbCanvas.empty.title": "画布上还没有步骤",
  "wbCanvas.empty.body": "从右侧工具面板拖入工具，或使用模板开始。",
  "wbCanvas.empty.templates": "浏览模板",
  "wbCanvas.empty.addTool": "添加第一个工具",
  "wbCanvas.empty.agentHint": "可在对话中描述分析需求以搭建流程。",

  "wbCanvas.outcomes.title": "本会话没有使用工作流。分析结果：",
  "wbCanvas.outcomes.sweeps": "AutoSearch 运行 {count} 次",
  "wbCanvas.outcomes.latestRun": "（最近一次：{what}）",
  "wbCanvas.outcomes.outputs": "报告与产物 {count} 项",
  "wbCanvas.outcomes.latestOutput": "（最近：{what}）",
  "wbCanvas.outcomes.openAutoSearch": "打开 AutoSearch 面板",
  "wbCanvas.outcomes.viewOutputs": "查看",
  "wbCanvas.outcomes.newGraph": "新建流程",
  "wbCanvas.outcomes.closed": "已关闭的流程",

  "wbCanvas.overview.aria": "运行总览",
  "wbCanvas.overview.status": "运行总览：{summary}",
  "wbCanvas.overview.sep": "，",
  "wbCanvas.overview.done": "{count} 完成",
  "wbCanvas.overview.running": "{count} 运行中",
  "wbCanvas.overview.queued": "{count} 排队中",
  "wbCanvas.overview.failed": "{count} 失败",
  "wbCanvas.overview.cancelled": "{count} 已取消",
  "wbCanvas.overview.idle": "{count} 未运行",
  "wbCanvas.overview.locate": "在画布上选中此状态的步骤；再次点击切换到下一个",

  "wbCanvas.view.aria": "画布视图",
  "wbCanvas.view.fit": "适应画布",
  "wbCanvas.view.zoom": "当前缩放 {pct}%，点击恢复为 100%",
  "wbCanvas.view.tidy": "重置布局：按连线从左到右重新排列步骤",
} as const;

export type WorkbenchCanvasKey = keyof typeof zh;

const en: Record<WorkbenchCanvasKey, string> = {
  "wbCanvas.empty.title": "No steps on the canvas yet",
  "wbCanvas.empty.body": "Drag a tool in from the panel on the right, or start from a template.",
  "wbCanvas.empty.templates": "Browse templates",
  "wbCanvas.empty.addTool": "Add the first tool",
  "wbCanvas.empty.agentHint": "The agent can also build the workflow from the chat.",

  "wbCanvas.outcomes.title": "No workflow was used in this conversation. Results:",
  "wbCanvas.outcomes.sweeps": "{count} AutoSearch {count|run|runs}",
  "wbCanvas.outcomes.latestRun": " (latest: {what})",
  "wbCanvas.outcomes.outputs": "{count} {count|report or output|reports and outputs}",
  "wbCanvas.outcomes.latestOutput": " (latest: {what})",
  "wbCanvas.outcomes.openAutoSearch": "Open AutoSearch",
  "wbCanvas.outcomes.viewOutputs": "View",
  "wbCanvas.outcomes.newGraph": "New graph",
  "wbCanvas.outcomes.closed": "Closed graphs",

  "wbCanvas.overview.aria": "Run overview",
  "wbCanvas.overview.status": "Run overview: {summary}",
  "wbCanvas.overview.sep": ", ",
  "wbCanvas.overview.done": "{count} done",
  "wbCanvas.overview.running": "{count} running",
  "wbCanvas.overview.queued": "{count} queued",
  "wbCanvas.overview.failed": "{count} failed",
  "wbCanvas.overview.cancelled": "{count} cancelled",
  "wbCanvas.overview.idle": "{count} not run",
  "wbCanvas.overview.locate": "Select a step in this state on the canvas; click again for the next one",

  "wbCanvas.view.aria": "Canvas view",
  "wbCanvas.view.fit": "Fit to canvas",
  "wbCanvas.view.zoom": "Zoom {pct}% — click to reset to 100%",
  "wbCanvas.view.tidy": "Reset layout: arrange the steps left to right along their connections",
};

export type WorkbenchCanvasT = (
  key: WorkbenchCanvasKey,
  params?: Record<string, string | number>,
) => string;

export function useWorkbenchCanvasT(): WorkbenchCanvasT {
  const { lang } = useLang();
  const table: Record<WorkbenchCanvasKey, string> = lang === "en" ? en : zh;
  return (key, params) => interpolate(table[key], params);
}

export const workbenchCanvasZh = zh;
export const workbenchCanvasEn = en;
