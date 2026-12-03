/**
 * 工作台节点详情（检查器）的文案分片。
 *
 * 主词典里已有的「复制此步」「关闭步骤详情」「待选数据」等仍用 `useT()` 取；
 * 这里只放重构后新增的文案。独立成文件是为了不与同时改 zh.ts / en.ts 的轨道
 * 冲突；`drift.test.ts` 对 `i18n/` 目录整体放行。
 *
 * 占位写法与主词典一致：`{name}`，英文复数 `{name|one|other}`（中文不写）。
 */
"use client";

import { useCallback } from "react";

import { interpolate, useLang, type Lang } from "./index";

const zh = {
  // 分区
  "nd.section.overview": "概览",
  "nd.section.params": "参数",
  "nd.section.run": "运行",
  "nd.section.results": "结果",
  "nd.sectionsAria": "步骤详情分区",

  // 状态
  "nd.status.idle": "未运行",
  "nd.status.queued": "排队中",
  "nd.status.waitingResource": "等待资源",
  "nd.status.running": "运行中",
  "nd.status.done": "已完成",
  "nd.status.failed": "失败",
  "nd.status.cancelled": "已取消",
  "nd.status.stopping": "正在停止",
  "nd.status.interrupted": "已中断",
  "nd.flag.pinned": "已固定",
  "nd.flag.disabled": "已停用",
  "nd.flag.needsData": "待选数据",

  // 运行元信息
  "nd.meta.startedAt": "开始于 {time}",
  "nd.meta.elapsed": "已运行 {duration}",
  "nd.meta.took": "用时 {duration}",
  "nd.dur.sec": "{s} 秒",
  "nd.dur.min": "{m} 分",
  "nd.dur.minSec": "{m} 分 {s} 秒",
  "nd.dur.hourMin": "{h} 小时 {m} 分",

  // 结论行
  "nd.verdict.failed": "运行失败，原因见日志。",
  "nd.verdict.needs": "待选：{what}",
  "nd.verdict.outputs": "产出 {count} 个文件",
  "nd.verdict.noOutputs": "本次运行没有登记产物",
  "nd.go.logs": "查看日志",
  "nd.go.pick": "去选择",
  "nd.go.results": "查看结果",

  // 页眉操作
  "nd.runStepBlocked": "该工具当前无法运行",
  "nd.maximize": "最大化步骤详情",
  "nd.restore": "还原步骤详情高度",
  "nd.resize": "调整步骤详情高度",

  // 概览
  "nd.overview.downstream": "下游",
  "nd.overview.lineage": "来源追溯",
  "nd.goToStep": "跳到 {name}",
  "nd.inputs.notRecorded": "上次运行未记录实际读取的输入。",
  "nd.inputs.read": "上次运行读取",
  "nd.lineage.notRecorded": "上次运行未记录输入来源。",

  // 参数
  "nd.params.search": "搜索参数",
  "nd.params.modified": "已修改",
  "nd.params.modifiedGroup": "已修改（{count}）",
  "nd.params.default": "默认值：{value}",
  "nd.params.defaultOption": "默认（{value}）",
  "nd.params.unset": "未设置",
  "nd.params.more": "更多参数（{count}）",
  "nd.params.noMatch": "没有匹配的参数。",
  "nd.params.noPrimary": "没有常用参数。",
  "nd.params.on": "开启",
  "nd.params.off": "关闭",
  "nd.params.listPlaceholder": "以逗号分隔",

  // 日志
  "nd.logs.lines": "{count} 行",
  "nd.logs.follow": "跟随末尾",
  "nd.logs.waiting": "正在获取运行信息…",
  "nd.logs.noOutput": "暂无输出",
  "nd.logs.truncated": "仅显示末尾 {shown} 行，共 {count} 行",
  "nd.logs.showAll": "显示全部",
  "nd.logs.jumpError": "定位到错误",
  "nd.logs.errors": "{count} 处错误",

  // 诊断包
  "nd.diag.title": "诊断包",
  "nd.diag.export": "导出诊断包",
  "nd.diag.busy": "正在导出…",
  "nd.diag.notice": "包内已对用户名与路径做脱敏，分享前请自行检查",
  "nd.diag.failed": "导出失败（HTTP {status}）",

  // 运行历史
  "nd.runs.title": "运行历史",
  "nd.runs.loadFailed": "运行历史加载失败，显示的内容可能不是最新",
  "nd.runs.loadMore": "加载更多",
  "nd.runs.latest": "最新",
  "nd.runs.pin": "固定此版本",
  "nd.runs.unpin": "取消固定",

  // 结果
  "nd.results.files": "产物",
  "nd.results.dir": "目录",
  "nd.results.inDir": "位于 {dir}",
  "nd.results.running": "正在运行，产物在运行结束后列出。",

  // 节点卡片
  "nd.card.params": "{count} 个参数",
};

export type NodeDetailKey = keyof typeof zh;

const en: Record<NodeDetailKey, string> = {
  "nd.section.overview": "Overview",
  "nd.section.params": "Parameters",
  "nd.section.run": "Run",
  "nd.section.results": "Results",
  "nd.sectionsAria": "Step detail sections",

  "nd.status.idle": "Not run",
  "nd.status.queued": "Queued",
  "nd.status.waitingResource": "Waiting for resources",
  "nd.status.running": "Running",
  "nd.status.done": "Completed",
  "nd.status.failed": "Failed",
  "nd.status.cancelled": "Cancelled",
  "nd.status.stopping": "Stopping",
  "nd.status.interrupted": "Interrupted",
  "nd.flag.pinned": "Pinned",
  "nd.flag.disabled": "Disabled",
  "nd.flag.needsData": "Needs data",

  "nd.meta.startedAt": "Started {time}",
  "nd.meta.elapsed": "Running for {duration}",
  "nd.meta.took": "Took {duration}",
  "nd.dur.sec": "{s}s",
  "nd.dur.min": "{m} min",
  "nd.dur.minSec": "{m} min {s}s",
  "nd.dur.hourMin": "{h} h {m} min",

  "nd.verdict.failed": "The run failed. See the log for the cause.",
  "nd.verdict.needs": "Needs: {what}",
  "nd.verdict.outputs": "{count} {count|file|files} produced",
  "nd.verdict.noOutputs": "The run registered no products",
  "nd.go.logs": "View log",
  "nd.go.pick": "Choose",
  "nd.go.results": "View results",

  "nd.runStepBlocked": "This tool cannot run right now",
  "nd.maximize": "Maximize step details",
  "nd.restore": "Restore step details height",
  "nd.resize": "Resize step details",

  "nd.overview.downstream": "Downstream",
  "nd.overview.lineage": "Provenance",
  "nd.goToStep": "Go to {name}",
  "nd.inputs.notRecorded": "The last run did not record the inputs it read.",
  "nd.inputs.read": "Read by the last run",
  "nd.lineage.notRecorded": "The last run did not record where its inputs came from.",

  "nd.params.search": "Search parameters",
  "nd.params.modified": "Modified",
  "nd.params.modifiedGroup": "Modified ({count})",
  "nd.params.default": "Default: {value}",
  "nd.params.defaultOption": "Default ({value})",
  "nd.params.unset": "Not set",
  "nd.params.more": "More parameters ({count})",
  "nd.params.noMatch": "No parameter matches.",
  "nd.params.noPrimary": "No common parameters.",
  "nd.params.on": "On",
  "nd.params.off": "Off",
  "nd.params.listPlaceholder": "Comma-separated",

  "nd.logs.lines": "{count} {count|line|lines}",
  "nd.logs.follow": "Follow output",
  "nd.logs.waiting": "Fetching run information…",
  "nd.logs.noOutput": "No output yet",
  "nd.logs.truncated": "Showing the last {shown} of {count} lines",
  "nd.logs.showAll": "Show all",
  "nd.logs.jumpError": "Go to error",
  "nd.logs.errors": "{count} {count|error|errors}",

  "nd.diag.title": "Diagnostics",
  "nd.diag.export": "Export diagnostics bundle",
  "nd.diag.busy": "Exporting…",
  "nd.diag.notice": "User names and paths in the bundle have been redacted. Please review it before sharing.",
  "nd.diag.failed": "Export failed (HTTP {status})",

  "nd.runs.title": "Run history",
  "nd.runs.loadFailed": "Run history could not be loaded. The displayed content may not be up to date.",
  "nd.runs.loadMore": "Load more",
  "nd.runs.latest": "Latest",
  "nd.runs.pin": "Pin this version",
  "nd.runs.unpin": "Unpin",

  "nd.results.files": "Products",
  "nd.results.dir": "Folder",
  "nd.results.inDir": "In {dir}",
  "nd.results.running": "Still running; products are listed once it finishes.",

  "nd.card.params": "{count} {count|param|params}",
};

export type NodeDetailT = (
  key: NodeDetailKey,
  params?: Record<string, string | number>,
) => string;

export function useNodeDetailT(): NodeDetailT {
  const { lang } = useLang();
  // Stable per language: sections list it in effect and memo dependencies.
  return useCallback<NodeDetailT>(
    (key, params) => interpolate((lang === "en" ? en : zh)[key], params),
    [lang],
  );
}

/** For a React root outside the language context (the canvas card). */
export function translateNodeDetail(
  lang: Lang,
  key: NodeDetailKey,
  params?: Record<string, string | number>,
): string {
  return interpolate((lang === "en" ? en : zh)[key], params);
}

export const nodeDetailZh = zh;
export const nodeDetailEn = en;
