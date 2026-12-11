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
  "nd.params.showAll": "显示全部参数",
  "nd.params.showCore": "只显示核心参数",
  "nd.params.passthrough.label": "原生参数透传",
  "nd.params.passthrough.help": "直接传给工具的额外命令行参数；受保护的参数会被拒绝。",
  "nd.params.loadError": "参数定义加载失败，无法编辑参数。",
  "nd.params.loadErrorDetail": "参数定义加载失败：{reason}",
  "nd.params.loading": "正在加载参数定义…",
  "nd.params.retry": "重试",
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

  // Result verification
  "nd.verify.title": "结果校验",
  "nd.verify.domainVerified": "领域已验证",
  "nd.verify.formatValid": "格式有效",
  "nd.verify.unverified": "未验证",
  "nd.verify.reason.exit_failed": "进程退出状态未通过检查",
  "nd.verify.reason.output_missing": "缺少必需产物或产物为空",
  "nd.verify.reason.table_empty": "结果表缺少有效数据行",
  "nd.verify.reason.table_empty.file": "{file} 缺少有效数据行",
  "nd.verify.reason.log_error": "运行日志中检测到错误记录",
  "nd.verify.reason.format_invalid": "产物格式校验未通过",
  "nd.verify.reason.format_invalid.file": "{file} 格式校验未通过",
  "nd.verify.reason.unchecked_type": "该产物类型暂无格式检查器",
  "nd.verify.reason.unchecked_type.file": "{file} 暂无可用格式检查器",
  "nd.verify.reason.checker_error": "校验过程中发生内部异常",
  "nd.verify.reason.checker_error.file": "{file} 校验时发生异常",
  "nd.verify.reason.not_checked": "尚未完成结果校验",
  "nd.verify.reason.not_checked.file": "{file} 未完成校验",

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
  "nd.params.showAll": "Show all parameters",
  "nd.params.showCore": "Show core parameters only",
  "nd.params.passthrough.label": "Native options",
  "nd.params.passthrough.help": "Extra command-line options passed to the tool as is; protected options are rejected.",
  "nd.params.loadError": "Failed to load parameter schema.",
  "nd.params.loadErrorDetail": "Failed to load parameter schema: {reason}",
  "nd.params.loading": "Loading parameters…",
  "nd.params.retry": "Retry",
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

  "nd.verify.title": "Result verification",
  "nd.verify.domainVerified": "Domain verified",
  "nd.verify.formatValid": "Format valid",
  "nd.verify.unverified": "Unverified",
  "nd.verify.reason.exit_failed": "Process exit check failed",
  "nd.verify.reason.output_missing": "Required output is missing or empty",
  "nd.verify.reason.table_empty": "Result table has no data rows",
  "nd.verify.reason.table_empty.file": "{file} has no data rows",
  "nd.verify.reason.log_error": "Error entries detected in run log",
  "nd.verify.reason.format_invalid": "Output format check failed",
  "nd.verify.reason.format_invalid.file": "{file} failed format validation",
  "nd.verify.reason.unchecked_type": "No format checker registered for this output type",
  "nd.verify.reason.unchecked_type.file": "{file} has no registered format checker",
  "nd.verify.reason.checker_error": "An error occurred during verification",
  "nd.verify.reason.checker_error.file": "Verification error on {file}",
  "nd.verify.reason.not_checked": "Result verification was not completed",
  "nd.verify.reason.not_checked.file": "{file} was not checked",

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
