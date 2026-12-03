/**
 * 停靠栏「文件」页签与产物查看器的界面文案。单独成片，理由同 `permissions.ts`：
 * 避开主词典的并行改动；键名按 `fa.*` 取好，集成时可直接折进 `zh.ts` / `en.ts`。
 *
 * 占位写法与主词典一致：`{name}`，英文复数 `{name|one|other}`（中文不写）。
 */
"use client";

import { interpolate, useLang } from "./index";

const zh = {
  "fa.tree.label": "工作区文件",
  "fa.tree.filter": "按文件名筛选",
  "fa.tree.filterHint": "只在已展开过的文件夹中筛选",
  "fa.tree.clearFilter": "清除筛选",
  "fa.tree.noMatch": "已加载的文件中没有匹配项。",
  "fa.tree.collapseAll": "全部收起",
  "fa.tree.listFailed": "无法列出此文件夹：{error}",
  "fa.tree.retry": "重试",
  "fa.tree.path": "所选文件的路径",
  "fa.tree.dataUnit": "数据目录",
  "fa.tree.runArtifacts": "运行产物",
  "fa.tree.exposureFailed": "无法取得已添加的数据目录列表，这些目录可能未显示。",
  "fa.preview.dataUnit": "这是一个数据目录（如 Bruker 的 .d），内部文件合起来才是一份数据，不逐个预览。引用或绑定时请选择整个目录。",
  "fa.kind.folder": "文件夹",
  "fa.kind.table": "表格",
  "fa.kind.markdown": "Markdown 文档",
  "fa.kind.json": "JSON",
  "fa.kind.text": "文本",
  "fa.kind.log": "日志",
  "fa.kind.code": "代码",
  "fa.kind.image": "图片",
  "fa.kind.msdata": "质谱数据",
  "fa.kind.fasta": "FASTA 序列",
  "fa.kind.archive": "压缩包",
  "fa.kind.pdf": "PDF",
  "fa.kind.other": "文件",
  "fa.preview.truncated": "仅显示前 {n} 行",
  "fa.preview.lineNumbers": "显示行号",
  "fa.preview.wrap": "自动换行",
  "fa.preview.notJson": "无法按 JSON 解析（可能只读取了开头部分），以下为原文。",
  "fa.preview.imageHint": "图片不在文件页签中预览；已登记为产物的图片可在「产物」中查看。",
  "fa.err.outside": "该文件不在本对话的工作区内，无法读取。",
  "fa.err.missing": "文件不存在，可能已被移动或删除。",
  "fa.table.sortBy": "按 {name} 排序",
  "fa.table.filter": "筛选行",
  "fa.table.rows": "共 {n} 行",
  "fa.table.rowsRead": "已读取前 {n} 行",
  "fa.table.matched": "匹配 {m} / {n} 行",
  "fa.table.shown": "已显示前 {shown} 行",
  "fa.table.more": "再显示 {n} 行",
  "fa.table.noMatch": "没有匹配的行。",
  "fa.json.items": "{n} 项",
  "fa.json.keys": "{n} 个键",
  "fa.json.showAll": "显示其余 {n} 项",
  "fa.text.more": "再显示 {n} 行",
  "fa.image.zoomIn": "放大",
  "fa.image.zoomOut": "缩小",
  "fa.image.fit": "适应窗口",
  "fa.image.actual": "原始大小",
  "fa.image.toggle": "点击在适应窗口与原始大小之间切换",
  "fa.art.back": "返回产物列表",
  "fa.art.loading": "正在加载产物……",
  "fa.art.loadFailed": "无法加载产物：{error}",
  "fa.art.unsupported": "当前界面无法显示「{kind}」类型的产物，可用工具栏中的「下载」打开原文件。",
  "fa.art.copyLink": "复制链接",
  "fa.art.copyFailed": "复制失败",
} as const;

export type FilesArtifactsKey = keyof typeof zh;

const en: Record<FilesArtifactsKey, string> = {
  "fa.tree.label": "Workspace files",
  "fa.tree.filter": "Filter by file name",
  "fa.tree.filterHint": "Only folders opened so far are searched",
  "fa.tree.clearFilter": "Clear filter",
  "fa.tree.noMatch": "No loaded file matches.",
  "fa.tree.collapseAll": "Collapse all",
  "fa.tree.listFailed": "Could not list this folder: {error}",
  "fa.tree.retry": "Retry",
  "fa.tree.path": "Path of the selected file",
  "fa.tree.dataUnit": "Data folder",
  "fa.tree.runArtifacts": "Run artifacts",
  "fa.tree.exposureFailed": "The list of added data directories could not be loaded; they may not be shown.",
  "fa.preview.dataUnit": "This is a data folder (such as a Bruker .d). Its files make up one dataset together and are not previewed one by one. Cite or bind the whole folder.",
  "fa.kind.folder": "Folder",
  "fa.kind.table": "Table",
  "fa.kind.markdown": "Markdown document",
  "fa.kind.json": "JSON",
  "fa.kind.text": "Text",
  "fa.kind.log": "Log",
  "fa.kind.code": "Code",
  "fa.kind.image": "Image",
  "fa.kind.msdata": "Mass spectrometry data",
  "fa.kind.fasta": "FASTA sequences",
  "fa.kind.archive": "Archive",
  "fa.kind.pdf": "PDF",
  "fa.kind.other": "File",
  "fa.preview.truncated": "Showing the first {n} {n|line|lines}",
  "fa.preview.lineNumbers": "Line numbers",
  "fa.preview.wrap": "Wrap lines",
  "fa.preview.notJson": "Not valid JSON (perhaps only the beginning was read); showing the raw text.",
  "fa.preview.imageHint": "Images are not previewed in Files; an image registered as an artifact can be viewed under Artifacts.",
  "fa.err.outside": "This file is outside this conversation's workspace and cannot be read.",
  "fa.err.missing": "The file does not exist; it may have been moved or deleted.",
  "fa.table.sortBy": "Sort by {name}",
  "fa.table.filter": "Filter rows",
  "fa.table.rows": "{n} {n|row|rows}",
  "fa.table.rowsRead": "First {n} {n|row|rows} read",
  "fa.table.matched": "{m} of {n} rows match",
  "fa.table.shown": "Showing the first {shown}",
  "fa.table.more": "Show {n} more",
  "fa.table.noMatch": "No row matches.",
  "fa.json.items": "{n} {n|item|items}",
  "fa.json.keys": "{n} {n|key|keys}",
  "fa.json.showAll": "Show the other {n}",
  "fa.text.more": "Show {n} more {n|line|lines}",
  "fa.image.zoomIn": "Zoom in",
  "fa.image.zoomOut": "Zoom out",
  "fa.image.fit": "Fit to view",
  "fa.image.actual": "Actual size",
  "fa.image.toggle": "Click to switch between fit and actual size",
  "fa.art.back": "Back to artifacts",
  "fa.art.loading": "Loading artifact…",
  "fa.art.loadFailed": "Could not load the artifact: {error}",
  "fa.art.unsupported": "This client cannot display artifacts of type “{kind}”. Use Download in the toolbar to open the original file.",
  "fa.art.copyLink": "Copy link",
  "fa.art.copyFailed": "Copy failed",
};

export type FilesArtifactsT = (
  key: FilesArtifactsKey,
  params?: Record<string, string | number>,
) => string;

export function useFilesArtifactsT(): FilesArtifactsT {
  const { lang } = useLang();
  const table: Record<FilesArtifactsKey, string> = lang === "en" ? en : zh;
  return (key, params) => interpolate(table[key], params);
}

export const filesArtifactsZh = zh;
export const filesArtifactsEn = en;
