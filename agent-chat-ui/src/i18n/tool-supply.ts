/**
 * 工具供给（P2-E E3）的界面文案，**暂放**在这里。理由与 `tool-availability.ts` 一字不差：
 * `drift.test.ts` 禁止 `src/**` 出现中文界面字面量，主词典 `zh.ts` / `en.ts` 归集成负责人
 * 串行修改，本轨道不碰；`drift.test.ts` 对 `i18n/` 目录整体放行，并按文本检查两张表
 * 键集合相等。集成时把两张表折进主词典、把 `useToolSupplyT()` 换回 `useT()`、删掉本文件。
 *
 * 文案约定：书面；不出现内部字段与函数名；「检测未完成」「依赖未确认」「缺失」是三句
 * 不同的话，不合并。
 */
"use client";

import { useLang } from "./index";

const zh = {
  "supply.status.missing": "缺失",
  "supply.status.unconfirmed": "需要确认",
  "supply.status.scanning": "检测未完成",
  "supply.status.detectOnly": "仅检测",
  "supply.source.bundled": "随包",
  "supply.source.installed": "已检测到",
  "supply.source.configured": "已指定路径",
  "supply.path.line": "程序位置：{path}",
  "supply.path.version": "版本 {version}",
  "supply.unconfirmed.hint": "到「已装工具」确认后才能运行。",
  "supply.configNote.badge": "按其他配置运行",
  "supply.action.setPath": "指定路径",
  "supply.action.clearPath": "清除指定",
  "supply.action.license": "确认许可证",
  "supply.action.redetect": "重新检测",
  "supply.action.redetecting": "正在检测……",
  "supply.dialog.cancel": "取消",
  "supply.dialog.save": "保存",
  "supply.dialog.saving": "正在保存……",
  "supply.path.title": "指定 {tool} 的程序位置",
  "supply.path.hint": "请填写程序文件的完整路径。保存前会检查该文件是否可用。",
  "supply.path.placeholder": "例如 D:\\Tools\\MSFragger\\MSFragger.jar",
  "supply.path.placeholderLinux": "例如 /home/<用户>/tools/MSFragger-4.4.jar",
  "supply.path.placeholderDarwin": "例如 /Users/<用户>/tools/MSFragger-4.4.jar",
  "supply.path.browse": "浏览……",
  "supply.license.title": "确认 {tool} 的许可证",
  "supply.license.confirmed": "已持有该工具的有效许可证",
  "supply.license.expires": "到期日（可选）",
  "supply.license.note": "这里只记录这项确认，不联网校验；商用须自行获得授权。",
  "supply.license.state.confirmed": "许可证：已确认",
  "supply.license.state.unconfirmed": "许可证：未确认",
  "supply.error.timeout": "请求超时，请稍后重试。",
  "supply.error.network": "无法连接后端，请稍后重试。",
  "supply.error.generic": "操作未成功。",
  "supply.toast.pathSaved": "已指定 {tool} 的程序位置",
  "supply.toast.pathCleared": "已清除 {tool} 的指定路径",
  "supply.toast.licenseSaved": "已记录 {tool} 的许可证确认",
  "supply.toast.redetected": "检测完成，共发现 {found} 个程序。",
  "supply.toast.redetectPartial": "检测未在限定时间内完成，部分工具可能未列出，可再次检测。",
  "supply.scan.unfinished": "本机工具检测尚未完成，部分工具暂显示为未完成。",
  "supply.scan.failed": "本机工具检测没有成功完成，部分工具的状态可能不准确。可以点「重新检测」再试一次。",
  "supply.scan.failedReadOnly": "本机工具检测没有成功完成，部分工具的状态可能不准确。",
  "supply.readOnly": "这是共享的演示服务器，工具设置只读，不能在这里修改。",
  "supply.detectOnly.title": "本机检测到、暂不能直接运行的程序",
  "supply.detectOnly.hint": "这些程序已找到，但产品暂时没有对应的工具定义，只列出、不能在流程中直接使用。",
} as const;

export type ToolSupplyKey = keyof typeof zh;

const en: Record<ToolSupplyKey, string> = {
  "supply.status.missing": "Missing",
  "supply.status.unconfirmed": "Needs confirmation",
  "supply.status.scanning": "Detection unfinished",
  "supply.status.detectOnly": "Detected only",
  "supply.source.bundled": "Bundled",
  "supply.source.installed": "Detected",
  "supply.source.configured": "Path set",
  "supply.path.line": "Program: {path}",
  "supply.path.version": "version {version}",
  "supply.unconfirmed.hint": "Confirm it under Installed programs before it can run.",
  "supply.configNote.badge": "Runs on other settings",
  "supply.action.setPath": "Set path",
  "supply.action.clearPath": "Clear path",
  "supply.action.license": "Confirm license",
  "supply.action.redetect": "Detect again",
  "supply.action.redetecting": "Detecting...",
  "supply.dialog.cancel": "Cancel",
  "supply.dialog.save": "Save",
  "supply.dialog.saving": "Saving...",
  "supply.path.title": "Set the program location of {tool}",
  "supply.path.hint": "Enter the full path of the program file. It is checked before it is saved.",
  "supply.path.placeholder": "For example D:\\Tools\\MSFragger\\MSFragger.jar",
  "supply.path.placeholderLinux": "For example /home/<user>/tools/MSFragger-4.4.jar",
  "supply.path.placeholderDarwin": "For example /Users/<user>/tools/MSFragger-4.4.jar",
  "supply.path.browse": "Browse...",
  "supply.license.title": "Confirm the license of {tool}",
  "supply.license.confirmed": "A valid license for this tool is held",
  "supply.license.expires": "Expiry date (optional)",
  "supply.license.note": "This only records the confirmation and is not checked online; commercial use needs your own authorization.",
  "supply.license.state.confirmed": "License: confirmed",
  "supply.license.state.unconfirmed": "License: not confirmed",
  "supply.error.timeout": "The request timed out. Please try again shortly.",
  "supply.error.network": "The backend could not be reached. Please try again shortly.",
  "supply.error.generic": "The operation did not succeed.",
  "supply.toast.pathSaved": "Program location of {tool} set",
  "supply.toast.pathCleared": "Path of {tool} cleared",
  "supply.toast.licenseSaved": "License confirmation of {tool} recorded",
  "supply.toast.redetected": "Detection finished; {found} {found|program|programs} found.",
  "supply.toast.redetectPartial": "Detection did not finish in time; some tools may not be listed. Detect again if needed.",
  "supply.scan.unfinished": "The scan of this machine has not finished; some tools show as unfinished for now.",
  "supply.scan.failed": "The scan of this machine did not complete, so some tool statuses may be inaccurate. Click \u201cDetect again\u201d to retry.",
  "supply.scan.failedReadOnly": "The scan of this machine did not complete, so some tool statuses may be inaccurate.",
  "supply.readOnly": "This is a shared demo server, so tool settings are read-only here.",
  "supply.detectOnly.title": "Programs found on this machine that cannot run yet",
  "supply.detectOnly.hint": "These programs were found, but the product has no tool definition for them yet; they are only listed.",
};

function fill(text: string, params?: Record<string, string | number>): string {
  if (!params) return text;
  // `{n|one|other}`: the English plural form of the main dictionary
  return text
    .replace(/\{(\w+)\|([^|}]*)\|([^}]*)\}/g, (whole, key: string, one: string, other: string) =>
      key in params ? (Number(params[key]) === 1 ? one : other) : whole)
    .replace(/\{(\w+)\}/g, (whole, key: string) => (key in params ? String(params[key]) : whole));
}

export function useToolSupplyT(): (key: ToolSupplyKey, params?: Record<string, string | number>) => string {
  const { lang } = useLang();
  return (key, params) => fill(lang === "en" ? en[key] : zh[key], params);
}
