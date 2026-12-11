/**
 * desk-S2D（工具信任控制面）新增的界面文案，**暂放**在这里。
 *
 * 缘由与 `settings-extensions.ts` 一字不差：`drift.test.ts` 禁止 `src/**` 出现
 * 中文界面字面量，而 `TranslationKey = keyof typeof zh`；主词典 `zh.ts` / `en.ts`
 * 归集成负责人串行修改，本轨道不碰。集成时把两张表折进主词典、把
 * `useToolTrustT()` 换回 `useT()`、删掉本文件即可。
 *
 * 文案约定（设计稿 §1）：确认记录防的是「受控的工具接口与声明式包」，**不防已经
 * 获准运行的代码**——那段代码以当前用户的全部权限运行，能改这里的任何记录。
 * 界面不许写成「agent 改不了」。
 */
"use client";

import { useLang } from "./index";

const zh = {
  "settings.nav.installedPrograms": "已装工具",

  "trust.title": "已装工具",
  "trust.note":
    "这里列出本机已安装的质谱软件（只读查找，不会运行它们）。确认之后，对话中接入的工具才能调用这个程序；程序文件被替换、升级或挪动位置后，确认自动失效，需要重新确认。",
  "trust.limit":
    "确认记录用来管住工具接口和工具包声明，挡不住已经获准运行的代码：那段代码以当前用户的全部权限运行，可以改动本机上包括这些记录在内的任何文件。",
  "trust.notApplied": "当前隔离模式下，工具的运行由隔离环境把关，确认记录暂不影响能否运行。",
  "trust.notAppliedDesktop":
    "当前桌面模式下，工具直接以本机用户权限运行（无隔离环境），确认记录目前仅作留痕，暂不影响能否运行。",
  "trust.notAppliedNeutral": "确认记录暂不影响工具能否运行。",
  "trust.loading": "正在查找…",
  "trust.empty": "没有找到已知的质谱软件，也没有确认记录。",
  "trust.unavailable": "已装工具的信息暂时无法读取：{error}",
  "trust.counts": "找到 {found} 个 · 已确认 {confirmed} 个",

  "trust.column.program": "程序",
  "trust.column.version": "版本",
  "trust.column.foundBy": "来源",
  "trust.column.status": "状态",
  "trust.column.actions": "操作",

  "trust.foundBy.registry": "安装记录",
  "trust.foundBy.app_paths": "应用路径登记",
  "trust.foundBy.path": "系统路径",
  "trust.foundBy.common_dir": "常见安装目录",
  "trust.foundBy.install_dir": "安装目录",
  "trust.foundBy.record": "确认记录",

  "trust.state.confirmed": "已确认",
  "trust.state.stale": "已失效",
  "trust.state.revoked": "已撤销",
  "trust.state.unconfirmed": "未确认",
  "trust.state.missing": "找不到文件",
  "trust.staleHint": "程序文件或位置已变化，需要重新确认。",

  "trust.confirm": "确认",
  "trust.reconfirm": "重新确认",
  "trust.revoke": "撤销",
  "trust.confirmPrompt":
    "确认「{path}」？\n\n确认后，对话中接入的工具可以调用这个程序；它以当前用户的全部权限运行，可以读写当前用户能访问的任何文件。",
  "trust.revokePrompt": "撤销对「{path}」的确认？撤销后依赖它的工具将不能运行。",
  "trust.toast.confirmed": "已确认 {path}",
  "trust.toast.revoked": "已撤销 {path}",
  "trust.toast.failed": "操作未完成：{error}",
};

const en: Record<keyof typeof zh, string> = {
  "settings.nav.installedPrograms": "Installed programs",

  "trust.title": "Installed programs",
  "trust.note":
    "Mass-spectrometry software found on this computer (found by reading only; none of it is run). Once a program is confirmed, tools integrated in a conversation may call it. If the program file is replaced, upgraded or moved, the confirmation lapses and has to be given again.",
  "trust.limit":
    "Confirmations govern the tool interfaces and tool pack declarations. They do not stop code that has already been allowed to run: such code runs with the current user's full rights and can change any file on this computer, these records included.",
  "trust.notApplied":
    "In sandbox mode, tools run inside an isolated environment; confirmations do not currently decide whether a tool may run.",
  "trust.notAppliedDesktop":
    "In desktop mode, tools run directly with the current user's rights without an isolated environment; confirmations are recorded only and do not currently decide whether a tool may run.",
  "trust.notAppliedNeutral": "Confirmations do not currently decide whether a tool may run.",
  "trust.loading": "Searching…",
  "trust.empty": "No known mass-spectrometry software was found and nothing has been confirmed.",
  "trust.unavailable": "Installed programs could not be read: {error}",
  "trust.counts": "{found} found · {confirmed} confirmed",

  "trust.column.program": "Program",
  "trust.column.version": "Version",
  "trust.column.foundBy": "Found in",
  "trust.column.status": "Status",
  "trust.column.actions": "Actions",

  "trust.foundBy.registry": "Installed programs list",
  "trust.foundBy.app_paths": "Registered application path",
  "trust.foundBy.path": "System path",
  "trust.foundBy.common_dir": "Common install folder",
  "trust.foundBy.install_dir": "Install directory",
  "trust.foundBy.record": "Confirmation record",

  "trust.state.confirmed": "Confirmed",
  "trust.state.stale": "Lapsed",
  "trust.state.revoked": "Revoked",
  "trust.state.unconfirmed": "Not confirmed",
  "trust.state.missing": "File not found",
  "trust.staleHint": "The program file or its location changed; confirm it again.",

  "trust.confirm": "Confirm",
  "trust.reconfirm": "Confirm again",
  "trust.revoke": "Revoke",
  "trust.confirmPrompt":
    "Confirm \"{path}\"?\n\nTools integrated in a conversation will be able to call this program. It runs with the current user's full rights and can read and write any file the current user can access.",
  "trust.revokePrompt": "Revoke the confirmation of \"{path}\"? Tools that depend on it will no longer run.",
  "trust.toast.confirmed": "Confirmed {path}",
  "trust.toast.revoked": "Revoked {path}",
  "trust.toast.failed": "The action did not complete: {error}",
};

export type ToolTrustKey = keyof typeof zh;

function fill(text: string, params?: Record<string, string | number>): string {
  if (!params) return text;
  return text.replace(/\{(\w+)\}/g, (whole, key: string) =>
    key in params ? String(params[key]) : whole,
  );
}

/** 用法与 `useT()` 一致，只是认的是上面这张表。 */
export function useToolTrustT(): (
  key: ToolTrustKey,
  params?: Record<string, string | number>,
) => string {
  const { lang } = useLang();
  return (key, params) => fill(lang === "en" ? en[key] : zh[key], params);
}
