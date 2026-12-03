/**
 * 工作台流程的生命周期文案：已关闭的流程与重新打开、助手新建流程的提示、整组取消的结果。
 * 单独成片，理由同 `workbench-tabs.ts`：避开主词典的并行改动；键名按 `wbLife.*`。
 *
 * 占位写法与主词典一致：`{name}`，英文复数 `{name|one|other}`（中文不写）。
 */
"use client";

import { interpolate, useLang } from "./index";

const zh = {
  "wbLife.closed.button": "已关闭的流程（{count}）",
  "wbLife.closed.title": "已关闭的流程",
  "wbLife.closed.hint": "关闭只是隐藏流程：节点、运行记录和产物都保留，重新打开后与关闭前一致。",
  "wbLife.closed.empty": "没有已关闭的流程。",
  "wbLife.closed.closedAt": "关闭于 {time}",
  "wbLife.closed.steps": "{count} 步",
  "wbLife.closed.reopen": "重新打开",
  "wbLife.closed.reopenNamed": "重新打开 {name}",
  "wbLife.closed.hide": "收起",
  "wbLife.none.title": "当前没有打开的流程",
  "wbLife.none.bodyClosed": "已关闭 {count} 个流程，可从「已关闭的流程」重新打开，也可新建一个流程。",
  "wbLife.none.bodyEmpty": "此会话的文档中没有可显示的流程，可新建一个流程。",
  "wbLife.none.new": "新建流程",
  "wbLife.none.show": "查看已关闭的流程",
  "wbLife.agentTab.text": "助手新建了流程「{name}」，当前视图未切换。",
  "wbLife.agentTab.switch": "切换到该流程",
  "wbLife.agentTab.dismiss": "忽略",
  "wbLife.readStale": "无法读取最新的流程内容，当前显示的可能不是最新状态。",
  "wbLife.cancel.done": "已取消运行，共停止 {count} 个步骤。",
  "wbLife.cancel.doneNone": "已取消运行，没有仍在进行的步骤。",
  "wbLife.cancel.notFound": "未找到该运行。后端可能已重启，运行已不在进行，请刷新后查看实际状态。",
  "wbLife.cancel.timeout": "取消请求超过 {seconds} 秒未收到答复，运行可能仍在停止中，请稍后查看状态。",
  "wbLife.cancel.failed": "取消失败（{detail}），请稍后重试。",
  "wbLife.cancel.network": "网络错误",
  "wbLife.cancel.noRun": "没有找到仍在进行的运行，无法取消。",
  "wbLife.cancel.partial": "已取消 {ok} 个运行（共停止 {count} 个步骤），另有 {fail} 个运行未能取消：{reasons}。这些运行可能仍在进行。",
  "wbLife.cancel.r.notFound": "未找到该运行",
  "wbLife.cancel.r.timeout": "超过 {seconds} 秒无答复",
  "wbLife.stop.confirmSplit": "确认停止当前运行？进行中 {running} 项，等待资源 {queued} 项。已写出的中间结果会保留。",
  "wbLife.stop.confirmRun": "确认取消当前运行？尚未开始的步骤不会再运行，已写出的中间结果会保留。",
  "wbLife.cancel.foreignOwner": "该运行由另一个后端进程执行。已登记取消请求，但本进程无法终止它，请稍后刷新查看状态。",
  "wbLife.cancel.r.foreignOwner": "由另一个后端进程执行，已登记取消请求",
  "wbLife.submit.runActive": "该流程已有一次运行在进行，请等待其结束，或先取消当前运行。",
  "wbLife.submit.runActive.action": "取消当前运行",
  "wbLife.submit.recordFailed": "运行记录暂时无法写入，本次运行没有启动。请稍后重试。",
  "wbLife.submit.staleTab": "该流程在提交前已被修改，请重新载入后再运行。",
  "wbLife.submit.closed": "该流程已被关闭，未提交运行。可从「已关闭的流程」重新打开后再运行。",
  "wbLife.submit.noAnswer": "提交请求未得到答复，运行可能已经开始。请先查看运行记录，确认没有新运行后再重试。",
  "wbLife.sync.changed": "流程「{name}」已在别处修改，本窗口对该部分的未保存改动已放弃。",
  "wbLife.sync.closed": "流程「{name}」已被关闭，未保存的改动已放弃。可在「已关闭的流程」中重新打开。",
  "wbLife.sync.closedElsewhere": "当前显示的流程「{name}」已在别处关闭，已切换到其他流程。",
  "wbLife.sync.missing": "流程「{name}」在后端已不存在，已从画布移除。",
  "wbLife.sync.exists": "已存在同名标识的流程「{name}」，已采用后端的版本，本窗口新建的流程未保存。",
  "wbLife.sync.refused": "保存被后端拒绝：{detail}",
} as const;

export type WorkbenchLifecycleKey = keyof typeof zh;

const en: Record<WorkbenchLifecycleKey, string> = {
  "wbLife.closed.button": "Closed graphs ({count})",
  "wbLife.closed.title": "Closed graphs",
  "wbLife.closed.hint": "Closing only hides a graph: its nodes, run records and products are kept, and a reopened graph is as it was when closed.",
  "wbLife.closed.empty": "No closed graphs.",
  "wbLife.closed.closedAt": "Closed {time}",
  "wbLife.closed.steps": "{count} {count|step|steps}",
  "wbLife.closed.reopen": "Reopen",
  "wbLife.closed.reopenNamed": "Reopen {name}",
  "wbLife.closed.hide": "Hide",
  "wbLife.none.title": "No graph is open",
  "wbLife.none.bodyClosed": "{count} {count|graph is|graphs are} closed. Reopen one from “Closed graphs”, or create a new graph.",
  "wbLife.none.bodyEmpty": "This session's document has no graph to show. Create a new graph.",
  "wbLife.none.new": "New graph",
  "wbLife.none.show": "Show closed graphs",
  "wbLife.agentTab.text": "The assistant created the graph “{name}”. Your view was not switched.",
  "wbLife.agentTab.switch": "Switch to it",
  "wbLife.agentTab.dismiss": "Dismiss",
  "wbLife.readStale": "The latest graph content could not be read; what is shown may be out of date.",
  "wbLife.cancel.done": "Run cancelled; {count} {count|step|steps} stopped.",
  "wbLife.cancel.doneNone": "Run cancelled; no step was still going.",
  "wbLife.cancel.notFound": "The run was not found. The backend may have restarted and the run is no longer going; refresh to see its actual state.",
  "wbLife.cancel.timeout": "No answer to the cancel request within {seconds} s. The run may still be stopping; check its state shortly.",
  "wbLife.cancel.failed": "Cancel failed ({detail}); please try again.",
  "wbLife.cancel.network": "network error",
  "wbLife.cancel.noRun": "No run in progress was found, so there is nothing to cancel.",
  "wbLife.cancel.partial": "{ok} {ok|run|runs} cancelled ({count} {count|step|steps} stopped); {fail} {fail|run|runs} could not be cancelled: {reasons}. Those runs may still be going.",
  "wbLife.cancel.r.notFound": "run not found",
  "wbLife.cancel.r.timeout": "no answer within {seconds} s",
  "wbLife.stop.confirmSplit": "Stop the current run? {running} {running|step is|steps are} in progress and {queued} {queued|step is|steps are} waiting for resources. Results already written are kept.",
  "wbLife.stop.confirmRun": "Cancel the current run? Steps that have not started will not run; results already written are kept.",
  "wbLife.cancel.foreignOwner": "This run is executed by another backend process. The cancel request was recorded, but this process cannot end it; check its state again shortly.",
  "wbLife.cancel.r.foreignOwner": "run belongs to another backend process; cancel request recorded",
  "wbLife.submit.runActive": "This graph already has a run in progress. Wait for it to finish, or cancel the current run first.",
  "wbLife.submit.runActive.action": "Cancel current run",
  "wbLife.submit.recordFailed": "The run record could not be written for now, so this run did not start. Please try again shortly.",
  "wbLife.submit.staleTab": "This graph was changed before it was submitted. Reload it and run again.",
  "wbLife.submit.closed": "This graph was closed, so no run was submitted. Reopen it from “Closed graphs” and run again.",
  "wbLife.submit.noAnswer": "The submit request got no answer, so the run may have started. Check the run history for a new run before trying again.",
  "wbLife.sync.changed": "The graph “{name}” was changed elsewhere; your unsaved changes to that part were discarded.",
  "wbLife.sync.closed": "The graph “{name}” was closed; unsaved changes were discarded. Reopen it from “Closed graphs”.",
  "wbLife.sync.closedElsewhere": "The graph “{name}” you were viewing was closed elsewhere; another graph is shown.",
  "wbLife.sync.missing": "The graph “{name}” no longer exists on the backend and was removed from the canvas.",
  "wbLife.sync.exists": "A graph with the same identifier, “{name}”, already exists; the backend's version was kept and the graph created in this window was not saved.",
  "wbLife.sync.refused": "The backend refused to save: {detail}",
};

export type WorkbenchLifecycleT = (
  key: WorkbenchLifecycleKey,
  params?: Record<string, string | number>,
) => string;

export function useLifecycleT(): WorkbenchLifecycleT {
  const { lang } = useLang();
  const table: Record<WorkbenchLifecycleKey, string> = lang === "en" ? en : zh;
  return (key, params) => interpolate(table[key], params);
}

export const workbenchLifecycleZh = zh;
export const workbenchLifecycleEn = en;
