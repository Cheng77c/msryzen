/**
 * 工作台「待决策」界面文案（P3-D2）。单独成片，理由同 `workbench-refusal.ts`；键名按 `wbDec.*`。
 *
 * 占位写法与主词典一致：`{name}`，英文复数 `{name|one|other}`（中文不写）。
 */
import { interpolate, useLang, type Lang } from "./index";

const zh = {
  "wbDec.title": "待决策：部分样本运行失败",
  "wbDec.lead": "共 {count} 个样本在运行中失败，其余样本已完成。请选择如何继续。",
  "wbDec.pass": "第 {pass} 轮",
  "wbDec.loading": "正在读取失败信息…",
  "wbDec.loadFailed": "未能读取失败信息，请稍后重试。",
  "wbDec.reload": "重新读取",
  "wbDec.col.sample": "样本",
  "wbDec.col.step": "步骤",
  "wbDec.col.reason": "失败原因",
  "wbDec.noReason": "未记录原因",
  "wbDec.noSample": "（未标明样本）",
  "wbDec.repeat": "已失败 {count} 次",
  "wbDec.skipped": "因此未运行的步骤：{steps}",
  "wbDec.retry": "只重跑失败的分片",
  "wbDec.retryHint": "其余样本的结果保留，仅重新运行上述失败的分片。",
  "wbDec.exclude": "排除这些样本后继续",
  "wbDec.excludeHint": "排除须包含全部失败样本，不能少选；汇总只使用未排除的样本。",
  "wbDec.excludeUnavailable": "存在未标明样本的失败，无法按样本排除。",
  "wbDec.excludedList": "将排除的样本",
  "wbDec.alsoGraph": "同时从该流程排除这些样本",
  "wbDec.alsoGraphHint": "写入本流程的样本排除列表，之后的运行同样不含这些样本；不勾选则只对本次运行生效。",
  "wbDec.accept": "接受结果并继续",
  "wbDec.acceptHint": "忽略此次校验失败并继续运行后续步骤，将记录原因。",
  "wbDec.acceptReasonLabel": "继续原因（可选）",
  "wbDec.acceptReasonPlaceholder": "可选：填写接受并继续的理由",
  "wbDec.verifyTitle": "待决策：工作流校验未通过",
  "wbDec.verifyLead": "步骤 {step} 有 {count} 项校验未通过，后续步骤已暂停。请选择如何继续。",
  "wbDec.submitting": "决定已提交，正在继续运行…",
  "wbDec.submitted": "决定已提交。",
  "wbDec.graphDone": "已同时将这些样本写入本流程的排除列表。",
  "wbDec.graphNoSamples": "本次运行已继续，但本流程当前没有引用样本清单，排除列表未写入。",
  "wbDec.graphFailed": "运行已继续，但未能把这些样本从流程中排除，请稍后在样本设置里手动排除。",
  "wbDec.graphChanged": "运行已继续。当前流程已改用其他样本清单，排除列表未写入；这些样本在本次运行中已排除。",
  "wbDec.graphRetry": "重试排除",
  "wbDec.remedy.text": "已选择将样本 {samples} 从流程中排除，但本流程的排除列表尚未写入。",
  "wbDec.remedy.unsure": "排除决定的提交结果尚未确认；确认后才能写入本流程的排除列表。样本：{samples}",
  "wbDec.remedy.btn": "从流程排除",
  "wbDec.remedy.dismiss": "忽略",
  "wbDec.remedy.notYet": "排除决定尚未确认，暂不写入，请稍后再试。",
  "wbDec.err.taken": "该决策已被处理，已刷新显示。",
  "wbDec.err.notPending": "该运行已不在等待决策，已刷新显示。",
  "wbDec.err.incomplete": "排除须包含全部失败样本。",
  "wbDec.err.empty": "排除后没有剩余样本，无法继续。",
  "wbDec.err.invalid": "决策内容无效，请刷新后重试。",
  "wbDec.err.network": "提交未成功，请检查连接后重试。",
  "wbDec.err.other": "提交未成功，请稍后重试。",
  "wbDec.state.aria": "待决策",
} as const;

export type WorkbenchDecisionKey = keyof typeof zh;

const en: Record<WorkbenchDecisionKey, string> = {
  "wbDec.title": "Decision needed: some samples failed",
  "wbDec.lead": "{count} {count|sample|samples} failed during the run; the others finished. Choose how to continue.",
  "wbDec.pass": "Pass {pass}",
  "wbDec.loading": "Reading the failures…",
  "wbDec.loadFailed": "The failures could not be read. Try again shortly.",
  "wbDec.reload": "Read again",
  "wbDec.col.sample": "Sample",
  "wbDec.col.step": "Step",
  "wbDec.col.reason": "Reason",
  "wbDec.noReason": "No reason recorded",
  "wbDec.noSample": "(sample not named)",
  "wbDec.repeat": "Failed {count} times",
  "wbDec.skipped": "Steps that did not run as a result: {steps}",
  "wbDec.retry": "Run only the failed shards again",
  "wbDec.retryHint": "The results of the other samples are kept; only the failed shards above run again.",
  "wbDec.exclude": "Exclude these samples and continue",
  "wbDec.excludeHint": "The exclusion must contain every failed sample; the summary uses only the samples that remain.",
  "wbDec.excludeUnavailable": "A failure does not name its sample, so samples cannot be excluded.",
  "wbDec.excludedList": "Samples to exclude",
  "wbDec.alsoGraph": "Also exclude these samples from the graph",
  "wbDec.alsoGraphHint": "Writes them to this graph's exclusion list, so later runs leave them out too. Unticked, the exclusion applies to this run only.",
  "wbDec.accept": "Accept and continue",
  "wbDec.acceptHint": "Acknowledge the failed check and resume downstream steps with an optional reason.",
  "wbDec.acceptReasonLabel": "Reason to continue (optional)",
  "wbDec.acceptReasonPlaceholder": "Optional reason for accepting this check",
  "wbDec.verifyTitle": "Decision needed: verification failed",
  "wbDec.verifyLead": "{count} check(s) failed at step {step}; downstream steps are paused. Choose how to continue.",
  "wbDec.submitting": "Decision sent; the run is continuing…",
  "wbDec.submitted": "Decision sent.",
  "wbDec.graphDone": "The samples were also written to this graph's exclusion list.",
  "wbDec.graphNoSamples": "The run continues, but this graph no longer refers to a sample manifest, so no exclusion list was written.",
  "wbDec.graphFailed": "The run continues, but the samples could not be excluded from the graph. Exclude them in the sample settings later.",
  "wbDec.graphChanged": "The run continues. The graph now uses another sample manifest, so its exclusion list was not written; the samples are excluded from this run.",
  "wbDec.graphRetry": "Try again",
  "wbDec.remedy.text": "The samples {samples} were chosen for exclusion, but the graph's exclusion list has not been written.",
  "wbDec.remedy.unsure": "Whether the exclusion decision was accepted is not confirmed yet; the graph's exclusion list is written once it is. Samples: {samples}",
  "wbDec.remedy.btn": "Exclude from the graph",
  "wbDec.remedy.dismiss": "Dismiss",
  "wbDec.remedy.notYet": "The exclusion decision is not confirmed yet, so nothing was written. Try again shortly.",
  "wbDec.err.taken": "That decision was already taken; the view was refreshed.",
  "wbDec.err.notPending": "The run no longer waits for a decision; the view was refreshed.",
  "wbDec.err.incomplete": "The exclusion must contain every failed sample.",
  "wbDec.err.empty": "No sample would remain, so the run cannot continue.",
  "wbDec.err.invalid": "The decision is not valid. Refresh and try again.",
  "wbDec.err.network": "The decision was not sent. Check the connection and try again.",
  "wbDec.err.other": "The decision was not sent. Try again shortly.",
  "wbDec.state.aria": "Decision needed",
};

export type WorkbenchDecisionT = (key: WorkbenchDecisionKey, params?: Record<string, string | number>) => string;

export function decisionT(lang: Lang): WorkbenchDecisionT {
  const table: Record<WorkbenchDecisionKey, string> = lang === "en" ? en : zh;
  return (key, params) => interpolate(table[key], params);
}

export function useDecisionT(): WorkbenchDecisionT {
  const { lang } = useLang();
  return decisionT(lang);
}

export const workbenchDecisionZh = zh;
export const workbenchDecisionEn = en;
