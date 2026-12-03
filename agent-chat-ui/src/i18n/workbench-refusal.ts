/**
 * 工作台「预检/提交被拒时的文件清单」文案（P2-E E6）。单独成片，理由同
 * `workbench-lifecycle.ts`：避开主词典的并行改动；键名按 `wbRefuse.*`。
 *
 * 占位写法与主词典一致：`{name}`，英文复数 `{name|one|other}`（中文不写）。
 */
import { interpolate, type Lang } from "./index";

const zh = {
  "wbRefuse.title": "以下输入文件未通过检查（{count} 个）",
  "wbRefuse.okTitle": "通过检查的文件（{count} 个）",
  "wbRefuse.resubmit": "其余文件已通过检查，去掉上面列出的文件后可以重新提交。",
  "wbRefuse.fixFirst": "请先处理上述问题后再运行。",
  "wbRefuse.dismiss": "关闭",
  "wbRefuse.sep": "；",
} as const;

export type WorkbenchRefusalKey = keyof typeof zh;

const en: Record<WorkbenchRefusalKey, string> = {
  "wbRefuse.title": "{count} input {count|file|files} failed the check",
  "wbRefuse.okTitle": "{count} {count|file|files} passed the check",
  "wbRefuse.resubmit": "The other files passed the check. Remove the files listed above and submit again.",
  "wbRefuse.fixFirst": "Resolve the problems above before running.",
  "wbRefuse.dismiss": "Dismiss",
  "wbRefuse.sep": "; ",
};

export type WorkbenchRefusalT = (
  key: WorkbenchRefusalKey,
  params?: Record<string, string | number>,
) => string;

/** The translator for `lang`; the panel passes the language it is shown in. */
export function refusalT(lang: Lang): WorkbenchRefusalT {
  const table: Record<WorkbenchRefusalKey, string> = lang === "en" ? en : zh;
  return (key, params) => interpolate(table[key], params);
}

export const workbenchRefusalZh = zh;
export const workbenchRefusalEn = en;
