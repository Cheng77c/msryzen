/**
 * 会话命名的界面文案（侧栏会话行菜单：重命名、重新生成标题）。暂放在单独文件的理由与
 * `session-delete.ts` 相同：新键先住在这里，集成时折进主词典。
 *
 * 文案规则：书面，不用「你」和语气词，不出现函数名、接口名。
 */
"use client";

import { useLang } from "./index";

const zh = {
  "st.menu.rename": "重命名",
  "st.menu.regenerate": "重新生成标题",
  "st.rename.input": "会话名称",
  "st.rename.hint": "1–80 个字符；清空后恢复为自动生成的标题",
  "st.rename.tooLong": "名称不能超过 80 个字符",
  "st.rename.failed": "重命名失败，未作更改",
  "st.regenerate.failed": "重新生成标题失败，未作更改",
  "st.regenerate.none": "暂时无法生成标题，保持原标题",
} as const;

export type SessionTitleKey = keyof typeof zh;

const en: Record<SessionTitleKey, string> = {
  "st.menu.rename": "Rename",
  "st.menu.regenerate": "Regenerate title",
  "st.rename.input": "Conversation name",
  "st.rename.hint": "1–80 characters; clear it to return to the generated title",
  "st.rename.tooLong": "The name cannot exceed 80 characters",
  "st.rename.failed": "Rename failed; nothing was changed",
  "st.regenerate.failed": "Could not regenerate the title; nothing was changed",
  "st.regenerate.none": "No title could be generated; the current title is kept",
};

export type SessionTitleT = (key: SessionTitleKey) => string;

export function useSessionTitleT(): SessionTitleT {
  const { lang } = useLang();
  return (key) => (lang === "en" ? en : zh)[key];
}
