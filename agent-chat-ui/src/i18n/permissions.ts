/**
 * 设置 → 权限 的界面文案。单独成片，理由同 `settings-shell.ts`：避开主词典的并行改动；
 * 键名按主词典的 `settings.*` 习惯取好，集成时可直接折进 `zh.ts` / `en.ts`。
 */
"use client";

import { useLang } from "./index";

const zh = {
  "settings.nav.permissions": "权限",
  "settings.permissions.group": "文件访问",
  "settings.permissions.outsideRead": "项目外读取",
  "settings.permissions.outsideReadHint":
    "智能体读取项目文件夹以外的文件时如何处理。读取的文件内容会发送给模型提供方；凭据类位置（如 SSH 密钥、云服务凭据、本产品的模型密钥）始终禁止读取。写入项目文件夹以外的位置始终需要批准。",
  "settings.permissions.outsideRead.allow": "直接放行",
  "settings.permissions.outsideRead.allowHint": "读取项目文件夹以外的文件不再询问。",
  "settings.permissions.outsideRead.ask_per_dir": "首次访问某目录时询问",
  "settings.permissions.outsideRead.ask_per_dirHint":
    "每个对话首次读取某个目录时询问一次，批准后本对话内可读取该目录，不包括写入。",
  "settings.permissions.loadFailed": "权限设置读取失败。",
  "settings.permissions.saveFailed": "权限设置保存失败。",
} as const;

export type PermissionsKey = keyof typeof zh;

const en: Record<PermissionsKey, string> = {
  "settings.nav.permissions": "Permissions",
  "settings.permissions.group": "File access",
  "settings.permissions.outsideRead": "Reading outside the project",
  "settings.permissions.outsideReadHint":
    "What happens when the agent reads files outside the project folder. The content it reads is sent to the model provider; credential locations (such as SSH keys, cloud credentials and this product's model keys) are never readable. Writing outside the project folder always needs approval.",
  "settings.permissions.outsideRead.allow": "Allow",
  "settings.permissions.outsideRead.allowHint": "Files outside the project folder are read without asking.",
  "settings.permissions.outsideRead.ask_per_dir": "Ask the first time a folder is read",
  "settings.permissions.outsideRead.ask_per_dirHint":
    "Each conversation asks once per folder; once approved, that folder can be read for the rest of the conversation, but not written.",
  "settings.permissions.loadFailed": "The permission settings could not be loaded.",
  "settings.permissions.saveFailed": "The permission settings could not be saved.",
};

export function usePermissionsT(): (key: PermissionsKey) => string {
  const { lang } = useLang();
  return (key) => (lang === "en" ? en[key] : zh[key]);
}

export const permissionsDictionaries = { zh, en };
