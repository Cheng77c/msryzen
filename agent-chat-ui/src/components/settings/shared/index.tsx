// 四个管理页的共用骨架（设计稿 §3.3）。
//
// 工具包页是一期唯一做完的一页，下面这几件东西就是从它里面沉淀出来的——技能、
// 记忆、连接三页各自另立轨道，**不要再各造一套**。每一页自己提供的只有列定义
// 与操作，下面这五条是共同要求：
//
//   来源标注   每行都要能看出「内置 / 工具包带的 / 工作区的 / 自己加的」。
//              这一条是**规范**不是组件：来源在各页落在不同的列里，工具包页把
//              真实目录挂在那一格的 `title` 上。硬抽一个组件只会多一层包装。
//   分组       按用户能理解的类别分，不按内部字段。
//   状态徽章   `StatusPill`——可用 / 已停用 / 出错三态一致，**永远带文字**，
//              不靠颜色单独表意。
//   坏条目     `InvalidReason`——出错的东西不藏起来，单独一行写明原因，testid
//              统一成 `invalid-reason-<名字>` 供 e2e 定位。
//   空状态     `EmptyState`——说明这一类是什么，不留白板。
//
// 页框是 `SettingsPageFrame`：`section` + `h2` 的结构是既有浏览器 e2e 判断
// 「现在这页是什么」的锚点，各页照它来，别自己写。
"use client";

import React from "react";

import { cn } from "@/lib/utils";

/** 状态的三类语义。`ok` 绿、`warn` 琥珀两色目前不在主题 token 里（主题只有
 *  背景/前景/次要/危险/品牌几组），所以这两条沿用工具包页既有的色值，不自行
 *  往全局样式里添 token——那份文件归集成负责人。建议新增的 token 写在轨道报告里。 */
export type SettingsStatusTone = "ok" | "warn" | "off" | "error";

const TONE: Record<SettingsStatusTone, string> = {
  ok: "bg-success/10 text-success ring-success/25",
  warn: "bg-[#a8702b]/10 text-warning ring-[#a8702b]/30",
  off: "bg-muted text-fg-muted ring-line",
  error: "bg-destructive/10 text-danger ring-destructive/30",
};

/**
 * 状态徽章。`status` 只用来给 e2e 与单测定位（`data-status`），用户看到的是
 * `label` 那段文字——**颜色之外一定还有文字**。
 */
export function StatusPill({
  status,
  tone,
  label,
}: {
  status: string;
  tone: SettingsStatusTone;
  label: string;
}) {
  return (
    <span
      data-status={status}
      className={cn(
        "inline-flex items-center rounded-full px-2 py-0.5 text-[12px] leading-4 whitespace-nowrap ring-1 ring-inset",
        TONE[tone],
      )}
    >
      {label}
    </span>
  );
}

/**
 * 坏条目的原因。跟着它那一行的状态徽章走，一行放不下就截断，完整原因留在
 * `title` 上——原因往往是一整条后端报错，铺开会把表格撑垮。
 */
export function InvalidReason({
  name,
  reason,
}: {
  /** 条目名，只用来拼 testid。 */
  name: string;
  reason: string;
}) {
  return (
    <div
      className="mt-1 max-w-[220px] truncate text-[12px] text-danger"
      title={reason}
      data-testid={`invalid-reason-${name}`}
    >
      {reason}
    </div>
  );
}

/** 空状态：列表为空、筛选没命中、还在加载，都走这一条。 */
export function EmptyState({ children }: { children: React.ReactNode }) {
  return (
    // 这级灰（Stone Gray）在主题里没有语义 token，沿用工具包页原本的色值，
    // 不为了「走 token」把它换成更深的那一级——那是无谓的视觉改动。
    <div className="py-14 text-center text-[13px] leading-relaxed text-fg-subtle">
      {children}
    </div>
  );
}

/**
 * 一页的框：标题 + 可选的工具条 + 内容区。
 *
 * `section` 带 `aria-label`（于是有 `region` 这个可访问名字）、标题是 `h2`：
 * 设置视图里一次只显示一页，这两样合起来就是「现在这页是什么」的唯一锚点，
 * 单测与浏览器 e2e 都认它。
 */
export function SettingsPageFrame({
  title,
  toolbar,
  children,
}: {
  title: string;
  toolbar?: React.ReactNode;
  children: React.ReactNode;
}) {
  return (
    <section
      className="flex min-h-0 flex-1 flex-col gap-3"
      aria-label={title}
    >
      <h2 className="text-[17px] font-semibold text-foreground">{title}</h2>
      {toolbar}
      {children}
    </section>
  );
}
