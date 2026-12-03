"use client";

import { FileText, X } from "lucide-react";

import { useT } from "@/i18n";
import { cn } from "@/lib/utils";

import { fileBaseName, useFileOpen } from "./file-open-context";

/**
 * 文件引用 chip：文件图标 + 文件名（完整路径放在悬停提示里）。在聊天列里点击会打开右栏「文件」标签；
 * 传 `onRemove` 时带 ✕（输入框里待发送的引用）。`tone` 决定底色：气泡里用 `card`，其余用 `muted`。
 */
export function FileChip({
  path,
  tone = "muted",
  onRemove,
  inline = false,
}: {
  path: string;
  tone?: "muted" | "card";
  onRemove?: () => void;
  inline?: boolean;
}) {
  const t = useT();
  const open = useFileOpen();
  const cls = cn(
    "inline-flex max-w-full items-center gap-1.5 rounded-lg px-2 py-0.5 font-sans text-[13px] text-foreground",
    tone === "card" ? "border border-line bg-card" : "bg-muted",
    inline && "mx-0.5 align-middle",
  );
  const label = (
    <>
      <FileText className="size-3.5 shrink-0 text-fg-muted" aria-hidden />
      <span className="truncate">{fileBaseName(path)}</span>
    </>
  );
  const body = open ? (
    <button
      type="button"
      data-testid="file-chip"
      title={path}
      onClick={() => open(path)}
      className="flex min-w-0 items-center gap-1.5 text-left outline-none focus-visible:ring-2 focus-visible:ring-ring"
    >
      {label}
    </button>
  ) : (
    <span title={path} className="flex min-w-0 items-center gap-1.5">
      {label}
    </span>
  );
  return (
    <span className={cn(cls, open && "transition-colors hover:bg-hover")}>
      {body}
      {onRemove && (
        <button
          type="button"
          aria-label={t("common.remove")}
          title={t("common.remove")}
          onClick={onRemove}
          className="-mr-0.5 rounded p-0.5 text-fg-subtle outline-none hover:text-foreground focus-visible:ring-2 focus-visible:ring-ring"
        >
          <X className="size-3" aria-hidden />
        </button>
      )}
    </span>
  );
}
