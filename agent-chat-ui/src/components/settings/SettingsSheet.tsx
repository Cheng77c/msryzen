// 设置入口：齿轮按钮 + 独立的全屏设置视图（设计稿 §3.2）。
//
// 呈现方式从「屏幕居中的弹窗」换成了「全屏视图」，但**导出名与无参调用方式一个
// 字都没动**：`SettingsButton()` 渲染在侧栏顶栏、折叠轨与窄屏历史抽屉三处，那两
// 个文件不属于本轨道，一行都不能改。文件名 `SettingsSheet.tsx` 同理留着——它是
// 那几处的 import 路径。界面重构后：侧栏底部一处（nav 变体）+ 折叠态对话头一处（icon 变体）。
"use client";

import React, { useRef, useState } from "react";
import { Settings } from "lucide-react";

import { Button } from "@/components/ui/button";
import { useT } from "@/i18n";
import { cn } from "@/lib/utils";
import { SettingsView } from "./SettingsView";

export function SettingsButton({
  variant = "icon",
  touch = false,
}: {
  /** `icon`：只有齿轮的图标按钮（折叠态对话头）；`nav`：侧栏底部带文字的一行。 */
  variant?: "icon" | "nav";
  /** 触屏抽屉里把行加高到 44px。 */
  touch?: boolean;
}) {
  const t = useT();
  const [open, setOpen] = useState(false);
  // 关掉设置之后焦点要回到这个按钮上；为什么要自己记着它，见 SettingsView 里
  // `onCloseAutoFocus` 那段注释。
  const trigger = useRef<HTMLButtonElement>(null);

  return (
    <>
      {variant === "nav" ? (
        <button
          ref={trigger}
          type="button"
          data-testid="settings-open"
          onClick={() => setOpen(true)}
          aria-label={t("settings.open")}
          className={cn(
            "flex w-full items-center gap-2.5 rounded-[10px] px-2.5 text-sm text-foreground transition-colors duration-150 outline-none hover:bg-hover focus-visible:ring-2 focus-visible:ring-ring focus-visible:ring-inset",
            touch ? "h-11" : "h-[38px]",
          )}
        >
          <Settings
            className="size-5"
            aria-hidden
          />
          {t("settings.open")}
        </button>
      ) : (
        <Button
          ref={trigger}
          className="size-8"
          variant="ghost"
          size="icon"
          data-testid="settings-open"
          onClick={() => setOpen(true)}
          aria-label={t("settings.open")}
          title={t("settings.open")}
        >
          <Settings className="size-4 text-fg-muted" />
        </Button>
      )}
      <SettingsView
        open={open}
        onOpenChange={setOpen}
        returnFocusTo={trigger}
      />
    </>
  );
}
