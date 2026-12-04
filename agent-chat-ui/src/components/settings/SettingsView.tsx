// 设置的悬浮窗口视图（设计稿 §3.2，后改为居中悬浮窗口而非整页）：左侧一列分区导航 + 右侧内容区。
//
// 三件事值得写下来：
//
// 1. **为什么仍然是 Dialog。** 全屏要的是「盖住整个工作台」，不是「换一个应用
//    路由」——底下的聊天与正在跑的运行必须原地留着。Radix 的模态弹窗正好给了
//    这个语义：内容 portal 出去，底下那棵树不卸载、状态不丢，而 Esc 关闭、
//    关闭后焦点还给触发按钮、打开期间焦点锁在视图内这三件可访问性的事由它
//    负责。自己做一个全屏层要把这三件重写一遍，没有理由。
// 2. **不进工作坞、不占四栏预算。** 设置是管理入口，不是工作面板：它既不注册
//    dock 条目，也不参与 `useShellLayout` 那份「侧栏·聊天·分隔条·坞」的宽度
//    预算（那份预算的对象里根本没有它）。它自己用一套两栏布局，尺寸记成 rem，
//    这样「界面缩放」改根字号时跟着一起变。
// 3. **目录选择器 portal 到内容元素上。** 模态弹窗会让自己之外的一切不可点、
//    抢走焦点、并把它们从可访问性树里摘掉；注册工具的文件夹选择器因此必须落在
//    弹窗**内部**——`pickerContainer` 就是干这个的（原 SettingsSheet.tsx 的注释）。
"use client";

import React, { useEffect, useState } from "react";
import { Blocks, Brain, Cpu, Package, Palette, Plug, ShieldCheck, SlidersHorizontal, Wrench } from "lucide-react";
import { useQueryState } from "nuqs";

import {
  Dialog,
  DialogContent,
  DialogDescription,
  DialogTitle,
} from "@/components/ui/dialog";
import { useT } from "@/i18n";
import { useSettingsShellT } from "@/i18n/settings-shell";
import { useSettingsExtensionsT } from "@/i18n/settings-extensions";
import { useSettingsMemoryT } from "@/i18n/settings-memory";
import { useSettingsPresetsT } from "@/i18n/settings-presets";
import { useSettingsSkillsT } from "@/i18n/settings-skills";
import { usePermissionsT } from "@/i18n/permissions";
import { useToolTrustT } from "@/i18n/tool-trust";
import { cn } from "@/lib/utils";
import { useEngineReady } from "@/lib/engine-ready";
import { fetchSupplyState } from "@/lib/tool-registry/supply";

import { ExtensionsManagement } from "./extensions/ExtensionsManagement";
import { InstalledPrograms } from "./InstalledPrograms";
import { AppearanceSettings } from "./AppearanceSettings";
import { MemoryReview } from "./memory/MemoryReview";
import { PermissionsSettings } from "./PermissionsSettings";
import { PresetsManagement } from "./presets/PresetsManagement";
import { SettingsPageFrame } from "./shared";
import { SkillsManagement } from "./skills/SkillsManagement";
import { ToolManagement } from "./ToolManagement";

import { ModelsSection } from "./ModelsSection";
import { useModelStatus } from "./model-status-context";
import { useModelsT } from "@/i18n/models";

export type SectionId =
  | "models" | "tools" | "installed" | "skills" | "memory" | "presets" | "extensions" | "permissions"
  | "appearance";

type SectionContentProps = {
  section: SectionId;
  engine: ReturnType<typeof useEngineReady>["engine"];
  threadId: string | null;
  content: HTMLDivElement | null;
  onSelectThread: (targetId: string) => void;
};

function SectionContent(props: SectionContentProps) {
  const t = useT();
  const ts = useSettingsShellT();
  const { section, engine, threadId, content, onSelectThread } = props;

  if (section !== "appearance" && engine !== "ready") {
    return (
      <p role="status" data-testid="settings-engine-waiting" className="text-sm text-fg-subtle">
        {engine === "failed" ? t("engine.settingsFailed") : t("engine.settingsWaiting")}
      </p>
    );
  }
  switch (section) {
    case "models":
      return <ModelsSection />;
    case "tools":
      return <ToolManagement threadId={threadId} pickerContainer={content} />;
    case "installed":
      return <InstalledPrograms />;
    case "skills":
      return <SkillsManagement />;
    case "memory":
      return <MemoryReview threadId={threadId} onNavigateThread={onSelectThread} />;
    case "presets":
      return <PresetsManagement threadId={threadId} />;
    case "extensions":
      return <ExtensionsManagement />;
    case "permissions":
      return <PermissionsSettings />;
    default:
      return (
        <SettingsPageFrame title={ts("settings.nav.appearance")}>
          <AppearanceSettings />
        </SettingsPageFrame>
      );
  }
}

export function SettingsView({
  open,
  onOpenChange,
  returnFocusTo,
  initialSection,
}: {
  open: boolean;
  onOpenChange: (open: boolean) => void;
  /** 关闭后焦点回到哪个元素——通常是打开它的那个齿轮按钮。 */
  returnFocusTo?: React.RefObject<HTMLButtonElement | null>;
  /** 挂载时停在哪一节；切换器的「管理模型」用它直达模型页。 */
  initialSection?: SectionId;
}) {
  const t = useT();
  const { engine } = useEngineReady();
  const { refresh: refreshModelStatus } = useModelStatus();
  const modelT = useModelsT();
  const ts = useSettingsShellT();
  const tk = useSettingsSkillsT();
  const tm = useSettingsMemoryT();
  const tpr = useSettingsPresetsT();
  const te = useSettingsExtensionsT();
  const tt = useToolTrustT();
  const tp = usePermissionsT();
  const [content, setContent] = useState<HTMLDivElement | null>(null);
  // 注册表缓存一次只存一个对话；读当前这个，能让设置与工作台停在同一条记录上。
  const [threadId, setThreadId] = useQueryState("threadId");
  // 默认停在工具管理：它是一期唯一有内容的一节。
  const [section, setSection] = useState<SectionId>(initialSection ?? "tools");
  const [hideInstalled, setHideInstalled] = useState(false);

  useEffect(() => {
    if (!open || engine !== "ready") return;
    let cancelled = false;
    void fetchSupplyState()
      .then((state) => {
        if (!cancelled) setHideInstalled(state?.sandbox_profile === "sandbox");
      })
      .catch(() => {
        // Keep installed programs visible when supply state cannot be fetched.
      });
    return () => {
      cancelled = true;
    };
  }, [open, engine]);

  const activeSection: SectionId = hideInstalled && section === "installed" ? "tools" : section;

  const sections: { id: SectionId; label: string; icon: React.ComponentType<{ className?: string; strokeWidth?: number }> }[] = [
    { id: "models", label: modelT("title"), icon: Cpu },
    { id: "tools", label: t("tools.title"), icon: Wrench },
    ...(hideInstalled ? [] : [{ id: "installed" as const, label: tt("settings.nav.installedPrograms"), icon: Package }]),
    { id: "skills", label: tk("settings.nav.skills"), icon: Blocks },
    { id: "memory", label: tm("settings.nav.memory"), icon: Brain },
    { id: "presets", label: tpr("settings.nav.presets"), icon: SlidersHorizontal },
    { id: "extensions", label: te("settings.nav.extensions"), icon: Plug },
    { id: "permissions", label: tp("settings.nav.permissions"), icon: ShieldCheck },
    { id: "appearance", label: ts("settings.nav.appearance"), icon: Palette },
  ];

  const handleOpenChange = (nextOpen: boolean) => {
    onOpenChange(nextOpen);
    if (!nextOpen) void refreshModelStatus();
  };

  return (
    <Dialog open={open} onOpenChange={handleOpenChange}>
      <DialogContent
        ref={setContent}
        // 基座那层已经是 `fixed inset-0 m-auto`；给定宽高就是居中的悬浮窗口，
        // 窄屏时留出边距（宽高随可用空间收缩，尺寸记成 rem 以跟随界面缩放）。
        className="h-[min(44rem,calc(100dvh-4rem))] w-[min(76rem,calc(100vw-2rem))] max-w-none gap-0 overflow-hidden rounded-2xl border bg-card p-0 shadow-xl"
        onCloseAutoFocus={(event) => {
          // Radix 的模态内容关闭时把焦点交给 `DialogTrigger` 的 ref。这里的齿轮
          // 不是 `DialogTrigger`——它由调用方摆在侧栏顶栏、折叠轨与窄屏抽屉三处，
          // 那个 ref 因此**永远是空的**，焦点于是掉回 `<body>`，键盘用户丢失位置。
          // 实测确认过（既有弹窗也是这个毛病，不是全屏化带来的）。这里自己接管：
          // 先拦下 Radix 的默认处理，再把焦点还给真正的触发按钮。
          const el = returnFocusTo?.current;
          if (!el) return;
          event.preventDefault();
          el.focus();
        }}
      >
        <header className="flex shrink-0 items-center gap-4 border-b border-border px-6 py-4">
          <DialogTitle className="text-lg leading-none font-semibold text-foreground">
            {t("settings.title")}
          </DialogTitle>
          <DialogDescription className="sr-only">
            {t("settings.description")}
          </DialogDescription>
        </header>

        <div className="flex min-h-0 flex-1 flex-col xl:flex-row">
          {/* 窄屏时导航横过来排成一条可横滚的条，不挤占本就不宽的内容区。
              这里用 `nav` 而不是 `section`：`section h2` 是既有浏览器 e2e 认
              「当前这一页是什么」的锚点，导航不该混进那个序列里。 */}
          <nav
            aria-label={ts("settings.nav.aria")}
            className="flex shrink-0 gap-1 overflow-x-auto border-b border-border p-2 xl:w-[13.75rem] xl:flex-col xl:overflow-x-visible xl:border-r xl:border-b-0 xl:bg-surface-2 xl:p-3"
          >
            {sections.map((s) => (
              <button
                key={s.id}
                type="button"
                // 文案随语言变，e2e 不能按它定位——给一个稳定锚点。
                data-testid={`settings-nav-${s.id}`}
                // 选中态同时给了背景、字重与 `aria-current`——不只靠颜色。
                aria-current={activeSection === s.id ? "page" : undefined}
                onClick={() => setSection(s.id)}
                className={cn(
                  "flex items-center gap-2.5 rounded-lg px-3 py-2 text-left text-sm whitespace-nowrap text-muted-foreground transition-colors outline-none hover:bg-hover focus-visible:ring-2 focus-visible:ring-ring",
                  activeSection === s.id && "bg-selected font-medium text-foreground",
                )}
              >
                <s.icon className="size-[18px] shrink-0" strokeWidth={1.6} aria-hidden />
                {s.label}
              </button>
            ))}
          </nav>

          <div className="flex min-h-0 min-w-0 flex-1 flex-col p-5 xl:p-6">
            <SectionContent
              section={activeSection}
              engine={engine}
              threadId={threadId}
              content={content}
              onSelectThread={(targetId) => {
                void setThreadId(targetId);
                onOpenChange(false);
              }}
            />
          </div>
        </div>
      </DialogContent>
    </Dialog>
  );
}
