"use client";

import {
  ArrowUp,
  Beaker,
  Folder,
  GitGraph,
  Plus,
  ShieldCheck,
  Square,
  Target,
  Upload,
  XIcon,
} from "lucide-react";
import { useRef, useState } from "react";

import { ModelUnusableNotice } from "@/components/models/ModelUnusableNotice";
import { useModelStatus } from "@/components/settings/model-status-context";
import { Menu, MenuItem, MenuLabel, MenuSeparator } from "@/components/ui/menu";
import type { useFileUpload } from "@/hooks/use-file-upload";
import { useSkillPicker } from "@/hooks/use-skill-picker";
import type { useThreadConfig } from "@/hooks/useThreadConfig";
import { useT } from "@/i18n";
import { useJobsT } from "@/i18n/jobs";
import { cn } from "@/lib/utils";
import { useEngineReady } from "@/lib/engine-ready";
import { uploadWorkspaceFiles } from "@/lib/workspace-upload";
import { useStreamContext } from "@/providers/Stream";

import { ContentBlocksPreview } from "../ContentBlocksPreview";
import { ApprovalForm } from "../messages/approval/approval-form";
import { MsFilePreview } from "../ms-file-preview";
import {
  MsFilePicker,
  abortMsUpload,
  type MsFileUploadPending,
} from "../ms-file-upload";
import type { WorkspaceDockState } from "../shell/useWorkspaceDock";
import { WorkspaceBadge } from "../workspace-badge";
import { AttentionCard } from "./AttentionCard";
import { GoalBar } from "./GoalBar";
import { PlanTray } from "./PlanTray";
import { TokenMeter } from "./TokenMeter";
import { FileChip } from "./FileChip";
import { useGoalArming } from "./use-goal-arming";
import type { HiddenContext } from "./useChatSubmit";

function AddDataDirMenuItem({
  disabled,
  onSelect,
}: {
  disabled: boolean;
  onSelect: () => void;
}) {
  const tj = useJobsT();
  return (
    <MenuItem
      testId="composer-add-file"
      icon={<Folder className="size-[18px]" />}
      label={tj("composer.addDataDir")}
      title={tj("composer.addDataDirDesc")}
      disabled={disabled}
      onSelect={onSelect}
    />
  );
}

function ComposerDataDirPicker({
  open,
  onClose,
  onAddDataRoot,
  workspacePath,
  setMsFiles,
}: {
  open: boolean;
  onClose: () => void;
  onAddDataRoot: (paths: string[]) => Promise<void>;
  workspacePath: string | null;
  setMsFiles: React.Dispatch<React.SetStateAction<MsFileUploadPending[]>>;
}) {
  return (
    <MsFilePicker
      open={open}
      onClose={onClose}
      onAddDataRoot={onAddDataRoot}
      workspacePath={workspacePath}
      onUploadStart={(pending) => setMsFiles((prev) => [...prev, pending])}
      onUploadProgress={(id, progress) =>
        setMsFiles((prev) => prev.map((f) => (f.id === id ? { ...f, progress } : f)))
      }
      onUploadDone={(id, path, filename) =>
        setMsFiles((prev) =>
          prev.map((f) => (f.id === id ? { ...f, status: "done", path, filename, progress: 100 } : f)),
        )
      }
      onUploadError={(id, message) =>
        setMsFiles((prev) =>
          prev.map((f) => (f.id === id ? { ...f, status: "error", errorMessage: message } : f)),
        )
      }
    />
  );
}

/**
 * 输入框一整块（28px 大圆角，设计稿 §12）：技能选择器、节点上下文条、上传预览，以及一行控件
 * `[+] [工作区：名称] … [模型] [发送 / 停止]`。模型选择在右下角（参照 Codex）。
 *
 * 「+」菜单分三组：添加（添加文件、切换工作区）/ 会话选项（审批模式 › 子菜单、目标模式、隐藏工具调用）/
 * 面板（工作台、研究——原输入框右侧的两个图标按钮，语义仍是「打开坞并切到该标签；已在该标签则关坞」，
 * 运行数徽标在菜单项上）。e2e 的锚点：`approval-toggle`、`tree-panel-toggle` 在菜单项上，
 * 菜单关着时不存在——e2e 先点 `composer-plus`（设计稿 §8.3）。
 */
export function Composer({
  threadId,
  demoMode = false,
  threadConfig,
  chatStarted,
  input,
  setInput,
  citedFiles,
  removeCited,
  skillPicker,
  contentBlocks,
  removeBlock,
  dropRef,
  dragOver,
  handlePaste,
  msFiles,
  setMsFiles,
  hiddenContext,
  setHiddenContext,
  approvalInterrupt,
  isInteractiveMode,
  dock,
  runningBadgeCount,
  handleSubmit,
  handleCancel,
  lastSentId,
}: {
  threadId: string | null;
  demoMode?: boolean | null;
  threadConfig: ReturnType<typeof useThreadConfig>;
  chatStarted: boolean;
  input: string;
  citedFiles: string[];
  removeCited: (path: string) => void;
  setInput: (next: string) => void;
  skillPicker: ReturnType<typeof useSkillPicker>;
  contentBlocks: ReturnType<typeof useFileUpload>["contentBlocks"];
  removeBlock: ReturnType<typeof useFileUpload>["removeBlock"];
  dropRef: ReturnType<typeof useFileUpload>["dropRef"];
  dragOver: boolean;
  handlePaste: ReturnType<typeof useFileUpload>["handlePaste"];
  msFiles: MsFileUploadPending[];
  setMsFiles: React.Dispatch<React.SetStateAction<MsFileUploadPending[]>>;
  hiddenContext: HiddenContext | null;
  setHiddenContext: (next: HiddenContext | null) => void;
  approvalInterrupt: Parameters<typeof ApprovalForm>[0]["interrupt"] | null;
  isInteractiveMode: boolean;
  dock: WorkspaceDockState;
  runningBadgeCount: number;
  handleSubmit: (
    e: React.FormEvent,
    options?: { goalObjective?: string },
  ) => string | null;
  handleCancel: () => void;
  lastSentId?: string | null;
}) {
  const t = useT();
  const stream = useStreamContext();
  const isLoading = stream.isLoading;
  const { engine } = useEngineReady();
  const { usable: modelUsable } = useModelStatus();
  const approvalBlocked = Boolean(approvalInterrupt);
  const sendBlocked = engine !== "ready" || approvalBlocked || !modelUsable;
  const placeholder =
    approvalBlocked
      ? t("composer.approvalBlocksInput")
      : engine === "waiting"
      ? t("engine.composerPreparing")
      : engine === "failed"
        ? t("engine.composerFailed")
        : t("composer.placeholder");

  // 目标模式（docs/design/goal-mode.md §3.5）：开关开着时，这条消息同时是目标原文。
  // 目标随消息一起发给服务端，由这次运行开始时设上：落在它真正所在的线程，
  // 服务端没接受的消息不留目标。
  const { goalState, goalOpen, goalArmed, setGoalArmed, pendingGoalIdRef } = useGoalArming(threadId, lastSentId);
  const [pickerOpen, setPickerOpen] = useState(false);
  const uploadInput = useRef<HTMLInputElement>(null);
  const [workspaceRequest, setWorkspaceRequest] = useState(0);
  const workspace = threadConfig.config?.workspace ?? null;
  const workspaceName = workspace
    ? (workspace.split(/[\\/]/).filter(Boolean).pop() ?? workspace)
    : null;
  const submit = (e: React.FormEvent) => {
    if (sendBlocked) { e.preventDefault(); return; }
    const objective = input.trim();
    const wantsGoal = goalArmed && !goalOpen && !!objective;
    const sent = handleSubmit(e, wantsGoal ? { goalObjective: objective } : undefined);
    if (sent && wantsGoal) {
      if (threadConfig.isReady) setGoalArmed(false); else pendingGoalIdRef.current = sent;
    }
  };

  return (
    <div
      ref={dropRef}
      data-onboarding-id="chat-input"
      className={cn(
        "relative z-10 mx-auto w-full max-w-[47.5rem] rounded-[28px] bg-card shadow-[0_2px_12px_rgba(0,0,0,0.06)] transition-[border-color,box-shadow] duration-150",
        "focus-within:border-line-strong focus-within:shadow-[0_2px_16px_rgba(0,0,0,0.1)]",
        dragOver
          ? "border-2 border-dotted border-foreground/50"
          : "border border-solid border-line",
      )}
    >
      {approvalInterrupt && (
        <ApprovalForm interrupt={approvalInterrupt} threadId={threadId} />
      )}
      <GoalBar
        threadId={threadId}
        goalState={goalState}
        awaitingApproval={!!approvalInterrupt}
      />
      <AttentionCard threadId={threadId} onStop={handleCancel} />
      <PlanTray threadId={threadId} />
      <ModelUnusableNotice />
      <form
        onSubmit={submit}
        className="relative mx-auto grid max-w-[47.5rem] grid-rows-[1fr_auto]"
      >
        {skillPicker.menu}
        {/* Inline status bar: context badge */}
        {hiddenContext && (
          <div className="flex flex-wrap items-center gap-2 px-3.5 pt-3 pb-0">
            {(() => {
              const isDataset = hiddenContext.status === "DATASET";
              const label = hiddenContext.tool ?? "node";
              const shortId = isDataset
                ? null
                : hiddenContext.node_id.slice(0, 8);
              return (
                <span className="inline-flex items-center gap-1.5 rounded-lg border border-line-strong bg-background px-2.5 py-1 text-[11px] font-medium text-fg-muted shadow-[0_0_0_1px_rgba(0,0,0,0.03)]">
                  <span className="inline-block size-1.5 rounded-full bg-brand" />
                  <span className="font-mono text-brand">{label}</span>
                  {shortId && (
                    <>
                      <span className="text-fg-subtle">·</span>
                      <span className="font-mono">{shortId}</span>
                    </>
                  )}
                  <button
                    type="button"
                    onClick={() => setHiddenContext(null)}
                    className="ml-0.5 rounded p-0.5 text-fg-subtle transition-colors hover:bg-muted hover:text-fg-muted"
                  >
                    <XIcon className="size-3" />
                  </button>
                </span>
              );
            })()}
          </div>
        )}
        <ContentBlocksPreview
          blocks={contentBlocks}
          onRemove={removeBlock}
        />
        {/* MS file upload previews */}
        {msFiles.length > 0 && (
          <div className="flex flex-wrap gap-2 p-3.5 pb-0">
            {msFiles.map((f, idx) => (
              <MsFilePreview
                key={f.id}
                file={f}
                onRemove={() => {
                  abortMsUpload(f.id);
                  setMsFiles((prev) => prev.filter((_, i) => i !== idx));
                }}
              />
            ))}
          </div>
        )}
        {citedFiles.length > 0 && (
          <div data-testid="cited-files" className="flex flex-wrap gap-2 px-4 pt-3">
            {citedFiles.map((path) => (
              <FileChip key={path} path={path} onRemove={() => removeCited(path)} />
            ))}
          </div>
        )}
        <textarea
          ref={skillPicker.textareaRef}
          value={input}
          onChange={(e) => {
            setInput(e.target.value);
            skillPicker.onCaretChange(e);
          }}
          onSelect={skillPicker.onCaretChange}
          onPaste={handlePaste}
          onKeyDown={(e) => {
            if (skillPicker.handleKeyDown(e)) return;
            if (
              e.key === "Enter" &&
              !e.shiftKey &&
              !e.metaKey &&
              !e.nativeEvent.isComposing
            ) {
              e.preventDefault();
              const el = e.target as HTMLElement | undefined;
              const form = el?.closest("form");
              form?.requestSubmit();
            }
          }}
          placeholder={placeholder}
          aria-label={placeholder}
          disabled={approvalBlocked}
          className="field-sizing-content min-h-[3rem] resize-none border-none bg-transparent px-5 pt-3.5 pb-0 text-[15px] leading-6 shadow-none ring-0 outline-none placeholder:text-fg-subtle focus:ring-0 focus:outline-none disabled:cursor-not-allowed"
        />

        <div className="flex items-center gap-2 px-3 pt-1 pb-3">
          {/* 「+」菜单：添加 / 会话选项（审批模式为子菜单）/ 面板 */}
          <Menu
            label={t("composer.plus")}
            className="w-[19.5rem] max-w-[calc(100vw-1rem)]"
            subviews={{
              approval: {
                title: t("composer.approvalMode"),
                children: (
                  <>
                    <MenuItem
                      testId="approval-interactive"
                      role="menuitemradio"
                      checked={isInteractiveMode}
                      label={t("composer.approval.interactive")}
                      description={t("composer.approval.interactiveDesc")}
                      onSelect={() => stream.setApprovalMode("interactive")}
                    />
                    <MenuItem
                      testId="approval-auto"
                      role="menuitemradio"
                      checked={!isInteractiveMode}
                      label={t("composer.approval.auto")}
                      description={t("composer.approval.autoDesc")}
                      onSelect={() => stream.setApprovalMode("auto")}
                    />
                  </>
                ),
              },
            }}
            trigger={(props, { open }) => (
              <button
                {...props}
                aria-label={t("composer.plus")}
                title={t("composer.plus")}
                data-testid="composer-plus"
                className={cn(
                  "-ml-1 flex size-9 shrink-0 items-center justify-center rounded-full text-fg-muted transition-colors duration-150 outline-none hover:bg-hover hover:text-foreground focus-visible:ring-2 focus-visible:ring-ring",
                  open && "bg-hover text-foreground",
                )}
              >
                <Plus
                  className="size-[22px]"
                  strokeWidth={1.6}
                  aria-hidden
                />
              </button>
            )}
          >
            <MenuLabel>{t("composer.menu.attach")}</MenuLabel>
            <AddDataDirMenuItem
              disabled={msFiles.some((f) => f.status === "uploading")}
              onSelect={() => setPickerOpen(true)}
            />
            {threadId && chatStarted && !workspace && (
              <MenuItem
                testId="composer-switch-workspace"
                icon={<Folder className="size-[18px]" />}
                label={t("composer.switchWorkspace")}
                value={workspaceName ?? undefined}
                title={chatStarted ? t("workspace.lockedToast") : undefined}
                onSelect={() => setWorkspaceRequest((n) => n + 1)}
              />
            )}
            <MenuSeparator />
            <MenuLabel>{t("composer.menu.options")}</MenuLabel>
            <MenuItem
              testId="approval-menu-item"
              anchor="approval-toggle"
              submenu="approval"
              icon={<ShieldCheck className="size-[18px]" />}
              label={t("composer.approvalMode")}
              value={
                isInteractiveMode
                  ? t("composer.approval.interactive")
                  : t("composer.approval.auto")
              }
              title={
                isLoading
                  ? t("composer.approvalRunning")
                  : approvalInterrupt
                    ? t("composer.approvalPending")
                    : undefined
              }
              description={
                isLoading
                  ? t("composer.approvalRunning")
                  : approvalInterrupt
                    ? t("composer.approvalPending")
                    : undefined
              }
              disabled={isLoading || Boolean(approvalInterrupt)}
            />
            <MenuItem
              testId="goal-toggle"
              role="menuitemcheckbox"
              checked={goalArmed}
              keepOpen
              icon={<Target className="size-[18px]" />}
              label={goalOpen ? t("goal.toggleActive") : t("composer.goalMode")}
              title={goalOpen ? undefined : t("composer.goalModeDesc")}
              disabled={goalOpen}
              onSelect={() => setGoalArmed((v) => !v)}
            />
            <MenuSeparator />
            <MenuLabel>{t("composer.menu.panels")}</MenuLabel>
            {/* 工作台 / 研究：原输入框右侧的两个图标按钮。语义不变：打开坞并切到该标签，已在该标签则关坞 */}
            <MenuItem
              testId="panel-workbench"
              anchor="tree-panel-toggle"
              icon={<GitGraph className="size-[18px]" />}
              label={t("dock.tab.workbench")}
              value={
                dock.open && dock.activeId === "workbench"
                  ? t("composer.panelOpen")
                  : undefined
              }
              badge={
                runningBadgeCount > 0 ? (
                  <span
                    className="flex h-4 min-w-4 items-center justify-center rounded-full bg-primary px-1 text-[10px] leading-none font-semibold text-primary-foreground"
                    aria-label={t("composer.tasksRunning", {
                      n: String(runningBadgeCount),
                    })}
                  >
                    {runningBadgeCount > 9 ? "9+" : runningBadgeCount}
                  </span>
                ) : undefined
              }
              onSelect={() => dock.toggleTab("workbench")}
            />
            <MenuItem
              testId="panel-research"
              icon={<Beaker className="size-[18px]" />}
              label={t("dock.tab.research")}
              value={
                dock.open && dock.activeId === "research"
                  ? t("composer.panelOpen")
                  : undefined
              }
              onSelect={() => dock.toggleTab("research")}
            />
          </Menu>
          <input
            ref={uploadInput}
            data-testid="composer-upload-input"
            type="file"
            multiple
            className="hidden"
            onChange={(event) => {
              if (!workspace) {
                event.currentTarget.value = "";
                return;
              }
              uploadWorkspaceFiles(Array.from(event.currentTarget.files ?? []), {
                threadId, demoMode: demoMode !== false, setFiles: setMsFiles,
                limitMessage: t("composer.uploadLimit"),
                sessionMessage: t("composer.uploadNeedsSession"),
              });
              event.currentTarget.value = "";
            }}
          />
          <button
            type="button"
            aria-label={t("composer.uploadFiles")}
            title={
              demoMode !== false && !threadId
                ? t("composer.uploadNeedsSession")
                : !workspace
                  ? (demoMode ? t("composer.uploadNeedsDemoWorkspace") : t("composer.uploadNeedsWorkspace"))
                  : t("composer.uploadFiles")
            }
            disabled={(demoMode !== false && !threadId) || !workspace}
            onClick={() => uploadInput.current?.click()}
            className="flex h-9 shrink-0 items-center gap-1.5 rounded-full border border-line-strong px-3 text-sm font-medium text-foreground outline-none hover:bg-hover focus-visible:ring-2 focus-visible:ring-ring disabled:cursor-not-allowed disabled:opacity-50"
          >
            <Upload className="size-4" aria-hidden />
            {t("composer.uploadFiles")}
          </button>
          {demoMode && !threadId && <span className="text-xs text-fg-muted">{t("composer.uploadNeedsSession")}</span>}
          {demoMode && threadId && !workspace && (
            <span className="text-xs text-fg-muted">{t("composer.uploadNeedsDemoWorkspace")}</span>
          )}
          {demoMode === false && !workspace && <span className="text-xs text-fg-muted">{t("composer.uploadNeedsWorkspace")}</span>}
          <ComposerDataDirPicker
            open={pickerOpen}
            onClose={() => setPickerOpen(false)}
            onAddDataRoot={threadConfig.addDataRoot}
            workspacePath={threadConfig.config?.workspace ?? null}
            setMsFiles={setMsFiles}
          />
          {/* 项目由侧栏分组和首页问候标题下的选择负责，输入框里不再显示；
              只有旧对话没有项目（发送会被拦截）时才在这里留一个入口补选 */}
          {threadId && chatStarted && !workspace && (
            <WorkspaceBadge
              workspace={threadConfig.config?.workspace ?? null}
              onSelect={threadConfig.setWorkspace}
              lockChange={chatStarted}
              openRequest={workspaceRequest}
              demoMode={demoMode}
              onCreateWorkspace={threadConfig.createDemoWorkspace}
            />
          )}
          {goalArmed && !goalOpen && (
            <button
              type="button"
              data-testid="goal-chip"
              onClick={() => setGoalArmed(false)}
              title={t("composer.goalChipRemove")}
              aria-label={t("composer.goalChipRemove")}
              className="flex h-8 items-center gap-1.5 rounded-full border border-line bg-muted px-3 text-[13px] text-foreground transition-colors duration-150 outline-none hover:bg-hover focus-visible:ring-2 focus-visible:ring-ring"
            >
              <Target
                className="size-4"
                aria-hidden
              />
              {t("composer.goalMode")}
              <XIcon
                className="size-3 text-fg-subtle"
                aria-hidden
              />
            </button>
          )}
          <span
            aria-hidden
            className="ml-auto"
          />
          <TokenMeter threadId={threadId} />
          {stream.isLoading ? (
            <button
              key="stop"
              type="button"
              data-testid="composer-stop"
              onClick={() => void handleCancel()}
              aria-label={t("composer.stop")}
              title={t("composer.stop")}
              className="flex size-9 shrink-0 items-center justify-center rounded-full bg-primary text-primary-foreground transition-colors duration-150 outline-none hover:bg-primary/85 focus-visible:ring-2 focus-visible:ring-ring focus-visible:ring-offset-2"
            >
              <Square
                className="size-3.5 fill-current"
                aria-hidden
              />
            </button>
          ) : (
            <button
              type="submit"
              data-testid="composer-send"
              aria-label={t("composer.send")}
              title={t("composer.send")}
              className="flex size-9 shrink-0 items-center justify-center rounded-full bg-primary text-primary-foreground transition-colors duration-150 outline-none hover:bg-primary/85 focus-visible:ring-2 focus-visible:ring-ring focus-visible:ring-offset-2 disabled:bg-line-strong disabled:text-white"
              disabled={
                isLoading ||
                sendBlocked ||
                msFiles.some((f) => f.status === "uploading") ||
                (!input.trim() &&
                  citedFiles.length === 0 &&
                  contentBlocks.length === 0 &&
                  !msFiles.some((f) => f.status === "done"))
              }
            >
              <ArrowUp
                className="size-[18px]"
                strokeWidth={2}
                aria-hidden
              />
            </button>
          )}
        </div>
      </form>
    </div>
  );
}
