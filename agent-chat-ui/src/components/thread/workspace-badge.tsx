"use client";

import { useEffect, useRef, useState } from "react";
import { Folder, FolderPlus } from "lucide-react";
import { useT } from "@/i18n";
import { useJobsT } from "@/i18n/jobs";
import { demoWorkspaceErrorMessage } from "@/lib/demo-mode";
import { cn } from "@/lib/utils";
import { toast } from "sonner";
import { FileTreeBrowser } from "./file-tree-browser";
import { displayProjectName, isDemoWorkspace } from "./history/projects";
import { rememberWorkspace, workspaceLandingPath } from "./workspace-gate";

interface WorkspaceBadgeProps {
  workspace: string | null;
  onSelect: (path: string) => Promise<void>;
  /**
   * When true, clicking a set badge is read-only (shows "fixed for
   * this chat" toast). When false, clicking re-opens the browser so
   * the user can still swap workspaces before the first message.
   */
  lockChange?: boolean;
  /** 值变化（且大于 0）时按点击 chip 处理，供「+」菜单的「切换工作区」调用。 */
  openRequest?: number;
  demoMode?: boolean | null;
  onCreateWorkspace?: () => Promise<void>;
}

function badgeErrorText(tj: ReturnType<typeof useJobsT>, err: unknown): string {
  const code = err instanceof Error ? (err as { code?: unknown }).code : undefined;
  if (code === "WORKSPACE_LOCKED") return tj("workspace.locked");
  return err instanceof Error ? err.message : String(err);
}

/**
 * 输入框控件行里的「工作区：名称」chip：只显示文件夹名，完整路径放在 tooltip（title）里。
 * 未选时是近黑描边的「选择工作区」（聊天没有它跑不起来，所以要醒目）；已选是浅灰描边的胶囊。
 *
 * 点未选的 chip 打开文件树；已选的在对话开始前仍可重选（见 `lockChange`）。
 */
export function WorkspaceBadge({
  workspace,
  onSelect,
  lockChange = false,
  openRequest = 0,
  demoMode = false,
  onCreateWorkspace,
}: WorkspaceBadgeProps) {
  const t = useT();
  const tj = useJobsT();
  const [browserOpen, setBrowserOpen] = useState(false);
  const [initialPath, setInitialPath] = useState<string | null>(null);
  const [submitting, setSubmitting] = useState(false);

  const hasWorkspace = Boolean(workspace);
  const locked = hasWorkspace && lockChange;
  const personalLabel = t("chat.personalWorkspace");
  // Windows 路径用反斜杠：两种分隔符都认
  const basename = workspace ? displayProjectName(workspace, personalLabel) : null;
  const displayPath = workspace
    ? isDemoWorkspace(workspace)
      ? personalLabel
      : workspace
    : null;

  async function handleSelect(picked: string) {
    setBrowserOpen(false);
    setSubmitting(true);
    try {
      await onSelect(picked);
      rememberWorkspace(picked);
    } catch (err) {
      toast.error(badgeErrorText(tj, err));
    } finally {
      setSubmitting(false);
    }
  }

  async function handleClick() {
    if (locked) {
      toast(tj("workspace.locked"), { duration: 4000 });
      return;
    }
    if (demoMode) {
      if (!onCreateWorkspace || hasWorkspace) return;
      setSubmitting(true);
      try {
        await onCreateWorkspace();
      } catch (err) {
        toast.error(demoWorkspaceErrorMessage(err, t));
      } finally {
        setSubmitting(false);
      }
      return;
    }
    // A set workspace reopens where it is; an unset one where the last
    // choice (or the deployment's workspace root) is.
    setInitialPath(workspace ?? (await workspaceLandingPath()));
    setBrowserOpen(true);
  }

  const handleClickRef = useRef(handleClick);
  handleClickRef.current = handleClick;
  useEffect(() => {
    if (openRequest > 0) void handleClickRef.current();
  }, [openRequest]);

  const chipTitle = displayPath
    ? locked
      ? `${displayPath} · ${tj("workspace.locked")}`
      : t("workspace.clickToChange", { path: displayPath })
    : demoMode
      ? t("chat.projectCreatePersonal")
      : t("workspace.chooseForChat");

  return (
    <>
      <span className="inline-flex flex-wrap items-center gap-2">
        <button
          type="button"
          data-onboarding-id="workspace-badge"
          data-testid="workspace-chip"
          aria-disabled={locked ? "true" : undefined}
          data-locked={locked ? "true" : undefined}
          onClick={() => void handleClick()}
          title={chipTitle}
          className={cn(
            "inline-flex h-8 max-w-[15rem] min-w-0 items-center gap-1.5 rounded-full border px-3 text-[13px] transition-colors duration-150 outline-none focus-visible:ring-2 focus-visible:ring-ring",
            hasWorkspace && locked && "cursor-not-allowed border-line bg-muted/60 text-fg-subtle opacity-60",
            hasWorkspace && !locked && "cursor-pointer border-line bg-card text-fg-muted hover:bg-hover",
            !hasWorkspace && "cursor-pointer border-foreground/60 bg-card font-medium text-foreground hover:bg-hover",
            submitting && "pointer-events-none opacity-60",
          )}
        >
          {hasWorkspace ? (
            <>
              <Folder
                className="size-4 shrink-0"
                strokeWidth={1.5}
                aria-hidden
              />
              <span className="truncate">
                {t("workspace.chip", { name: basename ?? "" })}
              </span>
            </>
          ) : (
            <>
              <FolderPlus
                className="size-4 shrink-0"
                strokeWidth={1.5}
                aria-hidden
              />
              <span>
                {demoMode
                  ? (submitting ? t("gate.creating") : t("chat.projectCreatePersonal"))
                  : t("workspace.choose")}
              </span>
            </>
          )}
        </button>
        {locked && (
          <span
            data-testid="workspace-locked-hint"
            className="text-xs text-fg-subtle"
          >
            {tj("workspace.locked")}
          </span>
        )}
      </span>

      {!demoMode && browserOpen && (
        <FileTreeBrowser
          mode="directory"
          initialPath={initialPath}
          onSelect={handleSelect}
          onCancel={() => setBrowserOpen(false)}
        />
      )}
    </>
  );
}
