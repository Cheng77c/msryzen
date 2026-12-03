"use client";

import { useState } from "react";
import { ChevronDown, Folder, FolderOpen, FolderPlus } from "lucide-react";
import { toast } from "sonner";

import { Menu, MenuItem, MenuLabel, MenuSeparator } from "@/components/ui/menu";
import { useT } from "@/i18n";
import { useJobsT } from "@/i18n/jobs";
import { demoWorkspaceErrorMessage } from "@/lib/demo-mode";
import { cn } from "@/lib/utils";
import { useThreads } from "@/providers/Thread";
import { FileTreeBrowser } from "../file-tree-browser";
import { LAST_WORKSPACE_KEY, rememberWorkspace, workspaceLandingPath } from "../workspace-gate";
import { displayProjectName, isDemoWorkspace, projectChoices } from "../history/projects";

function projectPickErrorText(tj: ReturnType<typeof useJobsT>, err: unknown): string {
  const code = err instanceof Error ? (err as { code?: unknown }).code : undefined;
  if (code === "WORKSPACE_LOCKED") return tj("workspace.locked");
  return err instanceof Error ? err.message : String(err);
}

function lastWorkspace(): string | null {
  try {
    return window.localStorage.getItem(LAST_WORKSPACE_KEY);
  } catch {
    return null;
  }
}

/**
 * 首页问候标题下的项目选择（仿 Codex「要在 [项目 ▾] 里做什么」）：列出侧栏已有的项目
 * 和「选择文件夹…」。选中即设为这个尚未开始的对话的工作区；对话开始后不再显示，
 * 工作区随之固定（输入框里的只读胶囊显示它）。
 */
export function ProjectPicker({
  workspace,
  onSelect,
  demoMode,
  onCreateWorkspace,
}: {
  workspace: string | null;
  onSelect: (path: string) => Promise<void>;
  demoMode: boolean | null;
  onCreateWorkspace: () => Promise<void>;
}) {
  const t = useT();
  const tj = useJobsT();
  const { threads, listMeta } = useThreads();
  const [browserOpen, setBrowserOpen] = useState(false);
  const [landing, setLanding] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);
  const choices = projectChoices(threads, [
    ...listMeta.projects.map((p) => p.path),
    workspace,
    lastWorkspace(),
  ]).filter((c) => !isDemoWorkspace(c.path) || c.path === workspace);
  const personalLabel = t("chat.personalWorkspace");
  const labelFor = (path: string) => displayProjectName(path, personalLabel);
  const current = choices.find((c) => c.path === workspace);
  const currentIsDemo = Boolean(workspace && isDemoWorkspace(workspace));

  const choose = async (path: string) => {
    if (path === workspace) return;
    setBusy(true);
    try {
      await onSelect(path);
      rememberWorkspace(path);
    } catch (err) {
      toast.error(t("chat.projectSetFailed"), {
        description: projectPickErrorText(tj, err),
      });
    } finally {
      setBusy(false);
    }
  };

  const createWorkspace = async () => {
    setBusy(true);
    try {
      await onCreateWorkspace();
    } catch (err) {
      toast.error(t("chat.projectCreateFailed"), {
        description: demoWorkspaceErrorMessage(err, t),
      });
    } finally {
      setBusy(false);
    }
  };

  return (
    <>
      <Menu
        label={t("chat.projectPickLabel")}
        testId="project-picker-menu"
        trigger={(props, { open }) => (
          <button
            {...props}
            data-testid="project-picker"
            data-onboarding-id="workspace-badge"
            aria-label={
              workspace
                ? `${t("chat.projectPickLabel")}: ${labelFor(workspace)}`
                : t("chat.projectPickLabel")
            }
            title={
              workspace ? (currentIsDemo ? personalLabel : workspace) : undefined
            }
            className={cn(
              "inline-flex h-8 max-w-[min(22rem,100%)] min-w-0 items-center gap-1.5 rounded-lg px-2.5 text-[13px] transition-colors duration-150 outline-none hover:bg-hover focus-visible:ring-2 focus-visible:ring-ring",
              workspace ? "text-fg-muted hover:text-foreground" : "font-medium text-foreground",
              open && "bg-hover text-foreground",
              busy && "pointer-events-none opacity-60",
            )}
          >
            {workspace ? (
              <Folder className="size-4 shrink-0 text-fg-muted" strokeWidth={1.6} aria-hidden />
            ) : (
              <FolderPlus className="size-4 shrink-0" strokeWidth={1.6} aria-hidden />
            )}
            <span className="truncate">
              {workspace ? labelFor(workspace) : t("chat.projectPick")}
            </span>
            {!currentIsDemo && current?.hint && (
              <span className="min-w-0 shrink truncate text-xs text-fg-subtle">{current.hint}</span>
            )}
            <ChevronDown className="size-3.5 shrink-0 text-fg-subtle" strokeWidth={1.6} aria-hidden />
          </button>
        )}
      >
        {choices.length > 0 && <MenuLabel>{t("chat.projects")}</MenuLabel>}
        {choices.map((c) => {
          const demoChoice = isDemoWorkspace(c.path);
          return (
            <MenuItem
              key={c.path}
              testId="project-choice"
              role="menuitemradio"
              checked={c.path === workspace}
              icon={<Folder className="size-4" strokeWidth={1.6} />}
              label={labelFor(c.path)}
              value={demoChoice ? undefined : c.hint || undefined}
              title={demoChoice ? personalLabel : c.path}
              onSelect={() => void choose(c.path)}
            />
          );
        })}
        {choices.length > 0 && <MenuSeparator />}
        {demoMode && !workspace && (
          <MenuItem
            icon={<FolderPlus className="size-4" strokeWidth={1.6} />}
            label={t("chat.projectCreatePersonal")}
            onSelect={() => void createWorkspace()}
          />
        )}
        <MenuItem
          testId="project-browse"
          icon={<FolderOpen className="size-4" strokeWidth={1.6} />}
          label={t("chat.projectBrowse")}
          onSelect={() => {
            void (async () => {
              setLanding(workspace ?? (await workspaceLandingPath()));
              setBrowserOpen(true);
            })();
          }}
        />
      </Menu>
      {browserOpen && (
        <FileTreeBrowser
          mode="directory"
          initialPath={landing}
          onSelect={(picked) => {
            setBrowserOpen(false);
            void choose(picked);
          }}
          onCancel={() => setBrowserOpen(false)}
        />
      )}
    </>
  );
}
