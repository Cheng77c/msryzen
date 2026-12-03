import { Button } from "@/components/ui/button";
import { useThreads } from "@/providers/Thread";
import { Thread } from "@langchain/langgraph-sdk";
import { ReactNode, useCallback, useEffect, useId, useMemo, useRef, useState } from "react";

import { MsryzenMark } from "@/components/brand";
import { useQueryState, parseAsBoolean } from "nuqs";
import {
  Sheet,
  SheetContent,
  SheetDescription,
  SheetHeader,
  SheetTitle,
} from "@/components/ui/sheet";
import { Skeleton } from "@/components/ui/skeleton";
import { PanelLeftClose, Pencil, RefreshCw, Search, SquarePen, Trash2, X } from "lucide-react";
import { useMediaQuery } from "@/hooks/useMediaQuery";
import { cn } from "@/lib/utils";
import { SettingsButton } from "@/components/settings/SettingsSheet";
import { ThreadMenu } from "../chat/ThreadMenu";
import { useT } from "@/i18n";
import {
  ChevronDown,
  ChevronRight,
  Folder,
  FolderMinus,
  FolderPlus,
  MoreHorizontal,
  Plus,
} from "lucide-react";
import { Menu, MenuItem } from "@/components/ui/menu";
import { FileTreeBrowser } from "../file-tree-browser";
import { workspaceLandingPath } from "../workspace-gate";
import { toast } from "sonner";
import {
  displayThreadTitle,
  groupKey,
  groupThreadsByProject,
  loadCollapsed,
  saveCollapsed,
  threadFirstText,
  threadTitle,
  threadWorkspace,
} from "./projects";
import { startChatInProject } from "./start-in-project";
import { useEngineReady } from "@/lib/engine-ready";
import { reportStartupItem } from "@/lib/startup-marks";
import { useThreadActivity } from "@/providers/ThreadActivity";
import { useActivityT } from "@/i18n/activity";
import { ActivityMark, activityLabelKey, groupState } from "./activity-indicator";
import { DeleteSessionDialog } from "./DeleteSessionDialog";
import { SessionDeletionContext, useSessionDeletion, useSessionDeletions } from "./session-deletion";
import { useSessionDeleteT } from "@/i18n/session-delete";
import { useSessionTitleT } from "@/i18n/session-title";
import { checkRename, regenerateThreadTitle, renameThread, RENAME_MAX, useTitleOverrideVersion } from "@/lib/session-title";

/** 侧栏里的一行「图标 + 文字」（新建对话、搜索）：普通行，悬停浅灰。触屏（抽屉）时加高到 44px。 */
const ROW_CLASS =
  "flex w-full items-center gap-2.5 rounded-[10px] px-2.5 text-sm text-foreground transition-colors duration-150 outline-none hover:bg-hover focus-visible:ring-2 focus-visible:ring-ring focus-visible:ring-inset";

function NewChatAction({
  onClick,
  touch,
}: {
  onClick?: () => void;
  touch?: boolean;
}) {
  const [, setThreadId] = useQueryState("threadId");
  const t = useT();
  return (
    <button
      type="button"
      data-testid="sidebar-new-chat"
      onClick={() => {
        setThreadId(null);
        onClick?.();
      }}
      className={cn(ROW_CLASS, touch ? "h-11" : "h-[38px]")}
    >
      <SquarePen
        className="size-5 shrink-0"
        strokeWidth={1.5}
        aria-hidden
      />
      {t("chat.newChat")}
    </button>
  );
}

/** 「搜索」行：点开变成输入框，只在本地按标题过滤对话列表；Esc 或清除按钮收起。 */
function SearchAction({
  query,
  setQuery,
  touch,
}: {
  query: string;
  setQuery: (next: string) => void;
  touch?: boolean;
}) {
  const t = useT();
  const [open, setOpen] = useState(false);
  const input = useRef<HTMLInputElement>(null);
  const rowHeight = touch ? "h-11" : "h-[38px]";
  useEffect(() => {
    if (open) input.current?.focus();
  }, [open]);

  if (!open) {
    return (
      <button
        type="button"
        data-testid="sidebar-search"
        onClick={() => setOpen(true)}
        className={cn(ROW_CLASS, rowHeight)}
      >
        <Search
          className="size-5 shrink-0"
          strokeWidth={1.5}
          aria-hidden
        />
        {t("chat.search")}
      </button>
    );
  }
  const close = () => {
    setQuery("");
    setOpen(false);
  };
  return (
    <div
      className={cn(
        "flex w-full items-center gap-2.5 rounded-[10px] bg-card px-2.5 shadow-[0_0_0_1px_var(--line-strong)] focus-within:shadow-[0_0_0_2px_var(--ring)]",
        rowHeight,
      )}
    >
      <Search
        className="size-5 shrink-0 text-fg-muted"
        strokeWidth={1.5}
        aria-hidden
      />
      <input
        ref={input}
        data-testid="sidebar-search-input"
        type="search"
        value={query}
        onChange={(e) => setQuery(e.target.value)}
        onKeyDown={(e) => {
          if (e.key === "Escape") {
            e.preventDefault();
            e.stopPropagation();
            close();
          }
        }}
        aria-label={t("chat.searchLabel")}
        placeholder={t("chat.searchPlaceholder")}
        autoComplete="off"
        className="min-w-0 flex-1 bg-transparent text-sm outline-none placeholder:text-fg-subtle [&::-webkit-search-cancel-button]:hidden"
      />
      <button
        type="button"
        onClick={close}
        aria-label={t("chat.searchClear")}
        title={t("chat.searchClear")}
        className="flex size-6 shrink-0 items-center justify-center rounded-md text-fg-muted outline-none hover:bg-hover focus-visible:ring-2 focus-visible:ring-ring"
      >
        <X
          className="size-3.5"
          aria-hidden
        />
      </button>
    </div>
  );
}

function SectionLabel({ children }: { children: ReactNode }) {
  return (
    <div className="px-4 pt-4 pb-1.5 text-xs text-fg-subtle">
      {children}
    </div>
  );
}

function ThreadRow({
  thread,
  touch,
  nested,
  onThreadClick,
}: {
  thread: Thread;
  touch?: boolean;
  nested?: boolean;
  onThreadClick?: (threadId: string) => void;
}) {
  const [threadId, setThreadId] = useQueryState("threadId");
  const isActive = thread.thread_id === threadId;
  const { rowStateOf } = useThreadActivity();
  const activity = rowStateOf(thread.thread_id);
  const { infoOf, askDelete } = useSessionDeletion();
  const t = useT();
  const sd = useSessionDeleteT();
  const st = useSessionTitleT();
  useTitleOverrideVersion(); // 改名 / 重新生成后重画
  const deleting = infoOf(thread.thread_id);
  const titleId = useId();
  const rowRef = useRef<HTMLDivElement>(null);
  const title = threadTitle(thread);
  const isUntitled = !title || title === thread.thread_id;
  const shownTitle = isUntitled ? t("chat.untitled") : title;
  // 就地改名：草稿为 null 表示不在编辑
  const [draft, setDraft] = useState<string | null>(null);
  const [renameError, setRenameError] = useState<string | null>(null);
  const commitRename = async () => {
    if (draft === null) return;
    const check = checkRename(draft);
    if (!check.ok) {
      setRenameError(st("st.rename.tooLong"));
      return;
    }
    setDraft(null);
    setRenameError(null);
    // 与现有标题相同则不发请求（清空时也只在原本有手动名称时才有意义，后端对撤销是幂等的）
    if ((check.title ?? "") === title) return;
    try {
      await renameThread(thread.thread_id, check.title ?? "");
    } catch {
      toast.error(st("st.rename.failed"));
    }
  };
  const regenerate = async () => {
    try {
      const next = await regenerateThreadTitle(thread.thread_id);
      if (!next) toast.message(st("st.regenerate.none"));
    } catch {
      toast.error(st("st.regenerate.failed"));
    }
  };
  const rowClass = cn(
    "w-full shrink-0 rounded-[10px] px-2.5 text-left text-sm text-foreground transition-colors duration-150 outline-none",
    touch ? "h-11" : "h-9",
    nested && "pl-8",
  );
  if (deleting) {
    // 正在删除：不可打开、不可再删；阶段取自后端的删除进度
    const stageLabel =
      deleting.stage === "stopping"
        ? sd("sd.stage.stopping")
        : deleting.stage === "cleaning"
          ? deleting.filesLeft > 0
            ? sd("sd.stage.cleaningLeft", { n: deleting.filesLeft })
            : sd("sd.stage.cleaning")
          : sd("sd.stage.unknown");
    return (
      <div
        data-testid="thread-row-deleting"
        aria-disabled="true"
        title={deleting.lastError ? sd("sd.stage.retryLater") : undefined}
        className={cn(rowClass, "flex h-auto min-h-9 cursor-not-allowed flex-col justify-center py-1 text-fg-muted")}
      >
        <span className="truncate">{isUntitled ? sd("sd.row.untitled") : title}</span>
        <span className="truncate text-xs text-fg-subtle">
          {sd("sd.row.deleting")} · {deleting.lastError ? sd("sd.stage.retryLater") : stageLabel}
        </span>
      </div>
    );
  }
  if (draft !== null) {
    return (
      <div className={cn(rowClass, "flex flex-col justify-center")} data-testid="thread-rename-row">
        <input
          autoFocus
          data-testid="thread-rename-input"
          aria-label={st("st.rename.input")}
          title={st("st.rename.hint")}
          value={draft}
          maxLength={RENAME_MAX * 2}
          className="h-7 w-full rounded-md border border-border bg-background px-2 text-sm outline-none focus-visible:ring-2 focus-visible:ring-ring"
          onFocus={(e) => e.currentTarget.select()}
          onChange={(e) => {
            setDraft(e.target.value);
            setRenameError(null);
          }}
          onBlur={() => void commitRename()}
          onKeyDown={(e) => {
            if (e.key === "Enter") {
              e.preventDefault();
              void commitRename();
            } else if (e.key === "Escape") {
              e.preventDefault();
              setDraft(null);
              setRenameError(null);
            }
          }}
        />
        {renameError && (
          <span role="alert" className="truncate text-xs text-danger">{renameError}</span>
        )}
      </div>
    );
  }
  return (
    <div className="group/row relative" ref={rowRef}>
      <button
        type="button"
        aria-current={isActive ? "page" : undefined}
        className={cn(
          rowClass,
          "pr-9 hover:bg-hover focus-visible:ring-2 focus-visible:ring-ring focus-visible:ring-inset",
          isActive && "bg-selected hover:bg-selected",
        )}
        onClick={(e) => {
          e.preventDefault();
          onThreadClick?.(thread.thread_id);
          if (isActive) return;
          setThreadId(thread.thread_id);
        }}
      >
        <span className="flex items-center gap-2">
          <span id={titleId} className={cn("min-w-0 flex-1 truncate", activity === "unread" && "font-medium")}>{shownTitle}</span>
          <ActivityMark state={activity} />
        </span>
      </button>
      {touch ? (
        // 抽屉是模态的，挂到 body 的浮层菜单在里面点不到：触屏直接给一个删除按钮
        <button
          type="button"
          data-testid="thread-delete"
          onClick={() => askDelete(thread, rowRef.current)}
          aria-label={sd("sd.menu.delete")}
          aria-describedby={titleId}
          title={sd("sd.menu.delete")}
          className="absolute top-0 right-0 flex size-11 items-center justify-center rounded-md text-fg-muted outline-none hover:bg-hover hover:text-foreground focus-visible:ring-2 focus-visible:ring-ring"
        >
          <Trash2 className="size-4" strokeWidth={1.6} aria-hidden />
        </button>
      ) : (
        <div className="absolute top-1 right-1">
          <Menu
            label={sd("sd.menu.actions")}
            align="end"
            testId="thread-row-menu"
            trigger={(props, { open }) => (
              <button
                {...props}
                data-testid="thread-row-more"
                aria-label={sd("sd.menu.actions")}
                aria-describedby={titleId}
                title={sd("sd.menu.actions")}
                className={cn(
                  "flex size-7 items-center justify-center rounded-md text-fg-muted outline-none transition-opacity hover:bg-hover hover:text-foreground focus-visible:opacity-100 focus-visible:ring-2 focus-visible:ring-ring group-hover/row:opacity-100",
                  open ? "opacity-100" : "opacity-0",
                )}
              >
                <MoreHorizontal className="size-4" strokeWidth={1.6} aria-hidden />
              </button>
            )}
          >
            <MenuItem
              testId="thread-rename"
              icon={<Pencil className="size-4" strokeWidth={1.6} />}
              label={st("st.menu.rename")}
              onSelect={() => setDraft(isUntitled ? "" : title)}
            />
            <MenuItem
              testId="thread-regenerate-title"
              icon={<RefreshCw className="size-4" strokeWidth={1.6} />}
              label={st("st.menu.regenerate")}
              onSelect={() => void regenerate()}
            />
            <MenuItem
              testId="thread-delete"
              icon={<Trash2 className="size-4" strokeWidth={1.6} />}
              label={sd("sd.menu.delete")}
              onSelect={() => askDelete(thread, rowRef.current)}
            />
          </Menu>
        </div>
      )}
    </div>
  );
}

/** 组头右侧的小图标按钮：桌面上悬停才显示，触屏常显并加大到 44px 触控区。 */
const groupActionClass = (touch?: boolean, open?: boolean) =>
  cn(
    "flex shrink-0 items-center justify-center rounded-md text-fg-muted transition-opacity outline-none hover:bg-hover hover:text-foreground focus-visible:ring-2 focus-visible:ring-ring",
    touch
      ? "size-11"
      : cn("size-7 group-hover/project:opacity-100 focus-visible:opacity-100", open ? "opacity-100" : "opacity-0"),
  );

/**
 * 一个项目：组头（文件夹名 + 折叠 + 更多操作 + 在此项目中新建对话）和它的对话。
 * 没有对话的登记项目展开后显示「暂无对话」与新建按钮；后端还有未载入的对话时底部给「显示更多」。
 */
function ProjectSection({
  group,
  total,
  loadedCount,
  collapsed,
  onToggle,
  touch,
  onThreadClick,
  onNewInProject,
  onLoadMore,
  onRemove,
}: {
  group: ReturnType<typeof groupThreadsByProject>[number];
  /** 该组在后端的对话总数；未知时不显示「显示更多」 */
  total?: number;
  /** 后端分页组中已载入的条数，默认项目中的示例有独立工作区。 */
  loadedCount: number;
  collapsed: boolean;
  onToggle: () => void;
  touch?: boolean;
  onThreadClick?: (threadId: string) => void;
  onNewInProject?: (path: string) => void;
  onLoadMore?: () => Promise<void>;
  onRemove?: (path: string) => void;
}) {
  const t = useT();
  const [loadingMore, setLoadingMore] = useState(false);
  const label = group.path ? group.name : t("chat.defaultProject");
  const hasThreads = group.threads.length > 0 || (total ?? 0) > 0;
  // 折叠时组头汇总组内状态，收起来也不会漏掉运行中与新结果
  const { rowStateOf, unreadOf } = useThreadActivity();
  const ta = useActivityT();
  const summary = collapsed
    ? groupState(group.threads.map((th) => ({ state: rowStateOf(th.thread_id), unread: unreadOf(th.thread_id) })))
    : "idle";
  return (
    <div className="flex flex-col gap-0.5" data-testid={group.path ? "project-group" : "ungrouped-group"}>
      <div className="group/project flex items-center">
        <button
          type="button"
          onClick={onToggle}
          aria-expanded={!collapsed}
          // 组头按钮自带 aria-label，里面的汇总标记读不到：把它并进名称
          aria-label={[
            t("chat.projectToggle", { name: group.hint ? `${label} (${group.hint})` : label }),
            summary !== "idle" ? ta(activityLabelKey(summary, true)) : "",
          ]
            .filter(Boolean)
            .join(" · ")}
          title={group.path ?? undefined}
          className={cn(
            "flex min-w-0 flex-1 items-center gap-2 rounded-[10px] px-2.5 text-left text-sm font-medium text-foreground transition-colors outline-none hover:bg-hover focus-visible:ring-2 focus-visible:ring-ring focus-visible:ring-inset",
            touch ? "h-11" : "h-9",
          )}
        >
          {collapsed ? (
            <ChevronRight className="size-4 shrink-0 text-fg-subtle" aria-hidden />
          ) : (
            <ChevronDown className="size-4 shrink-0 text-fg-subtle" aria-hidden />
          )}
          {group.path && <Folder className="size-4 shrink-0 text-fg-muted" strokeWidth={1.6} aria-hidden />}
          <span className="truncate">{label}</span>
          {group.hint && (
            <span className="min-w-0 shrink truncate text-xs font-normal text-fg-subtle">
              {group.hint}
            </span>
          )}
          {summary !== "idle" && (
            <span className="ml-auto flex shrink-0 pl-1">
              <ActivityMark state={summary} group />
            </span>
          )}
        </button>
        {/* 抽屉是模态的（其外不接收指针），挂到 body 的浮层菜单在里面点不到：
            触屏只给空项目一个直接的移除按钮，有对话的项目本就不能移除。 */}
        {group.path && onRemove && touch && !hasThreads && (
          <button
            type="button"
            data-testid="project-remove"
            onClick={() => onRemove(group.path!)}
            aria-label={`${t("chat.projectRemove")}: ${label}`}
            title={t("chat.projectRemove")}
            className={groupActionClass(touch)}
          >
            <FolderMinus className="size-4" strokeWidth={1.6} aria-hidden />
          </button>
        )}
        {group.path && onRemove && !touch && (
          <Menu
            label={t("chat.projectActions", { name: label })}
            align="end"
            testId="project-menu"
            trigger={(props, { open }) => (
              <button
                {...props}
                data-testid="project-more"
                aria-label={t("chat.projectActions", { name: label })}
                title={t("chat.projectActions", { name: label })}
                className={groupActionClass(touch, open)}
              >
                <MoreHorizontal className="size-4" strokeWidth={1.6} aria-hidden />
              </button>
            )}
          >
            <MenuItem
              testId="project-remove"
              icon={<FolderMinus className="size-4" strokeWidth={1.6} />}
              label={t("chat.projectRemove")}
              description={hasThreads ? t("chat.projectRemoveBlocked") : t("chat.projectRemoveHint")}
              disabled={hasThreads}
              onSelect={() => onRemove(group.path!)}
            />
          </Menu>
        )}
        {group.path && onNewInProject && (
          <button
            type="button"
            data-testid="project-new-chat"
            onClick={() => onNewInProject(group.path!)}
            aria-label={t("chat.newInProjectNamed", { name: label })}
            title={t("chat.newInProject")}
            className={cn("mr-1", groupActionClass(touch))}
          >
            <Plus className="size-4" aria-hidden />
          </button>
        )}
      </div>
      {!collapsed &&
        group.threads.map((th) => (
          <ThreadRow
            key={th.thread_id}
            thread={th}
            touch={touch}
            nested
            onThreadClick={onThreadClick}
          />
        ))}
      {!collapsed && group.path && !hasThreads && (
        <div
          data-testid="project-empty"
          className={cn("flex items-center justify-between gap-2 pr-1 pl-8 text-sm", touch ? "h-11" : "h-9")}
        >
          <span className="truncate text-fg-subtle">{t("chat.projectEmpty")}</span>
          {onNewInProject && (
            <button
              type="button"
              data-testid="project-empty-new-chat"
              onClick={() => onNewInProject(group.path!)}
              aria-label={t("chat.newInProjectNamed", { name: label })}
              className="flex h-7 shrink-0 items-center gap-1 rounded-md px-2 text-fg-muted outline-none hover:bg-hover hover:text-foreground focus-visible:ring-2 focus-visible:ring-ring"
            >
              <Plus className="size-3.5" strokeWidth={1.6} aria-hidden />
              {t("chat.newChat")}
            </button>
          )}
        </div>
      )}
      {!collapsed && onLoadMore && total !== undefined && loadedCount < total && (
        <button
          type="button"
          data-testid="project-show-more"
          disabled={loadingMore}
          onClick={async () => {
            setLoadingMore(true);
            try {
              await onLoadMore();
            } finally {
              setLoadingMore(false);
            }
          }}
          className={cn(
            "w-full shrink-0 rounded-[10px] pl-8 text-left text-sm text-fg-muted transition-colors outline-none hover:bg-hover hover:text-foreground focus-visible:ring-2 focus-visible:ring-ring focus-visible:ring-inset disabled:opacity-60",
            touch ? "h-11" : "h-9",
          )}
        >
          {t("chat.showMore")}
        </button>
      )}
    </div>
  );
}

function ThreadList({
  threads,
  searching,
  onThreadClick,
  touch,
}: {
  /** 已载入的对话（每个项目先载入最近一页，其余经「显示更多」再取） */
  threads: Thread[];
  /** 搜索中：所有含匹配的项目一律展开（不改记住的折叠状态） */
  searching?: boolean;
  onThreadClick?: (threadId: string) => void;
  touch?: boolean;
}) {
  const [threadId, setThreadId] = useQueryState("threadId");
  const t = useT();
  const { listMeta, loadMoreThreads, removeProject } = useThreads();
  const [collapsed, setCollapsed] = useState<Set<string>>(new Set());
  useEffect(() => setCollapsed(loadCollapsed()), []);
  // 搜索时只列含匹配的项目，不列空项目
  const groups = groupThreadsByProject(threads, searching ? [] : listMeta.projects);

  // 当前打开的对话所在的项目自动展开：只在「当前所在项目」变化时展开一次，
  // 之后用户再把它收起也不会被顶回来。
  const active = threads.find((th) => th.thread_id === threadId);
  const activeGroup = active && groups.find((group) => group.threads.includes(active));
  const activeKey = activeGroup ? groupKey(activeGroup) : null;
  useEffect(() => {
    if (!activeKey) return;
    setCollapsed((prev) => {
      if (!prev.has(activeKey)) return prev;
      const next = new Set(prev);
      next.delete(activeKey);
      saveCollapsed(next);
      return next;
    });
  }, [activeKey]);

  const toggle = (key: string) =>
    setCollapsed((prev) => {
      const next = new Set(prev);
      if (next.has(key)) next.delete(key);
      else next.add(key);
      saveCollapsed(next);
      return next;
    });

  const newInProject = async (path: string) => {
    try {
      const id = await startChatInProject(path);
      await setThreadId(id);
      onThreadClick?.(id);
    } catch (err) {
      toast.error(t("chat.projectStartFailed"), {
        description: err instanceof Error ? err.message : String(err),
      });
    }
  };

  const loadMore = async (path: string | null, loaded: number) => {
    try {
      await loadMoreThreads(path, loaded);
    } catch (err) {
      toast.error(t("chat.showMoreFailed"), {
        description: err instanceof Error ? err.message : String(err),
      });
    }
  };

  const remove = async (path: string) => {
    try {
      await removeProject(path);
    } catch (err) {
      toast.error(t("chat.projectRemoveFailed"), {
        description: err instanceof Error ? err.message : String(err),
      });
    }
  };

  return (
    <div className="flex w-full min-h-0 flex-1 flex-col items-stretch gap-1 overflow-y-auto px-2 pb-3 [&::-webkit-scrollbar]:w-1.5 [&::-webkit-scrollbar-thumb]:rounded-full [&::-webkit-scrollbar-thumb]:bg-line-strong [&::-webkit-scrollbar-track]:bg-transparent">
      {groups.map((g) => {
        const key = groupKey(g);
        const loadedCount = g.path ? g.threads.length : g.threads.filter((thread) => !threadWorkspace(thread)).length;
        return (
          <ProjectSection
            key={key}
            group={g}
            // 搜索只过滤已载入的对话，这时的条数不是该组的全部，不显示「显示更多」
            total={searching ? undefined : listMeta.totals[g.path ?? ""]}
            loadedCount={loadedCount}
            collapsed={!searching && collapsed.has(key)}
            onToggle={() => toggle(key)}
            touch={touch}
            onThreadClick={onThreadClick}
            onNewInProject={(path) => void newInProject(path)}
            onLoadMore={() => loadMore(g.path, loadedCount)}
            onRemove={(path) => void remove(path)}
          />
        );
      })}
    </div>
  );
}

/** 「项目」小节的标题行，右边是「添加项目」：选一个文件夹登记为项目，并在其中开新对话。 */
function ProjectsHeader({ onPicked, touch }: { onPicked: () => void; touch?: boolean }) {
  const t = useT();
  const [, setThreadId] = useQueryState("threadId");
  const { addProject } = useThreads();
  const [open, setOpen] = useState(false);
  const [landing, setLanding] = useState<string | null>(null);
  return (
    <>
      <div className="flex items-center justify-between pr-3">
        <SectionLabel>{t("chat.projects")}</SectionLabel>
        <button
          type="button"
          data-testid="add-project"
          onClick={async () => {
            setLanding(await workspaceLandingPath());
            setOpen(true);
          }}
          aria-label={t("chat.addProject")}
          title={t("chat.addProject")}
          className={cn(
            "mt-3 flex items-center justify-center rounded-md text-fg-muted outline-none hover:bg-hover hover:text-foreground focus-visible:ring-2 focus-visible:ring-ring",
            touch ? "size-11" : "size-7",
          )}
        >
          <FolderPlus className="size-4" strokeWidth={1.6} aria-hidden />
        </button>
      </div>
      {open && (
        <FileTreeBrowser
          mode="directory"
          initialPath={landing}
          onSelect={async (picked) => {
            setOpen(false);
            // 先登记项目（空项目也留在侧栏），再在其中开新对话
            try {
              await addProject(picked);
            } catch (err) {
              toast.error(t("chat.projectAddFailed"), {
                description: err instanceof Error ? err.message : String(err),
              });
              return;
            }
            try {
              await setThreadId(await startChatInProject(picked));
              onPicked();
            } catch (err) {
              toast.error(t("chat.projectStartFailed"), {
                description: err instanceof Error ? err.message : String(err),
              });
            }
          }}
          onCancel={() => setOpen(false)}
        />
      )}
    </>
  );
}

function ThreadHistoryLoading() {
  return (
    <div className="flex w-full flex-1 flex-col items-stretch gap-1 overflow-y-auto px-2 pb-4">
      {Array.from({ length: 20 }).map((_, i) => (
        <Skeleton
          key={`skeleton-${i}`}
          className="h-8 w-full rounded-md"
        />
      ))}
    </div>
  );
}

/** 引擎启动期间的占位：骨架行 + 一句平静的说明（失败时只留说明，不转圈） */
function ThreadHistoryWaiting({ failed }: { failed: boolean }) {
  const t = useT();
  return (
    <div role="status" data-testid="history-engine-waiting" className="flex flex-col gap-2 px-4 py-2">
      <p className="text-[13px] text-fg-subtle">
        {failed ? t("engine.threadsFailed") : t("engine.threadsLoading")}
      </p>
      {!failed &&
        [0, 1, 2].map((i) => <Skeleton key={i} className="h-8 w-full rounded-md" />)}
    </div>
  );
}

export default function ThreadHistory() {
  const t = useT();
  // D33 的第二挂点需要它：折叠轨上的对话菜单在侧栏展开时不渲染。
  const [threadId, setThreadId] = useQueryState("threadId");
  const isLargeScreen = useMediaQuery("(min-width: 1024px)");
  // Default MUST match Thread/index.tsx (true), otherwise the first click on
  // the toggle no-ops because the two hooks disagree about the current value.
  const [chatHistoryOpen, setChatHistoryOpen] = useQueryState(
    "chatHistoryOpen",
    parseAsBoolean.withDefault(true),
  );

  const { getThreads, threads, setThreads, threadsLoading, setThreadsLoading } =
    useThreads();

  // 分析引擎还在后台启动时不拉列表（拉了只会失败），显示等待状态；就绪后自动拉一次。
  const { engine } = useEngineReady();
  const engineReady = engine === "ready";
  useEffect(() => {
    if (typeof window === "undefined" || !engineReady) return;
    setThreadsLoading(true);
    getThreads()
      .then((list) => {
        setThreads(list);
        reportStartupItem("thread_list", true);
      })
      .catch(console.error)
      .finally(() => setThreadsLoading(false));
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [engineReady]);

  // 删除会话：正在删除的会话后端搜索里已经没有，列表自己把它们补回来显示进度
  const refreshList = useCallback(() => {
    getThreads()
      .then(setThreads)
      .catch(console.error);
  }, [getThreads, setThreads]);
  const fetchIds = useCallback(
    () => getThreads().then((list) => list.map((th) => th.thread_id)).catch(() => null),
    [getThreads],
  );
  const { infoOf, begin, extraThreads, markLocal } = useSessionDeletions({
    threads,
    setThreads,
    currentThreadId: threadId,
    leaveThread: () => void setThreadId(null),
    refreshList,
    fetchIds,
  });
  const [deleteTarget, setDeleteTarget] = useState<Thread | null>(null);
  const sd = useSessionDeleteT();
  // 迟到的应答要按「此刻」的当前会话判断，而不是点确认时闭包里的那个
  const threadIdRef = useRef(threadId);
  threadIdRef.current = threadId;
  // 确认框关闭后焦点还给触发它的那一行；行已被移除就落到相邻行（或同一列表里的第一个按钮）
  const focusBack = useRef<{ row: HTMLElement | null; neighbor: HTMLElement | null; list: HTMLElement | null }>({
    row: null,
    neighbor: null,
    list: null,
  });
  const askDelete = useCallback((thread: Thread, anchor?: HTMLElement | null) => {
    focusBack.current = {
      row: anchor ?? null,
      neighbor: (anchor?.nextElementSibling ?? anchor?.previousElementSibling ?? null) as HTMLElement | null,
      list: anchor?.parentElement ?? null,
    };
    setDeleteTarget(thread);
  }, []);
  const deletion = useMemo(() => ({ infoOf, askDelete }), [infoOf, askDelete]);
  const closeDialog = () => setDeleteTarget(null);
  const restoreFocus = (event: Event) => {
    const { row, neighbor, list } = focusBack.current;
    const pick = (el: HTMLElement | null) =>
      el?.isConnected
        ? (el.querySelector<HTMLElement>('[data-testid="thread-row-more"],[data-testid="thread-delete"]') ??
          el.querySelector<HTMLElement>("button"))
        : null;
    const target =
      pick(row) ?? pick(neighbor) ?? pick(list) ?? document.querySelector<HTMLElement>('[data-testid="sidebar-new-chat"]');
    if (target) {
      event.preventDefault();
      target.focus();
    }
  };

  useTitleOverrideVersion(); // 搜索按最新标题匹配
  const [query, setQuery] = useState("");
  const needle = query.trim().toLowerCase();
  const allThreads = extraThreads.length ? [...threads, ...extraThreads] : threads;
  const shown = needle
    ? allThreads.filter(
        (th) =>
          displayThreadTitle(th, t("chat.untitled")).toLowerCase().includes(needle) ||
          threadFirstText(th).toLowerCase().includes(needle),
      )
    : allThreads;

  const sidebarBody = (touch: boolean) => (
    <>
      <div className="flex flex-col gap-0.5 px-2 pt-1">
        <NewChatAction
          touch={touch}
          onClick={() => {
            if (!isLargeScreen) setChatHistoryOpen(false);
          }}
        />
        <SearchAction
          query={query}
          setQuery={setQuery}
          touch={touch}
        />
      </div>

      <ProjectsHeader
        touch={touch}
        onPicked={() => {
          if (!isLargeScreen) setChatHistoryOpen(false);
        }}
      />
      {!engineReady ? (
        <ThreadHistoryWaiting failed={engine === "failed"} />
      ) : threadsLoading ? (
        <ThreadHistoryLoading />
      ) : needle && shown.length === 0 ? (
        <p
          role="status"
          className="px-4 py-2 text-[13px] text-fg-subtle"
        >
          {t("chat.searchEmpty")}
        </p>
      ) : (
        <ThreadList
          threads={shown}
          searching={!!needle}
          touch={touch}
          onThreadClick={() => {
            if (!isLargeScreen) setChatHistoryOpen(false);
          }}
        />
      )}

      {/* 设置：整个界面唯一的常驻入口（折叠态在对话头，见 ChatColumn）。 */}
      <div className="p-2">
        {/* 抽屉盖住了整个窄视口，对话头里的「更多」看不到：清理历史跟到这里。 */}
        {touch && <ThreadMenu threadId={threadId} variant="row" />}
        <SettingsButton variant="nav" touch={touch} />
      </div>
    </>
  );

  return (
    <SessionDeletionContext.Provider value={deletion}>
      <DeleteSessionDialog
        thread={deleteTarget}
        onClose={closeDialog}
        onDone={(thread, refused) => {
          closeDialog();
          setThreads((prev) => prev.filter((th) => th.thread_id !== thread.thread_id));
          if (thread.thread_id === threadIdRef.current) void setThreadId(null);
          if (refused.length) toast.warning(sd("sd.done.refused"), { description: refused.join("\n") });
          else toast.success(sd("sd.done"));
        }}
        onBackground={(thread, stage, filesLeft) => {
          closeDialog();
          begin(thread, { stage, filesLeft, lastError: null });
          if (thread.thread_id === threadIdRef.current) void setThreadId(null);
        }}
        onSubmitState={(thread, submitting) => markLocal(thread.thread_id, submitting)}
        onCloseAutoFocus={restoreFocus}
      />
      {/* 收起时这块**整个不渲染**。侧栏现在是栅格里的一条轨道，收起 = 轨道收到
          0 宽 + `overflow-hidden`：留在里面的那份内容肉眼看不见，却仍在
          x≥0 处接得到点击，Playwright 的 `:visible` 也照样算它可见——那正是
          fe-i18n §3.1 那条教训的形状（当时是被 framer-motion 平移出视口）。
          所以这里连同 `isLargeScreen` 一起判，任何时刻界面上都只有一份入口按钮：
          展开时在侧栏，收起时在对话头，窄视口下在抽屉里。线程列表由
          `useThreads` 的 context 持有，重挂不会重新拉一遍。 */}
      {chatHistoryOpen && isLargeScreen && (
        <div
          data-testid="app-sidebar"
          className="app-sidebar hidden h-screen w-full shrink-0 flex-col items-stretch border-r border-line bg-sidebar lg:flex"
        >
          <div className="flex h-12 w-full shrink-0 items-center gap-2 px-4">
            <MsryzenMark className="size-[22px] shrink-0" />
            <span
              translate="no"
              className="sr-only"
            >
              MSRyzen
            </span>
            <Button
              className="ml-auto size-8 text-fg-muted"
              variant="ghost"
              size="icon"
              onClick={() => setChatHistoryOpen((p) => !p)}
              aria-label={t("chat.collapseSidebar")}
              title={t("chat.collapseSidebar")}
            >
              <PanelLeftClose className="size-4" />
            </Button>
          </div>
          {sidebarBody(false)}
        </div>
      )}

      <div className="lg:hidden">
        <Sheet
          open={!!chatHistoryOpen && !isLargeScreen}
          onOpenChange={(open) => {
            if (isLargeScreen) return;
            setChatHistoryOpen(open);
          }}
        >
          <SheetContent
            side="left"
            className="app-sidebar flex w-[15.5rem] flex-col gap-0 bg-sidebar p-0 lg:hidden"
          >
            <SheetHeader className="flex-row items-center gap-2 px-4 pt-3 pb-2">
              <MsryzenMark className="size-[22px] shrink-0" />
              <SheetTitle
                translate="no"
                className="sr-only"
              >
                MSRyzen
              </SheetTitle>
              <SheetDescription className="sr-only">
                {t("chat.historyDescription")}
              </SheetDescription>
            </SheetHeader>
            {sidebarBody(true)}
          </SheetContent>
        </Sheet>
      </div>
    </SessionDeletionContext.Provider>
  );
}
