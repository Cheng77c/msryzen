"use client";

import { ChevronRight, ChevronsDownUp, Folder, RefreshCw, Search, X } from "lucide-react";
import { useCallback, useEffect, useMemo, useState } from "react";

import { useT } from "@/i18n";
import { useFilesArtifactsT } from "@/i18n/files-artifacts";
import { isDataUnitDirName } from "@/lib/data-unit";
import { useThreadConfig } from "@/hooks/useThreadConfig";
import { cn } from "@/lib/utils";

import { displayPathLabel } from "../../file-tree-path";
import { displayProjectName } from "../../history/projects";
import type { DockTabProps } from "../dock-types";
import { FilePreview } from "./files/FilePreview";
import { FileTree } from "./files/FileTree";
import { fetchDirListing } from "./lib/list-dir";
import {
  buildRows,
  joinPath,
  samePath,
  useFileTree,
  type DirState,
  type TreeRow,
} from "./lib/useFileTree";

function basename(path: string): string {
  const parts = path.split(/[\\/]/).filter(Boolean);
  return parts[parts.length - 1] ?? path;
}

/** `path` 在 `root` 下时返回相对路径的各段，否则 null。两边的斜杠方向不论。 */
function relativeSegments(root: string, path: string): string[] | null {
  const norm = (p: string) => p.replace(/\\/g, "/").replace(/\/+$/, "");
  const r = norm(root);
  const p = norm(path);
  if (!p.startsWith(`${r}/`)) return null;
  return p.slice(r.length + 1).split("/").filter(Boolean);
}

/**
 * The data directories outside the workspace as ordinary folders (L9 §3.2): each root is a
 * collapsed directory row under the group; expanding one lists it level by level like the
 * workspace tree. The filter keeps a root whose name or loaded contents match.
 */
function useDataRootRows(roots: string[], query: string, enabled: boolean) {
  const [dirs, setDirs] = useState<Record<string, DirState>>({});
  const [open, setOpen] = useState<ReadonlySet<string>>(() => new Set());
  const { rows, missing } = useMemo(() => {
    const q = query.trim().toLowerCase();
    const out: TreeRow[] = [];
    const absent: string[] = [];
    for (const root of roots) {
      const below = buildRows(root, dirs, open, query);
      const expanded = q ? below.rows.length > 0 : open.has(root);
      if (q && !expanded && !basename(root).toLowerCase().includes(q)) continue;
      out.push({ kind: "dir", path: root, name: basename(root), depth: 1, expanded });
      if (!expanded) continue;
      out.push(...below.rows.map((row) => ({ ...row, depth: row.depth + 2 })));
      absent.push(...below.missing);
    }
    return { rows: out, missing: absent };
  }, [roots, dirs, open, query]);

  useEffect(() => {
    if (!enabled) return;
    for (const path of missing) {
      setDirs((d) => (d[path] ? d : { ...d, [path]: { status: "loading" } }));
      fetchDirListing(path, true).then(
        (entries) => setDirs((d) => ({ ...d, [path]: { status: "ok", entries } })),
        (err: unknown) => {
          const error = err instanceof Error ? err.message : String(err);
          setDirs((d) => ({ ...d, [path]: { status: "error", error } }));
        },
      );
    }
  }, [enabled, missing]);

  const toggle = useCallback(
    (path: string) =>
      setOpen((s) => {
        const next = new Set(s);
        if (!next.delete(path)) next.add(path);
        return next;
      }),
    [],
  );
  const retry = useCallback((path: string) => {
    setDirs((d) => {
      const next = { ...d };
      delete next[path];
      return next;
    });
  }, []);
  const collapseAll = useCallback(() => setOpen(new Set()), []);
  return { rows, toggle, retry, collapseAll };
}

/**
 * Lists `.msryzen/runs/<run_id>/` directories cleanly under a separate group (§9.5),
 * never touching or exposing any other directories under `.msryzen/`.
 */
function useRunArtifactRows(
  workspace: string | null,
  query: string,
  enabled: boolean,
  refreshKey: number,
) {
  const [runRoots, setRunRoots] = useState<string[]>([]);
  useEffect(() => {
    if (!workspace || !enabled) {
      setRunRoots([]);
      return;
    }
    let alive = true;
    const runsDir = joinPath(joinPath(workspace, ".msryzen"), "runs");
    fetchDirListing(runsDir, true)
      .then((entries) => {
        if (!alive) return;
        setRunRoots(entries.filter((e) => e.is_dir).map((e) => joinPath(runsDir, e.name)));
      })
      .catch(() => {
        if (alive) setRunRoots([]);
      });
    return () => {
      alive = false;
    };
  }, [workspace, enabled, refreshKey]);
  return useDataRootRows(runRoots, query, enabled);
}

const ICON_BUTTON =
  "inline-flex size-7 shrink-0 items-center justify-center rounded-md text-fg-muted hover:bg-hover hover:text-foreground";

/**
 * 文件标签页：原地展开的工作区文件树 + 预览。
 *
 * 只读——重命名 / 删除 / 新建是 agent 的工具职责（M4 `file_ops`），前端不做。
 * The data directories the user added outside the workspace are listed as one group at the end.
 */
export function FilesTab({
  threadId,
  workspace,
  active,
  params,
  setParams,
  insertIntoComposer,
}: DockTabProps) {
  const t = useT();
  const fa = useFilesArtifactsT();
  const selected = params.path ?? null;
  const [query, setQuery] = useState("");

  const [runRefreshKey, setRunRefreshKey] = useState(0);
  const tree = useFileTree(workspace, query, active);
  const { expand } = tree;
  const threadConfig = useThreadConfig(threadId);
  const dataRoots = useMemo(() => threadConfig.config?.data_roots ?? [], [threadConfig.config]);
  const dataTree = useDataRootRows(dataRoots, query, active);
  const runTree = useRunArtifactRows(workspace, query, active, runRefreshKey);
  const treeFor = (path: string) => {
    if (tree.rows.some((row) => row.path === path)) return tree;
    if (runTree.rows.some((row) => row.path === path)) return runTree;
    return dataTree;
  };

  // 深链（文件 chip、产出文件）指到子目录里的文件时，把它的各级上级目录展开。
  useEffect(() => {
    if (!workspace || !selected) return;
    const segments = relativeSegments(workspace, selected);
    if (!segments || segments.length < 2) return;
    const ancestors: string[] = [];
    let current = workspace;
    for (const segment of segments.slice(0, -1)) {
      current = joinPath(current, segment);
      ancestors.push(current);
    }
    expand(ancestors);
  }, [workspace, selected, expand]);

  const crumbs = selected
    ? (workspace && relativeSegments(workspace, selected)) ||
      (workspace && samePath(selected, workspace) ? [] : [basename(selected)])
    : [];
  const navTitleSource = selected ?? workspace;
  const selectedSize = tree.rows.find(
    (row) => row.kind === "file" && samePath(row.path, selected),
  );

  // A selected directory that is one dataset (a Bruker `.d`) is not previewed file by file.
  // Judged from the name, not from the rows shown: a collapsed or filtered-out parent does not
  // change what it is. A data directory the user added is an ordinary folder.
  const knownFile =
    !!selected && tree.rows.some((row) => row.kind === "file" && samePath(row.path, selected));
  const selectedIsUnit = !!selected && !knownFile && isDataUnitDirName(basename(selected));

  return (
    <div className="@container flex h-full min-h-0 w-full flex-col">
      <div className="flex h-11 shrink-0 items-center gap-2 border-b border-line bg-card px-3 text-xs">
        <nav
          aria-label={fa("fa.tree.path")}
          title={
            navTitleSource
              ? displayPathLabel(navTitleSource, t("filetree.sessionWorkspace"))
              : undefined
          }
          className="flex min-w-0 flex-1 items-center gap-1 overflow-hidden"
        >
          <Folder
            aria-hidden
            className="size-3.5 shrink-0 text-fg-subtle"
            strokeWidth={1.6}
          />
          <span
            className={cn(
              "max-w-[12rem] shrink-0 truncate",
              crumbs.length ? "text-fg-muted" : "font-medium text-foreground",
            )}
          >
            {workspace
              ? displayProjectName(workspace, t("chat.personalWorkspace"))
              : t("files.workspaceRoot")}
          </span>
          {crumbs.map((segment, index) => {
            const last = index === crumbs.length - 1;
            return (
              <span
                key={index}
                className={cn(
                  "flex items-center gap-1",
                  // 窄时先压缩中间各级，文件名尽量完整。
                  last ? "min-w-0 shrink" : "min-w-0 shrink-[4]",
                )}
              >
                <ChevronRight
                  aria-hidden
                  className="size-3 shrink-0 text-fg-subtle"
                />
                <span
                  aria-current={last ? "location" : undefined}
                  className={cn(
                    "truncate",
                    last ? "font-medium text-foreground" : "text-fg-muted",
                  )}
                >
                  {segment}
                </span>
              </span>
            );
          })}
        </nav>
        <button
          type="button"
          disabled={!selected}
          onClick={() => selected && insertIntoComposer(selected)}
          data-testid="files-cite"
          className="shrink-0 rounded-full border border-line-strong bg-background px-3 py-1 text-foreground transition-colors hover:bg-hover disabled:opacity-40"
        >
          {t("files.cite")}
        </button>
      </div>

      <div className="flex min-h-0 flex-1 flex-col @2xl:flex-row">
        <div
          data-testid="files-tree"
          // 窄坞（< 42rem）上下排：并排时预览只剩两百来像素，表格和日志都没法看。
          // 宽度用 rem（D61），跟着界面缩放一起变。
          className="flex h-[42%] shrink-0 flex-col border-b border-line bg-card @2xl:h-auto @2xl:w-64 @2xl:border-r @2xl:border-b-0 @4xl:w-72"
        >
          <div className="flex shrink-0 items-center gap-1 px-2 pt-2 pb-1">
            <label
              title={fa("fa.tree.filterHint")}
              className="flex h-7 min-w-0 flex-1 items-center gap-1.5 rounded-md border border-line bg-background px-2 text-xs text-fg-muted focus-within:border-line-strong"
            >
              <Search
                aria-hidden
                className="size-3.5 shrink-0"
                strokeWidth={1.6}
              />
              <input
                type="text"
                value={query}
                onChange={(event) => setQuery(event.target.value)}
                onKeyDown={(event) => {
                  if (event.key === "Escape" && query) {
                    event.preventDefault();
                    setQuery("");
                  }
                }}
                placeholder={fa("fa.tree.filter")}
                aria-label={fa("fa.tree.filter")}
                className="min-w-0 flex-1 bg-transparent text-foreground outline-none placeholder:text-fg-subtle"
              />
              {query && (
                <button
                  type="button"
                  onClick={() => setQuery("")}
                  aria-label={fa("fa.tree.clearFilter")}
                  title={fa("fa.tree.clearFilter")}
                  className="-mr-1 rounded p-0.5 text-fg-subtle hover:text-foreground"
                >
                  <X className="size-3" />
                </button>
              )}
            </label>
            <button
              type="button"
              onClick={() => { tree.collapseAll(); dataTree.collapseAll(); runTree.collapseAll(); }}
              aria-label={fa("fa.tree.collapseAll")}
              title={fa("fa.tree.collapseAll")}
              className={ICON_BUTTON}
            >
              <ChevronsDownUp className="size-3.5" strokeWidth={1.6} />
            </button>
            <button
              type="button"
              onClick={() => { tree.refresh(); setRunRefreshKey((n) => n + 1); }}
              aria-label={t("common.refresh")}
              title={t("common.refresh")}
              className={ICON_BUTTON}
            >
              <RefreshCw className="size-3.5" strokeWidth={1.6} />
            </button>
          </div>
          {threadConfig.error && !threadConfig.config && (
            <p role="alert" className="px-3 pb-1 text-[11.5px] text-danger">
              {fa("fa.tree.exposureFailed")}
            </p>
          )}
          <div className="min-h-0 flex-1 overflow-y-auto px-1.5 pb-2">
            <FileTree
              rows={tree.rows}
              dataRootRows={dataTree.rows}
              runArtifactRows={runTree.rows}
              query={query}
              selected={selected}
              onToggle={(path) => treeFor(path).toggle(path)}
              onSelect={(path) => setParams({ path })}
              onRetry={(path) => treeFor(path).retry(path)}
            />
          </div>
        </div>

        <div
          data-testid="files-preview"
          className="min-h-0 min-w-0 flex-1 bg-card"
        >
          {selectedIsUnit ? (
            <div
              data-testid="files-unit-note"
              className="flex h-full flex-col gap-1 p-4 text-sm"
            >
              <p className="font-medium text-foreground">{basename(selected!)}</p>
              <p className="text-fg-muted">{fa("fa.preview.dataUnit")}</p>
            </div>
          ) : (
            <FilePreview
              threadId={threadId}
              path={selected}
              size={selectedSize?.kind === "file" ? selectedSize.size : undefined}
              active={active}
            />
          )}
        </div>
      </div>
    </div>
  );
}
