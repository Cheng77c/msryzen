"use client";

import { ChevronRight, Folder, FolderOpen, Link2 } from "lucide-react";
import { useEffect, useRef, useState } from "react";
import type { KeyboardEvent as ReactKeyboardEvent } from "react";

import { useT } from "@/i18n";
import { useFilesArtifactsT } from "@/i18n/files-artifacts";
import { cn } from "@/lib/utils";

import { samePath, type TreeRow } from "../lib/useFileTree";
import { FILE_KIND_ICON, fileKind } from "./file-kinds";

export function formatSize(bytes: number | undefined): string {
  if (bytes == null) return "";
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  if (bytes < 1024 * 1024 * 1024) return `${(bytes / (1024 * 1024)).toFixed(1)} MB`;
  return `${(bytes / (1024 * 1024 * 1024)).toFixed(1)} GB`;
}

/** Pseudo path of the data-directory group in the tree; never collides with a real path. */
const DATA_ROOTS_GROUP = "\u0000data-roots";
/** Pseudo path of `.msryzen/runs/<run_id>/` run artifacts group (§9.5). */
const RUN_ARTIFACTS_GROUP = "\u0000run-artifacts";

interface GroupSpec {
  path: string;
  name: string;
  open: boolean;
  rows: TreeRow[];
}

function appendGroups(base: TreeRow[], q: string, groups: GroupSpec[]): TreeRow[] {
  const out = [...base];
  for (const g of groups) {
    if (g.rows.length === 0) continue;
    const expanded = g.open || Boolean(q);
    out.push({ kind: "dir", path: g.path, name: g.name, depth: 0, expanded });
    if (expanded) out.push(...g.rows);
  }
  return out;
}

/** 行缩进：每层 0.875rem，跟着界面缩放一起变。 */
const indent = (depth: number) => ({
  paddingLeft: `calc(0.375rem + ${depth} * 0.875rem)`,
});

/**
 * 文件树（WAI-ARIA tree，扁平渲染 + `aria-level`）。
 *
 * 键盘：↑↓ 移动、→ 展开 / 进入第一个子项、← 收起 / 回到上级、Enter 或空格预览文件
 * （目录则展开收起）、Home / End 到首尾。只有一行在 Tab 序列里（roving tabindex）。
 */
export function FileTree({
  rows: treeRows,
  dataRootRows,
  runArtifactRows = [],
  query,
  selected,
  onToggle,
  onSelect,
  onRetry,
}: {
  rows: TreeRow[];
  /** Rows of the data directories outside the workspace (ordinary folders), listed as one group. */
  dataRootRows: TreeRow[];
  /** Rows under `.msryzen/runs/<run_id>/`, listed under the Run artifacts group (L4 9.5). */
  runArtifactRows?: TreeRow[];
  query: string;
  selected: string | null;
  onToggle: (path: string) => void;
  onSelect: (path: string) => void;
  onRetry: (path: string) => void;
}) {
  const t = useT();
  const fa = useFilesArtifactsT();
  const [dataRootsOpen, setDataRootsOpen] = useState(true);
  const [runArtifactsOpen, setRunArtifactsOpen] = useState(true);
  const [focused, setFocused] = useState<string | null>(null);
  const rowRefs = useRef(new Map<string, HTMLDivElement>());

  const q = query.trim().toLowerCase();
  const rows = appendGroups(treeRows, q, [
    { path: RUN_ARTIFACTS_GROUP, name: fa("fa.tree.runArtifacts"), open: runArtifactsOpen, rows: runArtifactRows },
    { path: DATA_ROOTS_GROUP, name: t("files.exposed"), open: dataRootsOpen, rows: dataRootRows },
  ]);

  const items = rows.filter(
    (row): row is Extract<TreeRow, { kind: "dir" | "file" }> =>
      row.kind !== "status",
  );
  const tabStop =
    items.find((row) => row.path === focused) ??
    items.find((row) => samePath(row.path, selected)) ??
    items[0];

  // 选中项（深链定位进来的也算）出现在树里时滚到可见。
  const scrolledFor = useRef<string | null>(null);
  useEffect(() => {
    if (!selected || scrolledFor.current === selected) return;
    const row = items.find((r) => samePath(r.path, selected));
    if (!row) return;
    scrolledFor.current = selected;
    rowRefs.current.get(row.path)?.scrollIntoView?.({ block: "nearest" });
  });

  const toggle = (path: string) => {
    if (path === DATA_ROOTS_GROUP) setDataRootsOpen((v) => !v);
    else if (path === RUN_ARTIFACTS_GROUP) setRunArtifactsOpen((v) => !v);
    else onToggle(path);
  };

  const moveTo = (index: number) => {
    const row = items[Math.max(0, Math.min(items.length - 1, index))];
    if (!row) return;
    setFocused(row.path);
    rowRefs.current.get(row.path)?.focus();
  };

  const onKeyDown = (
    event: ReactKeyboardEvent<HTMLDivElement>,
    row: Extract<TreeRow, { kind: "dir" | "file" }>,
  ) => {
    const index = items.indexOf(row);
    switch (event.key) {
      case "ArrowDown":
        moveTo(index + 1);
        break;
      case "ArrowUp":
        moveTo(index - 1);
        break;
      case "Home":
        moveTo(0);
        break;
      case "End":
        moveTo(items.length - 1);
        break;
      case "ArrowRight":
        if (row.kind !== "dir" || row.unit) return;
        if (!row.expanded) toggle(row.path);
        else if (items[index + 1]?.depth === row.depth + 1) moveTo(index + 1);
        break;
      case "ArrowLeft": {
        if (row.kind === "dir" && !row.unit && row.expanded) {
          toggle(row.path);
          break;
        }
        // 回到上级：往上找第一个层级更浅的行。
        for (let i = index - 1; i >= 0; i--) {
          if (items[i].depth < row.depth) {
            moveTo(i);
            break;
          }
        }
        break;
      }
      case "Enter":
      case " ":
        if (row.kind === "dir" && !row.unit) toggle(row.path);
        else onSelect(row.path);
        break;
      default:
        return;
    }
    event.preventDefault();
  };

  if (rows.length === 0 && q) {
    return (
      <p className="px-3 py-3 text-xs text-fg-subtle">{fa("fa.tree.noMatch")}</p>
    );
  }

  return (
    <div
      role="tree"
      aria-label={fa("fa.tree.label")}
      className="py-1"
    >
      {rows.map((row) => {
        if (row.kind === "status") {
          return (
            <div
              key={`status:${row.path}`}
              role="none"
              style={indent(row.depth + 1)}
              className={cn(
                "flex items-center gap-2 py-1 pr-2 text-[11.5px]",
                row.status === "error" ? "text-danger" : "text-fg-subtle",
              )}
            >
              {row.status === "loading" && t("files.loading")}
              {row.status === "empty" && t("files.emptyDir")}
              {row.status === "error" && (
                <>
                  <span
                    role="alert"
                    className="min-w-0 break-words"
                  >
                    {fa("fa.tree.listFailed", { error: row.error ?? "" })}
                  </span>
                  <button
                    type="button"
                    onClick={() => onRetry(row.path)}
                    className="shrink-0 rounded px-1.5 py-0.5 text-foreground underline-offset-2 hover:bg-hover hover:underline"
                  >
                    {fa("fa.tree.retry")}
                  </button>
                </>
              )}
            </div>
          );
        }

        // 数据目录（`.d`）是一个单元：像文件一样选中，不像文件夹那样展开。
        const isUnit = row.kind === "dir" && !!row.unit;
        const isDir = row.kind === "dir" && !isUnit;
        const isGroup = row.path === DATA_ROOTS_GROUP || row.path === RUN_ARTIFACTS_GROUP;
        const isSelected = !isDir && samePath(row.path, selected);
        const groupIcon = row.path === RUN_ARTIFACTS_GROUP ? FolderOpen : Link2;
        const Icon = isGroup
          ? groupIcon
          : isUnit
            ? Folder
            : isDir
              ? row.expanded
                ? FolderOpen
                : Folder
              : FILE_KIND_ICON[fileKind(row.name)];
        return (
          <div
            key={row.path}
            ref={(el) => {
              if (el) rowRefs.current.set(row.path, el);
              else rowRefs.current.delete(row.path);
            }}
            role="treeitem"
            aria-level={row.depth + 1}
            aria-expanded={isDir ? !!row.expanded : undefined}
            aria-selected={isDir ? undefined : isSelected}
            tabIndex={row === tabStop ? 0 : -1}
            title={isGroup ? undefined : isUnit ? `${row.name}（${fa("fa.tree.dataUnit")}）` : row.name}
            onClick={() => {
              setFocused(row.path);
              if (isDir) toggle(row.path);
              else onSelect(row.path);
            }}
            data-unit={isUnit ? "true" : undefined}
            onKeyDown={(event) => onKeyDown(event, row)}
            onFocus={() => setFocused(row.path)}
            style={indent(row.depth)}
            className={cn(
              "flex h-7 cursor-default items-center gap-1.5 rounded-md pr-2 text-[13px] text-foreground outline-none select-none hover:bg-hover focus-visible:ring-1 focus-visible:ring-line-strong focus-visible:ring-inset",
              isSelected && "bg-selected font-medium hover:bg-selected",
              isGroup && "mt-2 text-xs font-medium text-fg-muted",
            )}
          >
            {isDir ? (
              <ChevronRight
                aria-hidden
                className={cn(
                  "size-3.5 shrink-0 text-fg-subtle transition-transform",
                  row.expanded && "rotate-90",
                )}
                strokeWidth={1.6}
              />
            ) : (
              <span
                aria-hidden
                className="w-3.5 shrink-0"
              />
            )}
            <Icon
              aria-hidden
              className={cn(
                "size-4 shrink-0",
                isDir ? "text-fg-muted" : "text-fg-subtle",
              )}
              strokeWidth={1.5}
            />
            <span className="min-w-0 flex-1 truncate">{row.name}</span>
            {isUnit && (
              <span className="shrink-0 pl-2 text-[11px] text-fg-subtle">
                {fa("fa.tree.dataUnit")}
              </span>
            )}
            {!isDir && row.size != null && (
              <span className="shrink-0 pl-2 text-[11px] text-fg-subtle tabular-nums">
                {formatSize(row.size)}
              </span>
            )}
          </div>
        );
      })}
    </div>
  );
}
