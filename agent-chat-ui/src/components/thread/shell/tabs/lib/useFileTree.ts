"use client";

import { useCallback, useEffect, useMemo, useRef, useState } from "react";

import { isDataUnitDirName } from "@/lib/data-unit";
import { fetchDirListing, type DirEntry } from "./list-dir";

export type DirState =
  | { status: "loading" }
  | { status: "ok"; entries: DirEntry[] }
  | { status: "error"; error: string };

export type TreeRow =
  | {
      kind: "dir" | "file";
      path: string;
      name: string;
      depth: number;
      size?: number;
      /** 只对目录有意义：此刻是否展开显示。筛选时有命中的目录一律展开。 */
      expanded?: boolean;
      /** 只对目录有意义：数据目录（如 Bruker `.d`），作为一个单元显示，不可展开。 */
      unit?: boolean;
    }
  | {
      kind: "status";
      /** 这条状态属于哪个目录。 */
      path: string;
      depth: number;
      status: "loading" | "empty" | "error";
      error?: string;
    };

export function joinPath(dir: string, name: string): string {
  return `${dir}/${name}`.replace(/\/+/g, "/");
}

/**
 * 比较路径用的归一形式：统一分隔符、去 `\\?\`（及 `\\?\UNC\`）前缀、去尾斜杠；
 * Windows 风格的路径（盘符或 UNC）不分大小写，其余保持区分大小写。
 */
export function normalizePath(p: string): string {
  let s = p.replace(/\\/g, "/");
  if (/^\/\/[?.]\/UNC\//i.test(s)) s = "//" + s.slice(8);
  else if (/^\/\/[?.]\//.test(s)) s = s.slice(4);
  s = s.replace(/\/{2,}/g, (m, off) => (off === 0 && /^\/\/[^/]/.test(s) ? "//" : "/"));
  if (s.length > 1 && !/^[A-Za-z]:\/$/.test(s)) s = s.replace(/\/+$/, "");
  return /^([A-Za-z]:(\/|$)|\/\/)/.test(s) ? s.toLowerCase() : s;
}

/** 比较路径用：Windows 上深链可能带反斜杠、`\\?\` 前缀、尾斜杠或不同大小写。 */
export function samePath(a: string | null, b: string | null): boolean {
  if (a == null || b == null) return false;
  return normalizePath(a) === normalizePath(b);
}

/**
 * 把「已加载的目录 + 展开集合」摊平成一列可见行（扁平渲染，键盘上下移动就是数组
 * 下标加减）。顺带报出哪些展开着、却还没加载的目录。
 *
 * 有筛选词时：只在已加载的目录里找，名字命中的行连同它的上级目录一起显示，有命中
 * 的目录视为展开；不显示加载 / 空 / 出错这些状态行。
 */
export function buildRows(
  root: string,
  dirs: Record<string, DirState>,
  expanded: ReadonlySet<string>,
  query: string,
): { rows: TreeRow[]; missing: string[] } {
  const rows: TreeRow[] = [];
  const missing: string[] = [];
  const q = query.trim().toLowerCase();

  const walk = (dir: string, depth: number) => {
    const state = dirs[dir];
    if (!state) {
      missing.push(dir);
      rows.push({ kind: "status", path: dir, depth, status: "loading" });
      return;
    }
    if (state.status !== "ok") {
      rows.push({ kind: "status", path: dir, depth, ...state });
      return;
    }
    if (state.entries.length === 0) {
      rows.push({ kind: "status", path: dir, depth, status: "empty" });
      return;
    }
    for (const entry of state.entries) {
      const path = joinPath(dir, entry.name);
      const unit = entry.is_dir && isDataUnitDirName(entry.name);
      const open = entry.is_dir && !unit && expanded.has(path);
      rows.push({
        kind: entry.is_dir ? "dir" : "file",
        path,
        name: entry.name,
        depth,
        size: entry.size,
        expanded: entry.is_dir ? open : undefined,
        ...(unit ? { unit: true } : {}),
      });
      if (open) walk(path, depth + 1);
    }
  };

  /** 返回这个目录下（含子目录）命中的行；目录本身是否显示由上一层决定。 */
  const search = (dir: string, depth: number): TreeRow[] => {
    const state = dirs[dir];
    if (!state || state.status !== "ok") return [];
    const out: TreeRow[] = [];
    for (const entry of state.entries) {
      const path = joinPath(dir, entry.name);
      const hit = entry.name.toLowerCase().includes(q);
      const unit = entry.is_dir && isDataUnitDirName(entry.name);
      // 数据目录是一个整体：筛选不钻进去，里面的文件不会作为单独的命中出现。
      const below = entry.is_dir && !unit ? search(path, depth + 1) : [];
      if (!hit && below.length === 0) continue;
      out.push({
        kind: entry.is_dir ? "dir" : "file",
        path,
        name: entry.name,
        depth,
        size: entry.size,
        expanded: entry.is_dir ? !unit && below.length > 0 : undefined,
        ...(unit ? { unit: true } : {}),
      });
      out.push(...below);
    }
    return out;
  };

  if (q) rows.push(...search(root, 0));
  else walk(root, 0);
  return { rows, missing };
}

const STORAGE_PREFIX = "td.files.expanded:";
/** 记住的展开目录上限，防止 localStorage 里越攒越多。 */
const STORAGE_CAP = 200;

function readExpanded(root: string): string[] {
  try {
    const raw = window.localStorage.getItem(STORAGE_PREFIX + root);
    const parsed: unknown = raw ? JSON.parse(raw) : [];
    return Array.isArray(parsed)
      ? parsed.filter((p): p is string => typeof p === "string")
      : [];
  } catch {
    return [];
  }
}

function writeExpanded(root: string, paths: Iterable<string>) {
  try {
    const list = [...paths].slice(-STORAGE_CAP);
    window.localStorage.setItem(STORAGE_PREFIX + root, JSON.stringify(list));
  } catch {
    // 存不下就算了：展开状态只是方便，不影响功能。
  }
}

/**
 * 原地展开的文件树的数据层：按需逐层列目录（懒加载），展开状态按工作区记在本机。
 *
 * `enabled` 为假（标签页被切走但保活）时一个请求都不发；重新可见时把已加载的
 * 目录刷新一遍，因为离开期间 agent 可能写了新文件。
 */
export function useFileTree(
  root: string | null,
  query: string,
  enabled: boolean,
) {
  const [dirs, setDirs] = useState<Record<string, DirState>>({});
  // 展开集合连同它属于哪个工作区一起存：换工作区的那一帧里旧集合还在，不能把它
  // 当成新工作区的写回本机，也不能拿它去列新工作区的目录。
  const [expandedState, setExpandedState] = useState<{
    root: string | null;
    paths: ReadonlySet<string>;
  }>({ root: null, paths: new Set() });
  const expanded = useMemo(
    () =>
      expandedState.root === root
        ? expandedState.paths
        : (new Set() as ReadonlySet<string>),
    [expandedState, root],
  );
  const setExpanded = useCallback(
    (update: (paths: ReadonlySet<string>) => ReadonlySet<string>) =>
      setExpandedState((s) => ({ root: s.root, paths: update(s.paths) })),
    [],
  );
  // 换工作区或刷新时加一，旧请求的回包据此丢弃。
  const generation = useRef(0);
  const inflight = useRef(new Set<string>());

  useEffect(() => {
    generation.current += 1;
    inflight.current = new Set();
    setDirs({});
    setExpandedState({
      root,
      paths: new Set(root ? readExpanded(root) : []),
    });
  }, [root]);

  useEffect(() => {
    if (root && expandedState.root === root) {
      writeExpanded(root, expandedState.paths);
    }
  }, [root, expandedState]);

  const load = useCallback((path: string) => {
    if (inflight.current.has(path)) return;
    inflight.current.add(path);
    const gen = generation.current;
    // 已有内容时（刷新）先留着旧内容，回包后再换，避免整棵树闪一下。
    setDirs((d) =>
      d[path]?.status === "ok" ? d : { ...d, [path]: { status: "loading" } },
    );
    fetchDirListing(path, true)
      .then((entries) => {
        if (gen !== generation.current) return;
        setDirs((d) => ({ ...d, [path]: { status: "ok", entries } }));
      })
      .catch((err: unknown) => {
        if (gen !== generation.current) return;
        const error = err instanceof Error ? err.message : String(err);
        setDirs((d) => ({ ...d, [path]: { status: "error", error } }));
      })
      .finally(() => {
        if (gen === generation.current) inflight.current.delete(path);
      });
  }, []);

  const { rows, missing } = useMemo(
    () =>
      root
        ? buildRows(root, dirs, expanded, query)
        : { rows: [] as TreeRow[], missing: [] as string[] },
    [root, dirs, expanded, query],
  );

  // 展开着、还没加载的目录（含根）补加载。筛选时 `missing` 为空：筛选不触发加载。
  useEffect(() => {
    if (!enabled) return;
    for (const path of missing) load(path);
  }, [enabled, missing, load]);

  const refresh = useCallback(() => {
    if (!root) return;
    generation.current += 1;
    inflight.current = new Set();
    // 只刷新还看得见的目录；收起了的子目录丢掉缓存，下次展开再列。
    const visible = new Set<string>([root]);
    for (const row of rows) {
      if (row.kind === "dir" && row.expanded) visible.add(row.path);
    }
    setDirs((d) => {
      const next: Record<string, DirState> = {};
      for (const path of visible) if (d[path]) next[path] = d[path];
      return next;
    });
    for (const path of visible) load(path);
  }, [root, rows, load]);

  // 从隐藏回到可见：已有缓存就刷新一遍（没有缓存时上面的补加载已经在列了）。
  const wasEnabled = useRef(enabled);
  const hasCache = Object.keys(dirs).length > 0;
  useEffect(() => {
    if (enabled && !wasEnabled.current && hasCache) refresh();
    wasEnabled.current = enabled;
  }, [enabled, hasCache, refresh]);

  const toggle = useCallback(
    (path: string) =>
      setExpanded((s) => {
        const next = new Set(s);
        if (next.has(path)) next.delete(path);
        else next.add(path);
        return next;
      }),
    [setExpanded],
  );

  /** 展开一组目录（深链定位文件时展开它的各级上级目录）。 */
  const expand = useCallback(
    (paths: string[]) =>
      setExpanded((s) => {
        if (paths.every((p) => s.has(p))) return s;
        const next = new Set(s);
        for (const p of paths) next.add(p);
        return next;
      }),
    [setExpanded],
  );

  const collapseAll = useCallback(
    () => setExpanded(() => new Set()),
    [setExpanded],
  );

  const retry = useCallback(
    (path: string) => {
      setDirs((d) => {
        const next = { ...d };
        delete next[path];
        return next;
      });
    },
    [],
  );

  return { rows, toggle, expand, collapseAll, refresh, retry };
}
