"use client";

import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { parseAsString, useQueryState, useQueryStates } from "nuqs";

import { DEFAULT_DOCK_TAB, findDockTab } from "./dock-registry";
import {
  DOCK_PARAM_KEYS,
  DOCK_QUERY_KEY,
  type DockTabId,
} from "./dock-types";
import {
  DOCK_DEFAULT_FRAC,
  DOCK_FRAC_MAX,
  DOCK_FRAC_MIN,
} from "./useShellLayout";

/**
 * 坞宽的存放处：个人习惯，按会话记，不进 URL、不进 checkpoint。
 *
 * 存的是**占视口的比例**而不是像素：像素在 1366 的笔记本上是半屏、在 2560 上只
 * 剩四分之一，同一个人换台电脑就得重拖一次（"不同电脑显示不一致"的一半）。
 * 像素的老值仍然读得回来——按当时的视口折成比例，见 `readStoredFrac`。
 */
const FRAC_STORAGE_KEY = "td.dockFrac";
const LEGACY_WIDTH_KEY = "td.dockWidth";

const PARAM_PARSERS = Object.fromEntries(
  DOCK_PARAM_KEYS.map((key) => [key, parseAsString]),
) as Record<(typeof DOCK_PARAM_KEYS)[number], typeof parseAsString>;

export interface WorkspaceDockState {
  open: boolean;
  activeId: DockTabId;
  /** 坞宽偏好，占视口的比例。真正的像素由外壳的宽度预算夹出来。 */
  widthFrac: number;
  setWidthFrac: (next: number) => void;
  /** 拖分隔条用：按当前视口把像素折成比例。 */
  setWidthPx: (next: number) => void;
  /** 打开坞并切到某标签（自动聚焦用）；`params` 只认已登记的名字。 */
  openTab: (id: DockTabId, params?: Record<string, string | null>) => void;
  /** 用户从标签条上手动选了一个标签。 */
  selectTab: (id: DockTabId) => void;
  /** 图标按钮语义：已在该标签就关坞，否则打开并切过去。 */
  toggleTab: (id: DockTabId) => void;
  close: () => void;
  /** 某标签的深链参数（键已去掉 `ws.<id>.` 前缀）。 */
  paramsFor: (id: DockTabId) => Record<string, string>;
  setParamsFor: (id: DockTabId, next: Record<string, string | null>) => void;
  /** 用户在本线程里手动切过标签——自动聚焦据此让路（设计稿 §2.4 新增守卫）。 */
  userSwitched: boolean;
}

function clampFrac(value: number): number {
  return Math.min(DOCK_FRAC_MAX, Math.max(DOCK_FRAC_MIN, value));
}

/**
 * 读回坞宽偏好。先看新键；没有就把老的像素值按当前视口折成比例——老用户这一
 * 会话拖出来的宽度因此不会变成一个异常值，也不会退回默认半屏。
 */
export function readStoredFrac(): number | null {
  if (typeof window === "undefined") return null;
  try {
    const raw = window.sessionStorage.getItem(FRAC_STORAGE_KEY);
    const parsed = raw == null ? Number.NaN : Number.parseFloat(raw);
    if (Number.isFinite(parsed) && parsed > 0) return clampFrac(parsed);

    const legacy = window.sessionStorage.getItem(LEGACY_WIDTH_KEY);
    const px = legacy == null ? Number.NaN : Number.parseFloat(legacy);
    const viewport = window.innerWidth;
    if (Number.isFinite(px) && px > 0 && viewport > 0) {
      return clampFrac(px / viewport);
    }
  } catch {
    /* sessionStorage 被禁用——退回默认比例 */
  }
  return null;
}

/**
 * 坞的状态机：开关 + 激活标签走 URL query（可分享、刷新不丢），
 * 深链参数走 `ws.<标签>.<名字>`，宽度走 sessionStorage。
 *
 * **视图状态一律不进 checkpoint**（`33292ab7` 的教训），所以这里没有任何
 * LangGraph state 字段。
 */
export function useWorkspaceDock(
  threadId: string | null,
  /** 坞由关变开时调用一次（外壳用它收起聊天历史轨）。 */
  onOpened?: () => void,
): WorkspaceDockState {
  const [rawActive, setRawActive] = useQueryState(DOCK_QUERY_KEY);
  const [params, setParams] = useQueryStates(PARAM_PARSERS);
  const [widthFrac, setFracState] = useState<number>(DOCK_DEFAULT_FRAC);
  const [userSwitched, setUserSwitched] = useState(false);

  // sessionStorage 只能在客户端读，服务端渲染时先用默认值，挂载后补上。
  useEffect(() => {
    const stored = readStoredFrac();
    if (stored != null) setFracState(stored);
  }, []);

  // 线程一变就把所有 `ws*` 参数清空：坞关上、深链归零、手动切换记号复位。
  // 旧外壳里的两段 per-thread 重置（关两个面板 + 关产物 + 清五个 ref）由这
  // 一条 + `DockBody` 的 `key={threadId}:{tabId}` 共同取代。
  const lastThreadIdRef = useRef<string | null>(threadId);
  useEffect(() => {
    if (lastThreadIdRef.current === threadId) return;
    lastThreadIdRef.current = threadId;
    setUserSwitched(false);
    void setRawActive(null);
    void setParams(
      Object.fromEntries(DOCK_PARAM_KEYS.map((key) => [key, null])) as never,
    );
  }, [threadId, setRawActive, setParams]);

  const activeId = (findDockTab(rawActive)?.id ?? DEFAULT_DOCK_TAB) as DockTabId;
  const open = findDockTab(rawActive) != null;

  const setWidthFrac = useCallback((next: number) => {
    const clamped = clampFrac(next);
    setFracState(clamped);
    try {
      window.sessionStorage.setItem(FRAC_STORAGE_KEY, clamped.toFixed(4));
    } catch {
      /* sessionStorage 被禁用——宽度只在本次渲染里生效 */
    }
  }, []);

  const setWidthPx = useCallback(
    (next: number) => {
      const viewport = typeof window === "undefined" ? 0 : window.innerWidth;
      if (viewport > 0) setWidthFrac(next / viewport);
    },
    [setWidthFrac],
  );

  // 坞第一次露面时收起历史轨，让面板有地方伸展。首开宽度不再单独算一次：
  // 默认比例就是半屏（`DOCK_DEFAULT_FRAC`），预算会把它夹进上下限。
  const prevOpenRef = useRef(false);
  useEffect(() => {
    if (open && !prevOpenRef.current) onOpened?.();
    prevOpenRef.current = open;
  }, [open, onOpened]);

  const writeParams = useCallback(
    (id: DockTabId, next: Record<string, string | null>) => {
      const patch: Record<string, string | null> = {};
      for (const [name, value] of Object.entries(next)) {
        const key = `${DOCK_QUERY_KEY}.${id}.${name}`;
        // 未登记的键写不进 URL（nuqs 要静态键），静默忽略而不是抛错：
        // 深链丢失不该让面板崩掉。新增参数请写进 DOCK_PARAM_KEYS。
        if ((DOCK_PARAM_KEYS as readonly string[]).includes(key)) {
          patch[key] = value;
        }
      }
      if (Object.keys(patch).length > 0) void setParams(patch as never);
    },
    [setParams],
  );

  const openTab = useCallback(
    (id: DockTabId, next?: Record<string, string | null>) => {
      void setRawActive(id);
      if (next) writeParams(id, next);
    },
    [setRawActive, writeParams],
  );

  const selectTab = useCallback(
    (id: DockTabId) => {
      setUserSwitched(true);
      void setRawActive(id);
    },
    [setRawActive],
  );

  const toggleTab = useCallback(
    (id: DockTabId) => {
      setUserSwitched(true);
      void setRawActive((current) => (current === id ? null : id));
    },
    [setRawActive],
  );

  const close = useCallback(() => {
    void setRawActive(null);
  }, [setRawActive]);

  const paramsFor = useCallback(
    (id: DockTabId) => {
      const prefix = `${DOCK_QUERY_KEY}.${id}.`;
      const out: Record<string, string> = {};
      for (const [key, value] of Object.entries(params)) {
        if (typeof value === "string" && key.startsWith(prefix)) {
          out[key.slice(prefix.length)] = value;
        }
      }
      return out;
    },
    [params],
  );

  const setParamsFor = useCallback(
    (id: DockTabId, next: Record<string, string | null>) => writeParams(id, next),
    [writeParams],
  );

  return useMemo(
    () => ({
      open,
      activeId,
      widthFrac,
      setWidthFrac,
      setWidthPx,
      openTab,
      selectTab,
      toggleTab,
      close,
      paramsFor,
      setParamsFor,
      userSwitched,
    }),
    [
      open,
      activeId,
      widthFrac,
      setWidthFrac,
      setWidthPx,
      openTab,
      selectTab,
      toggleTab,
      close,
      paramsFor,
      setParamsFor,
      userSwitched,
    ],
  );
}
