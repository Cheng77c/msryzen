"use client";

import { apiError } from "@/lib/api-error";
import { useCallback, useEffect, useRef, useState } from "react";
import { createPortal } from "react-dom";
import { Folder, FileText, ChevronRight, Home as HomeIcon } from "lucide-react";
import { Button } from "@/components/ui/button";
import { useT } from "@/i18n";
import { isDataUnitDirName } from "@/lib/data-unit";
import { cn } from "@/lib/utils";
import {
  displayBreadcrumbs,
  displayPathLabel,
  joinPath as joinNative,
} from "./file-tree-path";
import { browseThreadId } from "./shell/tabs/lib/list-dir";

interface Entry {
  name: string;
  is_dir: boolean;
  size?: number;
}

interface ListDirResponse {
  path: string;
  entries: Entry[];
}

interface FileTreeBrowserProps {
  /** Only allow selecting directories (for workspace picker) or files. */
  mode: "directory" | "file";
  /** Called with the absolute path of the user's selection. */
  onSelect?: (path: string) => void;
  /** File mode only: tick several files in a folder — or every file of one
   *  type there — and confirm them together through ``onSelectMany``. */
  multiple?: boolean;
  /** Called with the absolute paths of the ticked files (``multiple``). */
  onSelectMany?: (paths: string[]) => void;
  /** Called when the user cancels. */
  onCancel: () => void;
  /** Optional absolute path to open at. Falls back to the backend's
   *  ``/api/browse-default`` (env-driven, system-wide) when omitted, or when
   *  it can no longer be listed.
   *  Callers that already know the caller's context — notably file
   *  pickers opened for a thread that has a chosen workspace — should
   *  pass that workspace here so the picker lands where the user expects
   *  instead of the system default. */
  initialPath?: string | null;
  /** When set (file mode only), files whose basename doesn't end with
   *  one of these suffixes render greyed-out and unselectable.
   *  Directories remain navigable. Matching is case-insensitive and
   *  uses ``endsWith`` so both bare extensions (``.msalign``) and
   *  longer stem-bearing suffixes (``_ms2.msalign``) work — the latter
   *  lets pickers restrict to one variant of a multi-output tool. */
  acceptExts?: readonly string[];
  /** File mode only: directories whose name ends with one of these suffixes
   *  (``.d`` — a Bruker run) are one data unit: shown and picked like a file,
   *  never opened, so the files inside cannot be picked by mistake. */
  dirExts?: readonly string[];
  /** Where to portal the picker; defaults to ``document.body``. Opened from
   *  inside a modal dialog, pass the dialog's content element: a modal locks
   *  pointer events, focus and the accessibility tree to its own subtree. */
  container?: Element | null;
}

/** Lower-cased extension including the dot (``run.mzML`` → ``.mzml``). */
function extOf(name: string): string {
  const i = name.lastIndexOf(".");
  return i > 0 ? name.slice(i).toLowerCase() : "";
}

/**
 * Modal file-tree browser. Lands on ``initialPath`` when supplied,
 * otherwise on the backend's default path (``/api/browse-default``),
 * and lets the user navigate within the paths available to the deployment.
 *
 * State discipline: ``currentPath`` + ``entries`` are only updated
 * together on a successful list, so a failed navigation keeps the
 * last-known-good view intact.
 */
export function FileTreeBrowser({
  mode,
  onSelect,
  multiple = false,
  onSelectMany,
  onCancel,
  initialPath,
  acceptExts,
  dirExts,
  container,
}: FileTreeBrowserProps) {
  const t = useT();
  // Lowercase normalisation only — we use ``endsWith`` matching so
  // callers can supply either bare extensions (``.msalign``) or
  // longer stem-bearing suffixes (``_ms2.msalign``). Falls through
  // to ``null`` (no filter) when the prop is omitted.
  const normalizedExts = acceptExts && acceptExts.length > 0
    ? acceptExts.map((e) => e.toLowerCase())
    : null;
  const matchesAcceptExt = useCallback((name: string): boolean => {
    if (!normalizedExts) return true;
    const lower = name.toLowerCase();
    return normalizedExts.some((e) => lower.endsWith(e));
  }, [normalizedExts]);
  const many = mode === "file" && multiple;
  const [currentPath, setCurrentPath] = useState<string | null>(null);
  const [entries, setEntries] = useState<Entry[]>([]);
  const [selectedName, setSelectedName] = useState<string | null>(null);
  // ``multiple``: the ticked file names in the current folder, and the one
  // file type "Select all" is narrowed to ("" = every accepted file).
  const [picked, setPicked] = useState<ReadonlySet<string>>(() => new Set());
  const [typeFilter, setTypeFilter] = useState("");
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  /** Attempt to list *target*; commit on success only. */
  const navigate = useCallback(async (target: string): Promise<boolean> => {
    setLoading(true);
    setError(null);
    try {
      const res = await fetch("/api/list-dir", {
        method: "POST",
        headers: { "content-type": "application/json" },
        body: JSON.stringify({ path: target, thread_id: browseThreadId() }),
      });
      if (!res.ok) {
        const body = await res.json().catch(() => ({}));
        if (res.status === 403 && body.error === "directory is not available") {
          throw new Error(t("filetree.demoUnavailable"));
        }
        if (res.status === 503) {
          stopFallbackRef.current = true;
          const code = typeof body?.code === "string" ? body.code : "";
          if (code === "DEMO_SESSION_UNAVAILABLE" || body.error === "session is unavailable") {
            throw new Error(t("filetree.demoSessionUnavailable"));
          }
          if (code === "DEMO_CONFIG_UNAVAILABLE") {
            throw new Error(t("filetree.demoConfigUnavailable"));
          }
          if (code === "DEMO_STORE_UNAVAILABLE") {
            throw new Error(t("filetree.demoStoreUnavailable"));
          }
        }
        throw new Error(apiError(body, `HTTP ${res.status}`));
      }
      const data = (await res.json()) as ListDirResponse;
      setCurrentPath(data.path);
      setEntries(data.entries);
      setSelectedName(null);
      setPicked(new Set());
      return true;
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
      return false;
    } finally {
      setLoading(false);
    }
  }, [t]);

  // Pick a landing path once on mount: prefer the caller-supplied
  // ``initialPath`` (per-thread workspace for most pickers), fall back to
  // the system-wide default from the backend — also when that path can no
  // longer be listed (a folder chosen last time and since removed).
  const stopFallbackRef = useRef(false);
  useEffect(() => {
    let cancelled = false;
    stopFallbackRef.current = false;
    (async () => {
      try {
        const target = initialPath?.trim() || "";
        if (target && (await navigate(target))) return;
        if (cancelled || stopFallbackRef.current) return;
        const res = await fetch("/api/browse-default");
        if (!res.ok) throw new Error(`HTTP ${res.status}`);
        const { path } = (await res.json()) as { path: string };
        if (!cancelled) await navigate(path);
      } catch (err) {
        if (!cancelled) {
          setError(err instanceof Error ? err.message : String(err));
        }
      }
    })();
    return () => {
      cancelled = true;
    };
  }, [navigate, initialPath]);

  const joinPath = (name: string) => joinNative(currentPath ?? "", name);

  /** A file the user may pick now: accepted, and of the chosen type. */
  const isUnit = (entry: Entry): boolean =>
    mode === "file" && entry.is_dir && !!dirExts && isDataUnitDirName(entry.name, dirExts);
  const pickable = (entry: Entry): boolean =>
    (!entry.is_dir || isUnit(entry)) &&
    matchesAcceptExt(entry.name) &&
    (!many || !typeFilter || extOf(entry.name) === typeFilter);

  // The file types in this folder ("Type" menu), with how many of each.
  const typeCounts = new Map<string, number>();
  if (many) {
    for (const e of entries) {
      if ((e.is_dir && !isUnit(e)) || !matchesAcceptExt(e.name)) continue;
      const ext = extOf(e.name);
      if (ext) typeCounts.set(ext, (typeCounts.get(ext) ?? 0) + 1);
    }
    if (typeFilter && !typeCounts.has(typeFilter)) typeCounts.set(typeFilter, 0);
  }
  const pickableNames = entries.filter(pickable).map((e) => e.name);

  function togglePicked(name: string) {
    setPicked((prev) => {
      const next = new Set(prev);
      if (next.has(name)) next.delete(name);
      else next.add(name);
      return next;
    });
  }

  function chooseType(ext: string) {
    setTypeFilter(ext);
    // Drop ticks the new type no longer covers.
    if (ext) setPicked((prev) => new Set([...prev].filter((n) => extOf(n) === ext)));
  }

  function drillInto(entry: Entry) {
    if (!currentPath) return;
    if (entry.is_dir && !isUnit(entry)) {
      void navigate(joinPath(entry.name));
    } else if (many) {
      if (pickable(entry)) togglePicked(entry.name);
    } else if (mode === "file" && matchesAcceptExt(entry.name)) {
      setSelectedName(entry.name);
    }
  }

  function handleConfirm() {
    if (!currentPath) return;
    if (mode === "directory") {
      onSelect?.(currentPath);
    } else if (many) {
      // In folder order, not click order.
      const names = entries.filter((e) => picked.has(e.name)).map((e) => e.name);
      if (names.length > 0) onSelectMany?.(names.map(joinPath));
    } else if (selectedName) {
      onSelect?.(joinPath(selectedName));
    }
  }

  const confirmLabel =
    mode === "directory"
      ? t("filetree.confirmFolder")
      : many
        ? picked.size > 0
          ? t("filetree.confirmN", { n: String(picked.size) })
          : t("filetree.selectFiles")
        : t("filetree.selectFile");
  const confirmDisabled =
    mode === "directory" ? !currentPath : many ? picked.size === 0 : !selectedName;

  // Ancestor segments, each paired with its absolute prefix so a single
  // breadcrumb click can jump anywhere up the chain.
  const sessionWsLabel = t("filetree.sessionWorkspace");
  const crumbs = currentPath ? displayBreadcrumbs(currentPath, sessionWsLabel) : [];

  // Render through a portal to document.body so the modal escapes any
  // ancestor with a `transform` / `filter` (e.g. framer-motion's `layout`
  // on the chat column). Without this, `position: fixed` is contained by
  // that ancestor and the backdrop only covers part of the viewport.
  if (typeof document === "undefined") return null;

  return createPortal(
    // Above the workbench's fullscreen shell (.bu-shell--fullscreen, z-index
    // 9999), which data is now picked from.
    <div className="fixed inset-0 z-[10000] flex items-center justify-center bg-black/40 p-4">
      <div className="bg-background flex max-h-[80vh] w-full max-w-2xl flex-col overflow-hidden rounded-lg border shadow-lg">
        {/* Header */}
        <div className="flex items-center justify-between gap-3 border-b p-4">
          <h3 className="font-semibold">
            {mode === "directory" ? t("filetree.selectFolder") : many ? t("filetree.selectFiles") : t("filetree.selectFile")}
          </h3>
          {normalizedExts && (
            <span
              className="text-muted-foreground font-mono text-xs"
              title={t("filetree.extTitle")}
            >
              filter: {normalizedExts.join(", ")}
            </span>
          )}
        </div>

        {/* Clickable breadcrumb */}
        <div className="bg-muted/40 flex items-center gap-1 overflow-x-auto border-b p-2 text-sm">
          <Button
            variant="ghost"
            size="sm"
            onClick={() => void navigate("/")}
            disabled={loading}
            title={t("filetree.root")}
            className="h-7 px-2"
          >
            <HomeIcon className="size-3.5" />
          </Button>
          {crumbs.length === 0 && !currentPath && (
            <span className="text-muted-foreground px-2 text-xs">{t("filetree.loading")}</span>
          )}
          {crumbs.map((c, i) => (
            <span key={c.path} className="flex items-center">
              <ChevronRight className="text-muted-foreground size-3" />
              <Button
                variant="ghost"
                size="sm"
                onClick={() => void navigate(c.path)}
                disabled={loading || c.path === currentPath}
                className={cn(
                  "h-7 px-2 font-mono text-xs",
                  i === crumbs.length - 1 && "font-semibold",
                )}
                title={c.title ?? c.path}
              >
                {c.name}
              </Button>
            </span>
          ))}
        </div>

        {/* Multi-select: narrow to one file type, then tick all of it at once */}
        {many && !loading && typeCounts.size > 0 && (
          <div className="flex flex-wrap items-center gap-2 border-b px-4 py-2 text-xs">
            <label className="text-muted-foreground flex items-center gap-1.5">
              {t("filetree.type")}
              <select
                aria-label={t("filetree.fileType")}
                value={typeFilter}
                onChange={(e) => chooseType(e.target.value)}
                className="bg-background rounded border px-1.5 py-0.5 font-mono"
              >
                <option value="">{t("filetree.allFiles")}</option>
                {[...typeCounts].map(([ext, n]) => (
                  <option key={ext} value={ext}>
                    {ext} ({n})
                  </option>
                ))}
              </select>
            </label>
            <Button
              variant="ghost"
              size="sm"
              className="h-7 px-2 text-xs"
              disabled={pickableNames.length === 0}
              onClick={() => setPicked(new Set(pickableNames))}
            >
              {t("filetree.selectAll", { n: String(pickableNames.length) })}
            </Button>
            {picked.size > 0 && (
              <Button
                variant="ghost"
                size="sm"
                className="h-7 px-2 text-xs"
                onClick={() => setPicked(new Set())}
              >
                {t("filetree.clear")}
              </Button>
            )}
          </div>
        )}

        {/* Entries */}
        <div className="flex-1 overflow-auto">
          {loading && (
            <div className="text-muted-foreground p-6 text-center text-sm">
              {t("filetree.loading")}
            </div>
          )}
          {error && !loading && (
            <div className="text-destructive p-6 text-center text-sm">
              {error}
            </div>
          )}
          {!loading && !error && entries.length === 0 && currentPath && (
            <div className="text-muted-foreground p-6 text-center text-sm italic">
              {t("filetree.empty")}
            </div>
          )}
          {!loading && entries.length > 0 && (
            <ul className="divide-y">
              {entries.map((entry) => {
                const unit = isUnit(entry);
                const folder = entry.is_dir && !unit;
                const extOk = folder || matchesAcceptExt(entry.name);
                const isSelected = many
                  ? picked.has(entry.name)
                  : mode === "file" && !folder && entry.name === selectedName;
                // Directories: always clickable (so users can navigate
                // into them even when an extension filter is set on
                // files). Files: clickable in file-mode AND when the
                // extension filter (and, multi-selecting, the type) accepts them.
                const clickable =
                  folder || (mode === "file" && (many ? pickable(entry) : extOk));
                return (
                  <li key={entry.name}>
                    <button
                      type="button"
                      onClick={() => clickable && drillInto(entry)}
                      onDoubleClick={() => {
                        if (folder) drillInto(entry);
                        else if (many) {
                          // The two clicks a double-click carries have already
                          // ticked and unticked this row, leaving it exactly as
                          // it was. Settle it as ticked — an idempotent add, not
                          // a third toggle, so the gesture means "I want this
                          // one" whatever state the row started in.
                          if (pickable(entry)) {
                            setPicked((prev) => new Set(prev).add(entry.name));
                          }
                        } else if (mode === "file" && extOk && currentPath) {
                          onSelect?.(joinPath(entry.name));
                        }
                      }}
                      disabled={!clickable}
                      aria-pressed={many && !folder ? isSelected : undefined}
                      className={cn(
                        "flex w-full items-center gap-3 px-4 py-2 text-left text-sm transition-colors",
                        clickable && "hover:bg-muted/60",
                        isSelected && "bg-primary/10",
                        !clickable && "opacity-60",
                      )}
                    >
                      {many && !folder && (
                        <input
                          type="checkbox"
                          readOnly
                          tabIndex={-1}
                          aria-hidden
                          checked={isSelected}
                          className="pointer-events-none size-3.5 flex-shrink-0"
                        />
                      )}
                      {entry.is_dir ? (
                        <Folder className="size-4 flex-shrink-0 text-amber-600" />
                      ) : (
                        <FileText className="text-muted-foreground size-4 flex-shrink-0" />
                      )}
                      <span className="flex-1 truncate">{entry.name}</span>
                      {unit && (
                        <span
                          className="text-muted-foreground text-xs"
                          title={t("filetree.dataUnitHint")}
                        >
                          {t("filetree.dataUnit")}
                        </span>
                      )}
                      {!entry.is_dir && entry.size != null && (
                        <span className="text-muted-foreground text-xs tabular-nums">
                          {formatSize(entry.size)}
                        </span>
                      )}
                    </button>
                  </li>
                );
              })}
            </ul>
          )}
        </div>

        {/* Footer */}
        <div className="flex items-center justify-between gap-2 border-t p-3">
          <div className="text-muted-foreground truncate font-mono text-xs">
            {mode === "file" && !many && selectedName && currentPath
              ? displayPathLabel(joinPath(selectedName), sessionWsLabel)
              : currentPath
                ? displayPathLabel(currentPath, sessionWsLabel)
                : ""}
          </div>
          <div className="flex gap-2">
            <Button variant="outline" size="sm" onClick={onCancel}>
              {t("filetree.cancel")}
            </Button>
            <Button size="sm" onClick={handleConfirm} disabled={confirmDisabled}>
              {confirmLabel}
            </Button>
          </div>
        </div>
      </div>
    </div>,
    container ?? document.body,
  );
}

function formatSize(bytes: number): string {
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  if (bytes < 1024 * 1024 * 1024) return `${(bytes / (1024 * 1024)).toFixed(1)} MB`;
  return `${(bytes / (1024 * 1024 * 1024)).toFixed(1)} GB`;
}
