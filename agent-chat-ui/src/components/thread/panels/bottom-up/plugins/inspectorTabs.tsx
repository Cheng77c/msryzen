// BU inspector 的两个可复用视图：
//   LogView       : 按 /api/logs 的字节偏移增量轮询 {tool}_stdout.log
//   OutputPreview : step.run_node_id 有值时从 /api/node-output 拉预览
//
// 这个文件曾经还有 InputsView 与 LineageView（「四个页签」）。两者在 D47 之前
// 就已经没有调用点了 —— 工作台的输入编辑与谱系视图各自另有实现，这两份是旧 BU
// 面板下线时留下的。c2-final 删除（D47），一并删掉只测它们的那份单测。

"use client";

import React, { useEffect, useRef, useState } from "react";

import { useT, type TranslationKey } from "@/i18n";
import { useNodeDetailT } from "@/i18n/node-detail";
import { nextLogPollDelay } from "@/lib/log-poll";
import { browseThreadId } from "@/components/thread/shell/tabs/lib/list-dir";
import {
  fetchNodeOutputPreview,
  nextPageOffset,
  type OutputPreview,
} from "@/lib/node-output";

const TERMINAL_STATUSES = new Set([
  "COMPLETED", "FAILED", "CANCELLED",
]);

async function fetchNodeRuntime(
  nodeId: string,
): Promise<{ output_dir: string | null; status: string | null } | null> {
  try {
    const r = await fetch(
      `/api/nodes?node_ids=${encodeURIComponent(nodeId)}`,
      { cache: "no-store" },
    );
    if (!r.ok) return null;
    const body = (await r.json()) as {
      nodes?: Array<{ output_dir?: string | null; status?: string | null }>;
    };
    const n = body.nodes?.[0];
    if (!n) return null;
    return { output_dir: n.output_dir ?? null, status: n.status ?? null };
  } catch {
    return null;
  }
}

/** Terminal colour/cursor codes some tools write into their logs. */
// eslint-disable-next-line no-control-regex
const ANSI = /\x1b\[[0-9;?]*[A-Za-z]/g;
/** A line that reports a failure: an error level, an exception or a
 *  non-zero exit. Case-sensitive on the level words so "0 errors" is not one. */
const ERROR_LINE =
  /\b(ERROR|Error|FATAL|SEVERE|Exception|Traceback)\b|\w+(Error|Exception)\b|exit (status|code) [1-9]/;
/** The tail shown by default; the rest is a click away. */
const MAX_SHOWN = 500;

export function isErrorLine(line: string): boolean {
  return ERROR_LINE.test(line);
}

/**
 * Live log tail for a submitted step. Polls /api/logs incrementally with
 * the byte offset returned by the previous call so we only fetch new
 * content, and stops once the backend reports done=true (terminal status).
 * The view follows the end of the log until the reader scrolls up; lines
 * that report a failure are marked, and the first of them is one click away.
 */
export function LogView({
  nodeId, tool,
}: {
  nodeId?: string | null;
  tool?: string;
}) {
  const t = useT();
  const nd = useNodeDetailT();
  const [lines, setLines] = useState<string[]>([]);
  const [outputDir, setOutputDir] = useState<string | null>(null);
  const offsetRef = useRef(0);
  const fileTokenRef = useRef<string | null>(null);
  const [follow, setFollow] = useState(true);
  const [showAll, setShowAll] = useState(false);
  const scrollRef = useRef<HTMLPreElement | null>(null);

  // Reset whenever the user clicks a different step (or before Run).
  useEffect(() => {
    setLines([]);
    setOutputDir(null);
    setFollow(true);
    setShowAll(false);
    offsetRef.current = 0;
    fileTokenRef.current = null;
  }, [nodeId]);

  // Resolve output_dir once per nodeId.
  useEffect(() => {
    if (!nodeId) return;
    let cancelled = false;
    void (async () => {
      const rt = await fetchNodeRuntime(nodeId);
      if (cancelled || !rt) return;
      setOutputDir(rt.output_dir);
    })();
    return () => {
      cancelled = true;
    };
  }, [nodeId]);

  // Incremental poll loop. Re-arms via setTimeout (not setInterval) so a
  // slow backend can't queue overlapping requests.
  useEffect(() => {
    if (!outputDir) return;
    let cancelled = false;
    let timer: ReturnType<typeof setTimeout> | null = null;
    let failures = 0;

    const tick = async () => {
      if (cancelled) return;
      const params = new URLSearchParams({
        output_dir: outputDir,
        offset: String(offsetRef.current),
      });
      const threadId = browseThreadId();
      if (threadId) params.set("thread_id", threadId);
      if (tool) params.set("tool", tool);
      if (fileTokenRef.current) params.set("file_token", fileTokenRef.current);
      let status: number | null = null;
      try {
        const r = await fetch(`/api/logs?${params}`);
        status = r.status;
        if (r.ok) {
          const data = (await r.json()) as {
            lines?: string[];
            offset?: number;
            file_token?: string;
            reset?: boolean;
            done?: boolean;
            status?: string;
          };
          if (!cancelled) {
            const clean = Array.isArray(data.lines)
              ? data.lines.map((l) => l.replace(ANSI, "")) : [];
            if (data.reset) {
              // The response is already a new page, or an empty page asking
              // us to retry from zero. Never append it to the old generation.
              setLines(clean);
              offsetRef.current = 0;
              fileTokenRef.current = null;
            } else if (clean.length > 0) {
              setLines((prev) => [...prev, ...clean]);
            }
            if (typeof data.offset === "number") offsetRef.current = data.offset;
            if (typeof data.file_token === "string") fileTokenRef.current = data.file_token;
            const needsReread = data.reset && !data.file_token;
            if (!needsReread && (data.done || (data.status && TERMINAL_STATUSES.has(data.status)))) {
              return; // stop polling
            }
          }
        }
      } catch { /* offline */ }
      failures = status !== null && status < 300 ? 0 : failures + 1;
      const next = nextLogPollDelay(status, 2000, failures - 1);
      if (!cancelled && next !== null) timer = setTimeout(tick, next);
    };
    void tick();
    return () => {
      cancelled = true;
      if (timer) clearTimeout(timer);
    };
  }, [outputDir, tool]);

  // Follow the end as lines arrive, unless the reader has scrolled away.
  useEffect(() => {
    if (!follow) return;
    const el = scrollRef.current;
    if (el) el.scrollTop = el.scrollHeight;
  }, [lines.length, follow, showAll]);

  if (!nodeId) {
    return <div className="nd-empty">{t("workbench.logs.empty")}</div>;
  }
  if (!outputDir) {
    return <div className="nd-empty">{nd("nd.logs.waiting")}</div>;
  }

  const hidden = showAll ? 0 : Math.max(0, lines.length - MAX_SHOWN);
  const shown = hidden > 0 ? lines.slice(hidden) : lines;
  const errorCount = lines.filter(isErrorLine).length;

  const onScroll = () => {
    const el = scrollRef.current;
    if (!el) return;
    const atEnd = el.scrollHeight - el.scrollTop - el.clientHeight < 24;
    if (atEnd !== follow) setFollow(atEnd);
  };
  const jumpToError = () => {
    const el = scrollRef.current;
    if (hidden > 0 && lines.slice(0, hidden).some(isErrorLine)) setShowAll(true);
    setFollow(false);
    requestAnimationFrame(() => {
      const line = scrollRef.current?.querySelector<HTMLElement>(".nd-log__line--err");
      if (!el || !line) return;
      // Relative to the log box itself (offsetTop would be relative to the
      // nearest positioned ancestor, the drawer).
      const top = line.getBoundingClientRect().top - el.getBoundingClientRect().top + el.scrollTop;
      el.scrollTop = Math.max(0, top - 12);
    });
  };

  return (
    <div className="bu-log nd-log">
      <div className="nd-log__bar">
        <span className="nd-log__meta">{nd("nd.logs.lines", { count: lines.length })}</span>
        {errorCount > 0 && (
          <button type="button" className="nd-link nd-log__err" data-testid="log-jump-error" onClick={jumpToError}>
            {nd("nd.logs.errors", { count: errorCount })} · {nd("nd.logs.jumpError")}
          </button>
        )}
        <label className="nd-log__follow">
          <input
            type="checkbox"
            checked={follow}
            onChange={(e) => setFollow(e.target.checked)}
            data-testid="log-follow"
          />
          {nd("nd.logs.follow")}
        </label>
      </div>
      {hidden > 0 && (
        <div className="nd-log__truncated">
          {nd("nd.logs.truncated", { shown: MAX_SHOWN, count: lines.length })}
          <button type="button" className="nd-link" onClick={() => setShowAll(true)}>
            {nd("nd.logs.showAll")}
          </button>
        </div>
      )}
      <pre
        ref={scrollRef}
        className="bu-log__pre nd-log__pre"
        data-testid="log-pre"
        onScroll={onScroll}
        tabIndex={0}
      >
        {lines.length === 0 ? (
          <span className="nd-log__none">{nd("nd.logs.noOutput")}</span>
        ) : (
          shown.map((l, i) => (
            <span
              key={hidden + i}
              className={"nd-log__line" + (isErrorLine(l) ? " nd-log__line--err" : "")}
            >
              {l}
              {"\n"}
            </span>
          ))
        )}
      </pre>
    </div>
  );
}


/** One written sentence for a failed read; the backend's own (English) reason is
 *  shown by the caller underneath it, as a note, never as the message itself. */
export function previewErrorText(
  p: Extract<OutputPreview, { ok: false }>,
  t: (key: TranslationKey, params?: Record<string, string | number>) => string,
): string {
  switch (p.kind) {
    case "timeout": return t("workbench.preview.timeout");
    case "network": return t("workbench.preview.errNetwork");
    case "format": return t("workbench.preview.errFormat");
    case "http": return t("workbench.preview.errHttp", { status: p.status ?? "" });
    default: return t("workbench.preview.errFailed");
  }
}

/** "Rows 101–200 of 250000": the data rows of this page (the header line is
 *  not a row), with the total only when the backend could count it. */
export function rangeLabel(
  p: Extract<OutputPreview, { ok: true }>,
  t: (key: TranslationKey, params?: Record<string, string | number>) => string,
): string {
  const n = p.lines_returned - (p.header_row != null ? 1 : 0);
  if (n <= 0) return t("workbench.preview.noRows");
  const from = (p.offset ?? 0) + 1;
  const to = (p.offset ?? 0) + n;
  return typeof p.rows_total === "number"
    ? t("workbench.preview.range", { from, to, total: p.rows_total })
    : t("workbench.preview.rangeUnknown", { from, to });
}

/**
 * Output preview for a step that has been submitted (step.run_node_id set).
 * Lists each output_file with first 100 lines on demand (deferred #9).
 */
export function OutputPreview({
  nodeId, outputFiles,
}: {
  nodeId?: string | null;
  outputFiles?: string[];
}) {
  const t = useT();
  const [selected, setSelected] = useState<string | null>(null);
  const [preview, setPreview] = useState<OutputPreview | null>(null);
  const [loading, setLoading] = useState(false);
  // Bumped by "retry": re-sends the CURRENT page (the offset trail is untouched).
  const [attempt, setAttempt] = useState(0);
  // The offsets of the pages visited so far, newest last: "previous" pops one.
  // Tagged with the (node, file) it belongs to so a stale trail reads as page 0.
  const target = `${nodeId ?? ""}\u0000${selected ?? ""}`;
  const [pages, setPages] = useState<{ target: string; trail: number[] }>({
    target,
    trail: [0],
  });
  const trail = pages.target === target ? pages.trail : [0];
  const offset = trail[trail.length - 1];

  // Auto-select first file when the list changes.
  useEffect(() => {
    if (outputFiles && outputFiles.length > 0) {
      setSelected(outputFiles[0]);
    } else {
      setSelected(null);
      setPreview(null);
    }
  }, [outputFiles]);

  // Fetch the page whenever (node, file, offset) changes. Each request belongs to
  // the effect run that sent it: when the target moves on, that run is cancelled
  // and its answer is dropped on arrival; the fetch itself has a total time limit.
  useEffect(() => {
    if (!nodeId || !selected) return;
    const ctl = new AbortController();
    setLoading(true);
    void (async () => {
      let p: OutputPreview;
      try {
        p = await fetchNodeOutputPreview(nodeId, selected, 100, {
          offset,
          signal: ctl.signal,
        });
      } catch {
        return; // superseded
      }
      if (!ctl.signal.aborted) {
        setPreview(p);
        setLoading(false);
      }
    })();
    return () => ctl.abort();
  }, [nodeId, selected, offset, attempt]);

  const goTo = (next: number[]) => setPages({ target, trail: next });
  // A `next_offset` that does not advance is no next page (no endless paging).
  const next = preview ? nextPageOffset(preview) : null;
  const hasPrev = trail.length > 1;

  if (!nodeId) {
    return (
      <div className="bu-output__placeholder">
        {t("workbench.preview.afterRun")}
      </div>
    );
  }

  if (!outputFiles || outputFiles.length === 0) {
    return <div className="bu-output__empty">{t("workbench.preview.noFiles")}</div>;
  }

  return (
    <div className="bu-output">
      <div>
        <label className="bu-output__label">{t("workbench.preview.file")}</label>
        <select
          value={selected ?? ""}
          onChange={(e) => setSelected(e.target.value || null)}
          className="bu-output__select"
          data-testid="bu-output-select"
        >
          {outputFiles.map((f) => (
            <option key={f} value={f}>{f.split("/").pop() || f}</option>
          ))}
        </select>
      </div>
      {loading && <div className="bu-output__loading">{t("workbench.preview.loading")}</div>}
      {preview && preview.ok && (
        <>
          <pre className="bu-output__pre" data-testid="bu-output-pre">
            {preview.preview}
            {preview.truncated_bytes && (
              <div className="bu-output__pre-truncated" data-testid="bu-output-truncated">
                {t("workbench.preview.truncatedPage")}
              </div>
            )}
          </pre>
          {(hasPrev || next !== null) && (
            <div className="bu-output__pager" data-testid="bu-output-pager">
              <button
                type="button"
                className="bu-output__pagebtn"
                data-testid="bu-output-prev"
                disabled={loading || !hasPrev}
                onClick={() => goTo(trail.slice(0, -1))}
              >
                {t("workbench.preview.prev")}
              </button>
              <span data-testid="bu-output-range">{rangeLabel(preview, t)}</span>
              <button
                type="button"
                className="bu-output__pagebtn"
                data-testid="bu-output-next"
                disabled={loading || next === null}
                onClick={() => next !== null && goTo([...trail, next])}
              >
                {t("workbench.preview.next")}
              </button>
            </div>
          )}
        </>
      )}
      {preview && !preview.ok && (
        <div className="bu-output__error" data-testid="bu-output-error">
          <div>{previewErrorText(preview, t)}</div>
          {preview.error && preview.kind !== "timeout" && !/^HTTP \d+$/.test(preview.error) && (
            <div data-testid="bu-output-error-reason">
              {t("workbench.preview.errReason", { reason: preview.error })}
            </div>
          )}
          <button
            type="button"
            className="bu-output__pagebtn"
            data-testid="bu-output-retry"
            disabled={loading}
            onClick={() => setAttempt((n) => n + 1)}
          >
            {t("workbench.preview.retry")}
          </button>
        </div>
      )}
    </div>
  );
}

// Back-compat alias: old call sites import OutputPlaceholder.
export const OutputPlaceholder = OutputPreview;
