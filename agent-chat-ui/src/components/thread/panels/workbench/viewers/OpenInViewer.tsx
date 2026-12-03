// "Open in viewer" / "Adapt format": POST to the visualization endpoints, then
// open the resulting dataset or format-adaptation workspace in a new tab.
//
// All of the work — which directory, which slug, which recipe or case — happens
// in `service/viewer_client` on the backend, the same module the agent's
// `visualize` tool calls, so the buttons and the agent cannot disagree about
// one node.
"use client";

import { apiError } from "@/lib/api-error";
import React, { useEffect, useRef, useState } from "react";
import { ExternalLink, Wand2 } from "lucide-react";

import { useT } from "@/i18n";

/** Preparing or recipe-importing a dataset can take up to several minutes. */
export const VISUALIZE_TIMEOUT_MS = 300_000;
export const ADAPT_TIMEOUT_MS = 60_000;

function isSafeBrowserUrl(raw: unknown): raw is string {
  if (typeof raw !== "string" || !raw.trim()) return false;
  try {
    const parsed = new URL(raw, window.location.origin);
    return parsed.protocol === "http:" || parsed.protocol === "https:";
  } catch {
    return false;
  }
}

export function AdaptInViewer({
  nodeId,
  timeoutMs = ADAPT_TIMEOUT_MS,
}: {
  nodeId: string;
  timeoutMs?: number;
}) {
  const t = useT();
  const [busy, setBusy] = useState(false);
  const [note, setNote] = useState<{ text: string; reason?: string } | null>(null);
  const inflight = useRef<AbortController | null>(null);

  useEffect(() => {
    setNote(null);
    setBusy(false);
    return () => {
      inflight.current?.abort();
      inflight.current = null;
    };
  }, [nodeId]);

  async function adapt() {
    if (inflight.current) return;
    const ctl = new AbortController();
    inflight.current = ctl;
    let timedOut = false;
    const timer = setTimeout(() => {
      timedOut = true;
      ctl.abort();
    }, timeoutMs);
    setBusy(true);
    setNote(null);
    try {
      const r = await fetch("/api/visualize/adapt", {
        method: "POST",
        headers: { "content-type": "application/json" },
        body: JSON.stringify({ node_id: nodeId }),
        signal: ctl.signal,
      });
      let body: { url?: string; reason?: string; error?: string } = {};
      try {
        body = (await r.json()) as typeof body;
      } catch (e) {
        if (ctl.signal.aborted) throw e;
      }
      if (ctl.signal.aborted) return;
      if (r.ok && isSafeBrowserUrl(body.url)) {
        window.open(body.url, "_blank", "noopener,noreferrer");
      } else {
        const reason = body.reason ?? apiError(body, "");
        setNote({
          text: t("workbench.outputs.adaptViewerFailed"),
          reason: typeof reason === "string" && reason ? reason : undefined,
        });
      }
    } catch {
      if (ctl.signal.aborted && !timedOut) return;
      setNote({
        text: timedOut
          ? t("workbench.outputs.openViewerTimeout")
          : t("workbench.outputs.adaptViewerFailed"),
      });
    } finally {
      clearTimeout(timer);
      if (inflight.current === ctl) {
        inflight.current = null;
        if (!ctl.signal.aborted || timedOut) setBusy(false);
      }
    }
  }

  return (
    <>
      <button
        type="button"
        className="nd-btn nd-btn--sm"
        data-testid="adapt-in-viewer"
        disabled={busy}
        title={t("workbench.outputs.adaptViewerTitle")}
        onClick={() => void adapt()}
      >
        <Wand2 size={12} strokeWidth={1.6} aria-hidden />
        {busy ? t("workbench.outputs.adaptViewerPending") : t("workbench.outputs.adaptViewer")}
      </button>
      {note && (
        <div className="nd-empty" data-testid="adapt-in-viewer-note">
          {note.text}
          {note.reason && (
            <div data-testid="adapt-in-viewer-reason">
              {t("workbench.outputs.openViewerReason", { reason: note.reason })}
            </div>
          )}
        </div>
      )}
    </>
  );
}

export function OpenInViewer({
  nodeId,
  recipeId,
  timeoutMs = VISUALIZE_TIMEOUT_MS,
}: {
  nodeId: string;
  recipeId?: string;
  timeoutMs?: number;
}) {
  const t = useT();
  const [busy, setBusy] = useState(false);
  const [canAdapt, setCanAdapt] = useState(false);
  const [note, setNote] = useState<{ text: string; reason?: string } | null>(null);
  const inflight = useRef<AbortController | null>(null);

  // A node change, or leaving the screen, drops the request in flight.
  useEffect(() => {
    setNote(null);
    setCanAdapt(false);
    setBusy(false);
    return () => {
      inflight.current?.abort();
      inflight.current = null;
    };
  }, [nodeId, recipeId]);

  async function open() {
    if (inflight.current) return; // one request at a time
    const ctl = new AbortController();
    inflight.current = ctl;
    let timedOut = false;
    const timer = setTimeout(() => {
      timedOut = true;
      ctl.abort();
    }, timeoutMs);
    setBusy(true);
    setNote(null);
    setCanAdapt(false);
    try {
      const r = await fetch("/api/visualize", {
        method: "POST",
        headers: { "content-type": "application/json" },
        body: JSON.stringify({ node_id: nodeId, ...(recipeId ? { recipe_id: recipeId } : {}) }),
        signal: ctl.signal,
      });
      let body: {
        url?: string;
        viewable?: boolean;
        can_adapt?: boolean;
        reason?: string;
        error?: string;
      } = {};
      try {
        body = (await r.json()) as typeof body;
      } catch (e) {
        if (ctl.signal.aborted) throw e;
      }
      if (ctl.signal.aborted) return;
      if (r.ok && isSafeBrowserUrl(body.url)) {
        window.open(body.url, "_blank", "noopener");
      } else {
        const reason = body.reason ?? apiError(body, "");
        setCanAdapt(Boolean(body.viewable === false && body.can_adapt));
        setNote({
          text: t("workbench.outputs.openViewerFailed"),
          reason: typeof reason === "string" && reason ? reason : undefined,
        });
      }
    } catch {
      if (ctl.signal.aborted && !timedOut) return; // superseded or unmounted
      setNote({
        text: timedOut
          ? t("workbench.outputs.openViewerTimeout")
          : t("workbench.outputs.openViewerUnavailable"),
      });
    } finally {
      clearTimeout(timer);
      if (inflight.current === ctl) {
        inflight.current = null;
        if (!ctl.signal.aborted || timedOut) setBusy(false);
      }
    }
  }

  return (
    <>
      <button
        type="button"
        className="nd-btn nd-btn--sm"
        data-testid="open-in-viewer"
        disabled={busy}
        title={t("workbench.outputs.openViewerTitle")}
        onClick={() => void open()}
      >
        <ExternalLink size={12} strokeWidth={1.6} aria-hidden />
        {busy ? t("workbench.outputs.openViewerPending") : t("workbench.outputs.openViewer")}
      </button>
      {note && (
        <div className="nd-empty" data-testid="open-in-viewer-note">
          {note.text}
          {note.reason && (
            <div data-testid="open-in-viewer-reason">
              {t("workbench.outputs.openViewerReason", { reason: note.reason })}
            </div>
          )}
          {canAdapt && (
            <div className="mt-1.5">
              <AdaptInViewer nodeId={nodeId} />
            </div>
          )}
        </div>
      )}
    </>
  );
}
