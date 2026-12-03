// DiagnosticsSection — export a node's diagnostics bundle (design §6.5).
//
// POST with no body (the route refuses one) → blob → saved under the file name
// the server chose. A failure shows what the server said, not a paraphrase.
"use client";

import React, { useEffect, useRef, useState } from "react";

import { useNodeDetailT } from "@/i18n/node-detail";
import { resolveBrowserApiBase } from "@/lib/backend-url";

const EXPORT_TIMEOUT_MS = 120_000;

/** The file name from `filename*=UTF-8''…` or `filename="…"`; null if absent. */
function fileNameOf(header: string | null): string | null {
  if (!header) return null;
  const star = /filename\*\s*=\s*UTF-8''([^;]+)/i.exec(header);
  if (star) {
    try {
      return decodeURIComponent(star[1].trim());
    } catch {
      return star[1].trim();
    }
  }
  const plain = /filename\s*=\s*"?([^";]+)"?/i.exec(header);
  return plain ? plain[1].trim() : null;
}

/** The server's own wording: `detail` as text, or `detail.message`. */
async function serverMessage(response: Response): Promise<string | null> {
  try {
    const body = (await response.json()) as { detail?: unknown };
    const detail = body?.detail;
    if (typeof detail === "string" && detail) return detail;
    const message = (detail as { message?: unknown } | undefined)?.message;
    if (typeof message === "string" && message) return message;
  } catch {
    /* not JSON */
  }
  return null;
}

export function DiagnosticsSection({ nodeId }: { nodeId: string | null }) {
  const nd = useNodeDetailT();
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [done, setDone] = useState(false);
  // The node an in-flight export belongs to; a result for another node is dropped.
  const current = useRef(nodeId);
  const inFlight = useRef(false);
  current.current = nodeId;

  useEffect(() => {
    setError(null);
    setDone(false);
  }, [nodeId]);

  const run = async () => {
    if (!nodeId || inFlight.current) return;
    inFlight.current = true;
    const issuedFor = nodeId;
    const controller = new AbortController();
    const timer = setTimeout(() => controller.abort(), EXPORT_TIMEOUT_MS);
    setBusy(true);
    setError(null);
    setDone(false);
    try {
      const base = resolveBrowserApiBase() || "/api";
      const response = await fetch(`${base}/nodes/${encodeURIComponent(nodeId)}/diagnostics`, {
        method: "POST",
        cache: "no-store",
        signal: controller.signal,
      });
      if (!response.ok) {
        const message = (await serverMessage(response)) ?? nd("nd.diag.failed", { status: response.status });
        if (current.current === issuedFor) setError(message);
        return;
      }
      const blob = await response.blob();
      if (current.current !== issuedFor) return;
      const name = fileNameOf(response.headers.get("Content-Disposition")) ?? "diagnostics.zip";
      const href = URL.createObjectURL(blob);
      const link = document.createElement("a");
      link.href = href;
      link.download = name;
      document.body.appendChild(link);
      link.click();
      link.remove();
      URL.revokeObjectURL(href);
      setDone(true);
    } catch {
      if (current.current === issuedFor) setError(nd("nd.diag.failed", { status: "—" }));
    } finally {
      clearTimeout(timer);
      inFlight.current = false;
      setBusy(false);
    }
  };

  return (
    <section className="nd-sec" data-testid="diag-section">
      <h4 className="nd-sec__title">{nd("nd.diag.title")}</h4>
      <button
        type="button"
        className="nd-btn nd-btn--sm"
        data-testid="diag-export"
        disabled={!nodeId || busy}
        onClick={() => void run()}
      >
        {nd("nd.diag.export")}
      </button>
      {busy && <span data-testid="diag-busy" role="status"> {nd("nd.diag.busy")}</span>}
      {error && <div role="alert" data-testid="diag-error">{error}</div>}
      {done && <div role="status" data-testid="diag-notice">{nd("nd.diag.notice")}</div>}
    </section>
  );
}
