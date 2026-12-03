/**
 * What one window shows of the workbench (P5-W2, design 2.3/2.3a): its active graph and the steps
 * selected in each graph. None of it is written into the shared document any more: a window that
 * switches tabs or selects a step changes nothing another window (or the agent) reads from it.
 *
 * Where it lives: the URL (`?graphTab=`, a link into a given graph) wins at start; then this
 * window's sessionStorage, per thread. A URL value is followed once: after the user switches away,
 * the same URL on a reload no longer overrides the switch.
 *
 * The chat submit path reads `currentHint(threadId)` and sends it with the user's message
 * (`additional_kwargs.window_hint`, schema chat-message-window-hint.json), so the agent acts on
 * the graph of the window the message came from.
 */
import type { GraphPanel } from "@/lib/graph-doc";

export const VIEW_URL_PARAM = "graphTab";
export const HINT_KEY = "window_hint";

export type WorkbenchHint = { panel: GraphPanel; tab_id: string; selection: string[] };
export type WindowView = { active: string | null; selection: Record<string, string[]> };

const storageKey = (threadId: string) => `wb.view.${threadId}`;

type Stored = { active?: unknown; url?: unknown; sel?: unknown };

function readStored(threadId: string): Stored {
  try {
    const raw = window.sessionStorage.getItem(storageKey(threadId));
    const v = raw ? (JSON.parse(raw) as unknown) : null;
    return v && typeof v === "object" && !Array.isArray(v) ? (v as Stored) : {};
  } catch {
    return {};
  }
}

function urlTab(): string | null {
  try {
    return new URLSearchParams(window.location.search).get(VIEW_URL_PARAM) || null;
  } catch {
    return null;
  }
}

/** This window's view of a thread, as it was left (URL first, then sessionStorage). */
export function loadView(threadId: string): WindowView {
  const st = readStored(threadId);
  const fromUrl = urlTab();
  const active = fromUrl && fromUrl !== st.url ? fromUrl : typeof st.active === "string" ? st.active : null;
  const selection: Record<string, string[]> = {};
  if (st.sel && typeof st.sel === "object" && !Array.isArray(st.sel)) {
    for (const [k, v] of Object.entries(st.sel as Record<string, unknown>)) {
      if (Array.isArray(v)) selection[k] = v.filter((x): x is string => typeof x === "string");
    }
  }
  return { active, selection };
}

export function saveView(threadId: string, view: WindowView): void {
  try {
    window.sessionStorage.setItem(
      storageKey(threadId),
      JSON.stringify({ active: view.active, url: urlTab(), sel: view.selection }),
    );
  } catch {
    /* sessionStorage unavailable: the view lasts as long as the page */
  }
}

// The hint each thread's workbench last published in this window (module state: one per page).
const hints = new Map<string, WorkbenchHint>();

export function publishHint(threadId: string, hint: WorkbenchHint | null): void {
  if (hint) hints.set(threadId, hint);
  else hints.delete(threadId);
}

export function currentHint(threadId: string | null | undefined): WorkbenchHint | null {
  if (!threadId) return null;
  const h = hints.get(threadId);
  return h ? { ...h, selection: [...h.selection] } : null;
}

/** `message` with this window's workbench view for `threadId` attached, when it shows one. */
export function withWorkbenchHint<M extends object & { additional_kwargs?: Record<string, unknown> }>(
  message: M,
  threadId: string | null | undefined,
): M & { additional_kwargs?: Record<string, unknown> } {
  const hint = currentHint(threadId);
  if (!hint) return message;
  return { ...message, additional_kwargs: { ...(message.additional_kwargs ?? {}), [HINT_KEY]: hint } };
}
