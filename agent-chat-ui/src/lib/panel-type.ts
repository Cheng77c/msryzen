/**
 * Canonical panel type mapping (OQ-2 of dual_panel_design_2026-05-17.md).
 *
 * Reads thread.metadata.panel_type; falls back to "top-down" for old
 * threads / undefined.
 */

export type PanelType = "top-down" | "bottom-up";

const VALID: ReadonlySet<string> = new Set(["top-down", "bottom-up"]);
const DEFAULT_PANEL: PanelType = "top-down";

export function normalizePanelType(value: unknown): PanelType {
  if (typeof value === "string" && VALID.has(value)) {
    return value as PanelType;
  }
  return DEFAULT_PANEL;
}

export function getPanelTypeFromThreadMetadata(
  metadata: Record<string, unknown> | null | undefined,
): PanelType {
  if (!metadata) return DEFAULT_PANEL;
  return normalizePanelType(metadata.panel_type);
}

export function defaultPanelType(): PanelType {
  return DEFAULT_PANEL;
}

/** Fetch panel_type for a thread (OQ-2 backend, not localStorage). */
export async function fetchPanelType(
  threadId: string,
): Promise<PanelType> {
  try {
    const r = await fetch(`/api/threads/${encodeURIComponent(threadId)}`, {
      cache: "no-store",
    });
    if (!r.ok) return DEFAULT_PANEL;
    const body = (await r.json()) as { panel_type?: string };
    return normalizePanelType(body.panel_type);
  } catch {
    return DEFAULT_PANEL;
  }
}

/** Persist panel_type to the backend (PATCH /api/threads/:id). */
export async function savePanelType(
  threadId: string,
  panelType: PanelType,
): Promise<boolean> {
  try {
    const r = await fetch(`/api/threads/${encodeURIComponent(threadId)}`, {
      method: "PATCH",
      headers: { "content-type": "application/json" },
      body: JSON.stringify({ panel_type: panelType }),
    });
    return r.ok;
  } catch {
    return false;
  }
}
