/**
 * Draft DAG REST client (dual_panel_design §3.3).
 *
 * Wraps /api/dag-snapshots (Next.js proxy → FastAPI). Frontend writes here
 * directly on every drag/drop so the LangGraph state stays off the hot path;
 * agent-side writes flow through LangGraph state + update_draft_dag tool.
 */
import type { DraftDag } from "@/providers/Stream";

export type Panel = "top-down" | "bottom-up";

export async function fetchSnapshot(
  threadId: string,
  panel: Panel,
): Promise<DraftDag | null> {
  const r = await fetch(
    `/api/dag-snapshots?thread_id=${encodeURIComponent(threadId)}&panel=${panel}`,
    { cache: "no-store" },
  );
  if (!r.ok) return null;
  const body = (await r.json()) as { snapshot: DraftDag | null };
  return body.snapshot ?? null;
}

export async function saveSnapshot(
  threadId: string,
  panel: Panel,
  dag: Omit<DraftDag, "panel" | "updated_at">,
  source: "user" | "agent" = "user",
): Promise<{ ok: boolean; updated_at?: string }> {
  const r = await fetch("/api/dag-snapshots", {
    method: "POST",
    headers: { "content-type": "application/json" },
    body: JSON.stringify({
      thread_id: threadId,
      panel,
      steps: dag.steps ?? [],
      edges: dag.edges ?? [],
      selection: dag.selection ?? [],
      source,
    }),
  });
  if (!r.ok) return { ok: false };
  return (await r.json()) as { ok: boolean; updated_at?: string };
}

export async function deleteSnapshot(
  threadId: string,
  panel: Panel,
): Promise<boolean> {
  const r = await fetch(
    `/api/dag-snapshots?thread_id=${encodeURIComponent(threadId)}&panel=${panel}`,
    { method: "DELETE" },
  );
  if (!r.ok) return false;
  const body = (await r.json()) as { ok: boolean; deleted: boolean };
  return body.deleted ?? false;
}
