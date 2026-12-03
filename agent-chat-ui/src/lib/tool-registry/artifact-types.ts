// The artifact type table as the browser sees it (design §7):
//   `GET /api/artifact-types` → {types: [{id, parent, extensions, description}]}
//
// Same addressing as the tool registry next door: straight to the backend when
// `resolveBrowserApiBase()` names one, else through the Next catch-all proxy —
// which strips one `/api`, hence `/api/api/artifact-types`.
//
// An empty table always means "unavailable" (request failed or still in
// flight), and every reader treats that as "fall back to the old rules".

import { resolveBrowserApiBase } from "@/lib/backend-url";

export type ArtifactType = {
  id: string;
  parent: string | null;
  extensions: string[];
  description: string;
};

export type ArtifactTypeTable = Record<string, ArtifactType>;

let cache: ArtifactTypeTable | null = null;
let inflight: Promise<ArtifactTypeTable> | null = null;

/** The type table, fetched once per page load. Failures are not cached, so a
 *  later call retries; they resolve to an empty table rather than throwing. */
export function loadArtifactTypes(): Promise<ArtifactTypeTable> {
  if (cache) return Promise.resolve(cache);
  if (inflight) return inflight;
  const p = (async (): Promise<ArtifactTypeTable> => {
    const base = resolveBrowserApiBase() || "/api";
    try {
      const r = await fetch(`${base}/api/artifact-types`, { cache: "no-store" });
      if (!r.ok) return {};
      const body = (await r.json()) as { types?: ArtifactType[] };
      const table: ArtifactTypeTable = {};
      for (const t of body.types ?? []) table[t.id] = t;
      cache = table;
      return table;
    } catch {
      return {};
    } finally {
      inflight = null;
    }
  })();
  inflight = p;
  return p;
}

/** Whether an artifact of type `have` can fill a slot asking for `want`.
 *  One level of refinement, exactly as `service/artifact_types.py::satisfies`:
 *  `a.b` satisfies `a`, never the reverse. */
export function satisfies(have: string, want: string): boolean {
  return have === want || have.startsWith(want + ".");
}

/** Test helper: forget the cached table. */
export function resetArtifactTypes(): void {
  cache = null;
  inflight = null;
}
