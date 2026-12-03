// REST client and pure helpers for the project's sample manifests (P3-D1).
// Every call has a total time limit; callers tag their own requests with a
// generation and drop an answer that arrives after the target changed.

export type SampleRow = {
  sample_key: string;
  file: string;
  experiment?: string | null;
  condition?: string | null;
  bio_rep?: string | null;
  tech_rep?: string | null;
  fraction?: string | null;
  plex?: string | null;
  data_type?: string | null;
};

export type ManifestStatus = "proposed" | "confirmed" | "discarded";

export type ManifestVersion = {
  manifest_id: string;
  name: string;
  project_path: string;
  version: number;
  status: ManifestStatus;
  origin: "user" | "agent" | "import";
  rows: SampleRow[] | null;
  corrupt: boolean;
  content_hash: string;
  created_at: string;
  confirmed_at?: string | null;
};

export type ManifestSummary = {
  manifest_id: string;
  name: string;
  latest_confirmed_version: number | null;
  latest: { version: number; status: ManifestStatus; n_rows: number | null } | null;
};

/** What a graph tab stores: a pinned version and the samples switched off. */
export type TabSamples = {
  manifest_id: string;
  version: number;
  excluded: string[];
};

export type RowProblem = { code: string; row: number | null; field: string | null; message: string };

export type ImportPreview = {
  format: string;
  rows: SampleRow[];
  errors: RowProblem[];
  valid: boolean;
  content_hash: string | null;
};

export type ApiFailure = { ok: false; status: number; code: string; message: string; errors: RowProblem[] };
export type ApiResult<T> = { ok: true; data: T } | ApiFailure;

export const REQUEST_TIMEOUT_MS = 15000;

async function call<T>(path: string, init?: RequestInit): Promise<ApiResult<T>> {
  const ctl = new AbortController();
  const timer = setTimeout(() => ctl.abort(), REQUEST_TIMEOUT_MS);
  try {
    const r = await fetch(path, { ...init, signal: ctl.signal, cache: "no-store" });
    const text = await r.text();
    let body: Record<string, unknown> = {};
    try {
      body = text ? (JSON.parse(text) as Record<string, unknown>) : {};
    } catch {
      body = {};
    }
    if (!r.ok) {
      return {
        ok: false,
        status: r.status,
        code: typeof body.code === "string" ? body.code : "HTTP",
        message: typeof body.detail === "string" ? body.detail : r.statusText,
        errors: Array.isArray(body.errors) ? (body.errors as RowProblem[]) : [],
      };
    }
    return { ok: true, data: (text ? body : {}) as T };
  } catch (e) {
    const timedOut = e instanceof DOMException && e.name === "AbortError";
    return {
      ok: false,
      status: 0,
      code: timedOut ? "TIMEOUT" : "NETWORK",
      message: e instanceof Error ? e.message : String(e),
      errors: [],
    };
  } finally {
    clearTimeout(timer);
  }
}

const json = (body: unknown): RequestInit => ({
  method: "POST",
  headers: { "content-type": "application/json" },
  body: JSON.stringify(body),
});

const base = (id: string) => `/api/sample-manifests/${encodeURIComponent(id)}`;

export const listManifests = (project: string) =>
  call<{ manifests: ManifestSummary[] }>(`/api/sample-manifests?project=${encodeURIComponent(project)}`);

export const getVersion = (id: string, version: number) =>
  call<ManifestVersion>(`${base(id)}/versions/${version}`);

export const decideVersion = (id: string, version: number, to: "confirm" | "discard", threadId: string | null) =>
  call<{ status: ManifestStatus }>(`${base(id)}/versions/${version}/${to}`, json({ thread_id: threadId, actor: "ui" }));

export type ImportRequest = {
  project: string;
  text?: string;
  content_b64?: string;
  commit: boolean;
  name?: string;
  manifest_id?: string;
  base_version?: number;
  thread_id?: string | null;
};

export const importManifest = (req: ImportRequest) =>
  call<ImportPreview & { manifest_id?: string; version?: number }>(
    "/api/sample-manifests/import",
    json({ ...req, actor: "ui" }),
  );

export type ExportFormat = "samples.tsv" | "fragpipe";

export const exportVersion = async (id: string, version: number, format: ExportFormat): Promise<ApiResult<string>> => {
  const ctl = new AbortController();
  const timer = setTimeout(() => ctl.abort(), REQUEST_TIMEOUT_MS);
  try {
    const r = await fetch(`${base(id)}/versions/${version}/export?format=${encodeURIComponent(format)}`, {
      signal: ctl.signal,
      cache: "no-store",
    });
    const text = await r.text();
    if (!r.ok) return { ok: false, status: r.status, code: "HTTP", message: r.statusText, errors: [] };
    return { ok: true, data: text };
  } catch (e) {
    return { ok: false, status: 0, code: "NETWORK", message: e instanceof Error ? e.message : String(e), errors: [] };
  } finally {
    clearTimeout(timer);
  }
};

// ── pure helpers ────────────────────────────────────────────────────────────

const ABSOLUTE = /^([\\/]|[A-Za-z]:[\\/])/;

/** A row's file as an absolute path: rows inside the project are stored relative to it. */
export function absoluteFile(file: string, projectPath: string): string {
  if (ABSOLUTE.test(file)) return file;
  const sep = projectPath.includes("\\") && !projectPath.includes("/") ? "\\" : "/";
  return `${projectPath.replace(/[\\/]+$/, "")}${sep}${file}`;
}

/** The rows a tab runs: every row of the version except the excluded keys. */
export function enabledRows(rows: readonly SampleRow[], excluded: readonly string[]): SampleRow[] {
  const off = new Set(excluded);
  return rows.filter((r) => !off.has(r.sample_key));
}

/** The reference with one sample switched on or off; keys stay in the version's row order. */
export function toggleExcluded(ref: TabSamples, rows: readonly SampleRow[], key: string): TabSamples {
  const off = new Set(ref.excluded);
  if (off.has(key)) off.delete(key);
  else off.add(key);
  return { ...ref, excluded: rows.map((r) => r.sample_key).filter((k) => off.has(k)) };
}

/** A tab's `samples` field when it is well-formed, else null (the backend rules on bad ones). */
export function readRef(value: unknown): TabSamples | null {
  if (!value || typeof value !== "object") return null;
  const v = value as Record<string, unknown>;
  if (typeof v.manifest_id !== "string" || !v.manifest_id) return null;
  if (typeof v.version !== "number" || !Number.isInteger(v.version) || v.version < 1) return null;
  const ex = Array.isArray(v.excluded) ? v.excluded.filter((x): x is string => typeof x === "string") : [];
  return { manifest_id: v.manifest_id, version: v.version, excluded: ex };
}

export function toBase64(bytes: Uint8Array): string {
  let s = "";
  for (let i = 0; i < bytes.length; i += 0x8000) s += String.fromCharCode(...bytes.subarray(i, i + 0x8000));
  return btoa(s);
}
