// Tool supply (P2-E E3): where each tool's program comes from, pointing a tool at the
// customer's own program, the license acknowledgement, and scanning the machine again.
// Backend: api/tools_meta.py (S13, P2-API).
//
// Every call has its own time limit and says which way it failed: a refusal carries
// the backend's reason, a call that got no answer is a timeout. Callers drop an answer
// that arrives after what it was asked about has changed.


import { JSON_HEADERS, failureReasons, toolsUrl, type RegistryTool } from "./registry";

export type SupplyKind = "ok" | "missing" | "broken" | "unverified" | "unconfirmed" | "disabled";

/** What a tool's supply is, in one word. Switched off wins; the backend's `state`
 *  decides the rest. An older backend has no `state`, and keeps the three answers it
 *  always gave: usable, unusable, cannot tell. */
export function supplyKind(
  t: Pick<RegistryTool, "enabled" | "available" | "verified" | "state" | "source">,
): SupplyKind {
  if (t.enabled === false || t.source === "disabled" || t.state === "disabled") return "disabled";
  switch (t.state) {
    case "ok":
    case "missing":
    case "broken":
    case "unverified":
    case "unconfirmed":
      return t.state;
  }
  if (t.available) return "ok";
  return t.verified === false ? "unverified" : "broken";
}

export type SupplySource = "bundled" | "installed" | "configured";

/** Where a working program comes from; null when the tool has none to name. */
export function supplySource(t: Pick<RegistryTool, "state" | "source">): SupplySource | null {
  if (t.state !== "ok") return null;
  return t.source === "bundled" || t.source === "installed" || t.source === "configured"
    ? t.source
    : null;
}

export class SupplyError extends Error {
  constructor(
    readonly kind: "refused" | "timeout" | "network",
    readonly reasons: string[] = [],
    readonly status: number | null = null,
  ) {
    super(`${kind}: ${reasons.join("; ")}`);
  }
}

const READ_MS = 10_000;
const WRITE_MS = 15_000;
const DETECT_MS = 20_000;

async function call<T>(method: string, url: string, body: unknown, ms: number): Promise<T> {
  const ctl = new AbortController();
  const timer = setTimeout(() => ctl.abort(), ms);
  try {
    const r = await fetch(url, {
      method,
      cache: "no-store",
      signal: ctl.signal,
      ...(body === undefined ? {} : { headers: JSON_HEADERS, body: JSON.stringify(body) }),
    });
    if (!r.ok) throw new SupplyError("refused", await failureReasons(r), r.status);
    return (await r.json().catch(() => ({}))) as T;
  } catch (e) {
    if (e instanceof SupplyError) throw e;
    if (ctl.signal.aborted || (e instanceof DOMException && e.name === "AbortError")) {
      throw new SupplyError("timeout");
    }
    throw new SupplyError("network");
  } finally {
    clearTimeout(timer);
  }
}

const toolUrl = (name: string, tail: string, threadId: string | null) =>
  toolsUrl(`/${encodeURIComponent(name)}/${tail}`, threadId);

export type SupplyAnswer = {
  name: string;
  rev: string;
  warnings?: string[];
  source?: string | null;
  reason?: string | null;
  path?: string | null;
  version?: string | null;
};

export const setToolPath = (name: string, path: string, threadId: string | null) =>
  call<SupplyAnswer>("PUT", toolUrl(name, "path", threadId), { path }, WRITE_MS);

export const clearToolPath = (name: string, threadId: string | null) =>
  call<SupplyAnswer>("DELETE", toolUrl(name, "path", threadId), undefined, WRITE_MS);

export const setToolLicense = (
  name: string, confirmed: boolean, expires: string | null, threadId: string | null,
) =>
  call<SupplyAnswer>(
    "PUT", toolUrl(name, "license", threadId),
    { confirmed, ...(expires ? { expires } : {}) }, WRITE_MS,
  );

export type RedetectAnswer = {
  rev: string;
  complete: boolean;
  seconds: number;
  found: number;
  warnings: string[];
};

export const redetectTools = () =>
  call<RedetectAnswer>("POST", toolsUrl("/redetect", null), {}, DETECT_MS);

export type DetectOnly = {
  tool: string;
  label: string;
  path: string;
  version: string | null;
  reason: string;
};

export type SupplyState = {
  complete: boolean;
  /** The scan stopped with an error: it will not finish by itself (absent on older backends). */
  failed?: boolean;
  detected: boolean;
  detect_only: DetectOnly[];
  platform?: "linux" | "windows" | "darwin";
  sandbox_profile?: "sandbox" | "desktop";
};

/** The machine scan's state; null when the backend has no such endpoint (older one). */
export async function fetchSupplyState(): Promise<SupplyState | null> {
  try {
    return await call<SupplyState>("GET", toolsUrl("/supply/state", null), undefined, READ_MS);
  } catch (e) {
    if (e instanceof SupplyError && e.status === 404) return null;
    throw e;
  }
}

