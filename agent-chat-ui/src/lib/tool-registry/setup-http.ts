// Shared HTTP JSON client and structured error parsing for /api/tools setup endpoints.

import { JSON_HEADERS, toolsUrl } from "./registry";

export const READ_MS = 10_000;
export const WRITE_MS = 15_000;
export const SCAN_MS = 20_000;
export const BATCH_CODE_MS = 30_000;

export type ToolSetupErrorInit = {
  status?: number | null;
  errorCode?: string | null;
  message?: string;
  nextStep?: string | null;
  officialUrl?: string | null;
  licenseUrl?: string | null;
  missingVendorLicenses?: string[];
  missingAgreements?: string[];
};

export class ToolSetupError extends Error {
  readonly kind: "refused" | "timeout" | "network";
  readonly status: number | null;
  readonly errorCode: string | null;
  readonly nextStep: string | null;
  readonly officialUrl: string | null;
  readonly licenseUrl: string | null;
  readonly missingVendorLicenses: string[];
  readonly missingAgreements: string[];

  constructor(kind: "refused" | "timeout" | "network", init: ToolSetupErrorInit = {}) {
    super(init.message || kind);
    this.name = "ToolSetupError";
    this.kind = kind;
    this.status = init.status ?? null;
    this.errorCode = init.errorCode ?? null;
    this.nextStep = init.nextStep ?? null;
    this.officialUrl = init.officialUrl ?? null;
    this.licenseUrl = init.licenseUrl ?? null;
    this.missingVendorLicenses = init.missingVendorLicenses ?? [];
    this.missingAgreements = init.missingAgreements ?? [];
  }
}

type RawErrorPayload = {
  error_code?: unknown;
  message?: unknown;
  detail?: unknown;
  next_step?: unknown;
  official_url?: unknown;
  license_url?: unknown;
  missing_vendor_licenses?: unknown;
  missing_agreements?: unknown;
};

const asOptionalString = (v: unknown): string | null =>
  typeof v === "string" && v.trim().length > 0 ? v : null;

const asStringArray = (v: unknown): string[] =>
  Array.isArray(v) ? v.filter((item): item is string => typeof item === "string") : [];

async function parseRefusedError(r: Response): Promise<ToolSetupError> {
  const raw = (await r.json().catch(() => null)) as RawErrorPayload | null;
  const detailObj =
    raw?.detail && typeof raw.detail === "object" && !Array.isArray(raw.detail)
      ? (raw.detail as RawErrorPayload)
      : raw;
  const fallbackMsg = asOptionalString(raw?.detail) ?? `HTTP ${r.status}`;
  return new ToolSetupError("refused", {
    status: r.status,
    errorCode: asOptionalString(detailObj?.error_code),
    message: asOptionalString(detailObj?.message) ?? fallbackMsg,
    nextStep: asOptionalString(detailObj?.next_step),
    officialUrl: asOptionalString(detailObj?.official_url),
    licenseUrl: asOptionalString(detailObj?.license_url),
    missingVendorLicenses: asStringArray(detailObj?.missing_vendor_licenses),
    missingAgreements: asStringArray(detailObj?.missing_agreements),
  });
}

export type RequestOptions = {
  body?: unknown;
  timeoutMs: number;
  signal?: AbortSignal;
};

export async function requestJson<T>(method: string, path: string, opts: RequestOptions): Promise<T> {
  const { body, timeoutMs, signal } = opts;
  if (signal?.aborted) throw new DOMException("Aborted", "AbortError");
  const ctl = new AbortController();
  let timedOut = false;
  const timer = setTimeout(() => {
    timedOut = true;
    ctl.abort();
  }, timeoutMs);
  const onExternalAbort = () => ctl.abort();
  signal?.addEventListener("abort", onExternalAbort, { once: true });
  try {
    const res = await fetch(toolsUrl(path, null), {
      method,
      cache: "no-store",
      signal: ctl.signal,
      ...(body === undefined ? {} : { headers: JSON_HEADERS, body: JSON.stringify(body) }),
    });
    if (!res.ok) throw await parseRefusedError(res);
    return (await res.json().catch(() => ({}))) as T;
  } catch (err) {
    if (err instanceof ToolSetupError) throw err;
    if (signal?.aborted) throw new DOMException("Aborted", "AbortError");
    if (timedOut || ctl.signal.aborted || (err instanceof DOMException && err.name === "AbortError")) {
      throw new ToolSetupError("timeout");
    }
    throw new ToolSetupError("network");
  } finally {
    clearTimeout(timer);
    signal?.removeEventListener("abort", onExternalAbort);
  }
}
