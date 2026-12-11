// Installed programs and their confirmations (desktop design §5, §5.1):
// `GET /api/tool-trust/programs` lists what the backend found on this machine
// (read-only — nothing is run) and every confirmation record; confirm / revoke
// are the only way a record is written, and only this page calls them.

import { resolveBrowserApiBase } from "@/lib/backend-url";

/** `bundled` never appears here: the page is about programs the user installed. */
export type ProgramState = "confirmed" | "stale" | "revoked" | "unconfirmed" | "missing";

export type ProgramCandidate = {
  tool: string;
  label: string;
  path: string;
  found_by: "registry" | "app_paths" | "path" | "common_dir" | "install_dir";
  version: string | null;
  version_source: "registry" | "file_resource" | "file_name" | null;
  state: ProgramState;
};

export type TrustRecord = {
  path: string;
  sha256: string;
  size: number;
  mtime_ns: number;
  confirmed_at: string;
  label: string | null;
  revoked_at: string | null;
  state: ProgramState;
};

export type RuntimePlatform = "linux" | "windows" | "darwin";
export type SandboxProfile = "sandbox" | "desktop";

export type ProgramsResponse = {
  candidates: ProgramCandidate[];
  records: TrustRecord[];
  platform?: RuntimePlatform;
  sandbox_profile?: SandboxProfile;
};

// Same addressing as the tool registry client: straight to the backend when
// `resolveBrowserApiBase()` names one, else through the Next proxy, which
// strips one `/api`.
function url(path: string): string {
  const base = resolveBrowserApiBase() || "/api";
  return `${base}/api/tool-trust${path}`;
}

async function send<T>(path: string, init?: RequestInit): Promise<T> {
  const res = await fetch(url(path), { cache: "no-store", ...init });
  if (!res.ok) {
    let detail = `HTTP ${res.status}`;
    try {
      const body = (await res.json()) as { detail?: unknown };
      if (typeof body.detail === "string") detail = body.detail;
    } catch {
      /* keep the status line */
    }
    throw new Error(detail);
  }
  return (await res.json()) as T;
}

export function fetchPrograms(): Promise<ProgramsResponse> {
  return send<ProgramsResponse>("/programs");
}

export function confirmProgram(path: string, label?: string): Promise<{ record: TrustRecord }> {
  return send("/programs/confirm", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ path, label }),
  });
}

export function revokeProgram(path: string): Promise<{ record: TrustRecord }> {
  return send("/programs/revoke", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ path }),
  });
}
