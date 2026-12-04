// Typed client and pure helpers for /api/tools setup endpoints (catalog, async
// module installation, restricted tool acquisition, local directory scanning,
// background tasks, local academic profile, and first-run wizard state).

import { READ_MS, SCAN_MS, ToolSetupError, WRITE_MS, requestJson } from "./setup-http";

export { ToolSetupError, type ToolSetupErrorInit } from "./setup-http";

export type VendorLicenseNotice = {
  summary: string;
  copyright: string;
};

export type CatalogModuleTool = {
  name: string;
  version: string;
  license: string;
};

export type DiscoveryStatus = "idle" | "scanning" | "ready";

export type DiscoveredRuntime = {
  id: string;
  ready: boolean;
  path: string | null;
  version: string | null;
  source: "managed" | "system" | null;
};

export type DiscoveredOpenTool = {
  tool: string;
  path: string;
  version: string | null;
  source: string;
};

export type DiscoveredRestrictedCandidate = {
  tool: string;
  path: string;
  version: string;
  sha256?: string;
  sha256_matched: boolean;
  already_installed: boolean;
};

export type ToolsDiscoverySnapshot = {
  status: DiscoveryStatus;
  default_dirs: string[];
  custom_dirs: string[];
  runtimes: DiscoveredRuntime[];
  open_tools: DiscoveredOpenTool[];
  restricted_candidates: DiscoveredRestrictedCandidate[];
};

export type CatalogModuleSpec = {
  name: string;
  version: string;
  digest: string;
  size_bytes: number;
  depends: string[];
  default: boolean;
  installed: boolean;
  satisfied_by_host?: boolean;
  host_tools_found?: string[];
  missing_tools?: string[];
  vendor_licenses: string[];
  vendor_license_notices: Record<string, VendorLicenseNotice>;
  tools: CatalogModuleTool[];
};

export type RestrictedAgreementSpec = {
  id: string;
  field: string;
  value: string;
  label: string;
  url: string;
};

export type RestrictedAcquireStrategy =
  | "nesvilab_upgrader"
  | "direct_license"
  | "url_or_import"
  | "import";

export type RestrictedToolCatalogSpec = {
  name: string;
  version: string;
  acquire: RestrictedAcquireStrategy;
  requires: string[];
  bound_tools?: string[];
  license_url: string;
  official_url: string;
  download_url: string | null;
  register_url: string | null;
  endpoint: string | null;
  agreements: RestrictedAgreementSpec[];
  allowed_download_hosts: string[];
  installed: boolean;
  installed_version: string | null;
  binary_path: string | null;
  linked: boolean;
  host_matched_path?: string | null;
  host_mismatch_path?: string | null;
  host_usable?: boolean;
};

export type SetupScenarioSpec = {
  id: string;
  modules: string[];
  restricted: string[];
  estimated_bytes: number;
  required_tools?: string[];
  satisfied_tools?: string[];
  missing_tools?: string[];
  missing_modules?: string[];
};

export type CatalogScenarioSpec = SetupScenarioSpec;

export type ToolsCatalog = {
  managed_install_available: boolean;
  product_version: string | null;
  wizard_completed: boolean;
  discovery?: ToolsDiscoverySnapshot;
  scenarios: SetupScenarioSpec[];
  modules: CatalogModuleSpec[];
  restricted: RestrictedToolCatalogSpec[];
};

export type AcademicProfile = {
  first_name: string;
  last_name: string;
  email: string;
  institution: string;
};

export type ModuleInstallRequest = {
  modules: string[];
  accepted_vendor_licenses?: string[];
  mirror?: string | null;
  offline?: string | null;
};

export type RestrictedAcquireMode =
  | "direct_license"
  | "nesvilab_upgrader"
  | "url"
  | "local_path";

export type RestrictedAcquireRequest = {
  mode: RestrictedAcquireMode;
  action?: "request_code" | "download";
  accepted_licenses?: boolean;
  accepted_agreements?: string[];
  accepted_vendor_licenses?: string[];
  profile?: AcademicProfile | null;
  verification_code?: string | null;
  url?: string | null;
  path?: string | null;
  link?: boolean;
  save_profile?: boolean;
  mirror?: string | null;
  offline?: string | null;
};

export type RequestCodeResponse = {
  ok: true;
  email_sent: true;
  tool: string;
  email: string;
  message: string;
};

export type ScanDirRequest = {
  path?: string | null;
  max_depth?: number;
  max_entries?: number;
};

export type ScanCandidate = {
  tool: string;
  version: string;
  path: string;
  sha256?: string;
  sha256_matched: boolean;
  already_installed: boolean;
};

export type ScanDirResponse = {
  root: string | null;
  roots?: string[];
  candidates: ScanCandidate[];
  scanned_entries: number;
  truncated: boolean;
  timed_out: boolean;
};

export type ScanDirsResponse = {
  default_dirs: string[];
  custom_dirs: string[];
};

export type AddScanDirResponse = ScanDirsResponse & {
  scan: ScanDirResponse;
};

export type RefreshDiscoveryResponse = {
  status: DiscoveryStatus;
};

export type ToolTaskKind = "module_install" | "restricted_acquire";
export type ToolTaskStatus = "queued" | "running" | "completed" | "failed" | "cancelled";
export type ToolTaskStage =
  | "queued"
  | "downloading"
  | "verifying"
  | "extracting"
  | "installing_runtime"
  | "reloading"
  | "done"
  | "error"
  | "cancelled";

export type ToolTaskSnapshot = {
  task_id: string;
  kind: ToolTaskKind;
  targets: string[];
  status: ToolTaskStatus;
  stage: ToolTaskStage;
  downloaded_bytes: number;
  total_bytes: number | null;
  message: string;
  error_code: string | null;
  next_step: string | null;
  official_url: string | null;
  license_url: string | null;
  result: Record<string, unknown> | null;
  created_at: string;
  updated_at: string;
  finished_at: string | null;
};

export type SetupStateResponse = {
  wizard_completed: boolean;
};

export async function fetchToolsCatalog(): Promise<ToolsCatalog | null> {
  try {
    const raw = await requestJson<Partial<ToolsCatalog>>("GET", "/catalog", { timeoutMs: READ_MS });
    if (
      typeof raw?.managed_install_available !== "boolean" ||
      !Array.isArray(raw.modules) ||
      !Array.isArray(raw.restricted) ||
      !Array.isArray(raw.scenarios)
    ) {
      return null;
    }
    return raw as ToolsCatalog;
  } catch (err) {
    if (err instanceof ToolSetupError && err.status === 404) return null;
    throw err;
  }
}

export const installToolModules = (req: ModuleInstallRequest): Promise<ToolTaskSnapshot> =>
  requestJson<ToolTaskSnapshot>("POST", "/modules/install", { body: req, timeoutMs: WRITE_MS });

export const acquireRestrictedTool = (
  name: string,
  req: RestrictedAcquireRequest,
): Promise<ToolTaskSnapshot | RequestCodeResponse> =>
  requestJson<ToolTaskSnapshot | RequestCodeResponse>(
    "POST",
    `/restricted/${encodeURIComponent(name)}/acquire`,
    { body: req, timeoutMs: WRITE_MS },
  );

export const scanToolsDirectory = (req: ScanDirRequest): Promise<ScanDirResponse> =>
  requestJson<ScanDirResponse>("POST", "/scan-dir", { body: req, timeoutMs: SCAN_MS });

export async function fetchScanDirs(): Promise<ScanDirsResponse | null> {
  try {
    const data = await requestJson<Partial<ScanDirsResponse>>("GET", "/scan-dirs", {
      timeoutMs: READ_MS,
    });
    if (!Array.isArray(data.default_dirs) || !Array.isArray(data.custom_dirs)) return null;
    return { default_dirs: data.default_dirs, custom_dirs: data.custom_dirs };
  } catch (err) {
    if (err instanceof ToolSetupError && err.status === 404) return null;
    throw err;
  }
}

export const addCustomScanDir = (path: string): Promise<AddScanDirResponse> =>
  requestJson<AddScanDirResponse>("POST", "/scan-dirs", { body: { path }, timeoutMs: SCAN_MS });

export const removeCustomScanDir = (path: string): Promise<ScanDirsResponse> =>
  requestJson<ScanDirsResponse>("DELETE", `/scan-dirs?path=${encodeURIComponent(path)}`, {
    timeoutMs: WRITE_MS,
  });

export const refreshDiscovery = (): Promise<RefreshDiscoveryResponse> =>
  requestJson<RefreshDiscoveryResponse>("POST", "/discovery/refresh", {
    body: {},
    timeoutMs: WRITE_MS,
  });

export async function fetchToolTasks(): Promise<ToolTaskSnapshot[]> {
  try {
    const data = await requestJson<{ tasks?: ToolTaskSnapshot[] }>("GET", "/tasks", { timeoutMs: READ_MS });
    return Array.isArray(data.tasks) ? data.tasks : [];
  } catch (err) {
    if (err instanceof ToolSetupError && err.status === 404) return [];
    throw err;
  }
}

export const fetchToolTask = (taskId: string, signal?: AbortSignal): Promise<ToolTaskSnapshot> =>
  requestJson<ToolTaskSnapshot>("GET", `/tasks/${encodeURIComponent(taskId)}`, {
    timeoutMs: READ_MS,
    signal,
  });

export const cancelToolTask = (taskId: string): Promise<ToolTaskSnapshot> =>
  requestJson<ToolTaskSnapshot>("POST", `/tasks/${encodeURIComponent(taskId)}/cancel`, {
    body: {},
    timeoutMs: WRITE_MS,
  });

export async function fetchAcademicProfile(): Promise<AcademicProfile | null> {
  try {
    const data = await requestJson<{ profile?: AcademicProfile | null }>("GET", "/academic-profile", {
      timeoutMs: READ_MS,
    });
    return data.profile ?? null;
  } catch (err) {
    if (err instanceof ToolSetupError && err.status === 404) return null;
    throw err;
  }
}

export async function saveAcademicProfile(profile: AcademicProfile): Promise<AcademicProfile> {
  const data = await requestJson<{ profile: AcademicProfile }>("PUT", "/academic-profile", {
    body: profile,
    timeoutMs: WRITE_MS,
  });
  return data.profile;
}

export async function fetchSetupState(): Promise<SetupStateResponse | null> {
  try {
    return await requestJson<SetupStateResponse>("GET", "/setup-state", { timeoutMs: READ_MS });
  } catch (err) {
    if (err instanceof ToolSetupError && err.status === 404) return null;
    throw err;
  }
}

export const saveSetupState = (completed: boolean): Promise<SetupStateResponse> =>
  requestJson<SetupStateResponse>("PUT", "/setup-state", {
    body: { wizard_completed: completed },
    timeoutMs: WRITE_MS,
  });

export const isTaskActive = (task: Pick<ToolTaskSnapshot, "status">): boolean =>
  task.status === "queued" || task.status === "running";

export const isRequestCodeResponse = (
  value: ToolTaskSnapshot | RequestCodeResponse,
): value is RequestCodeResponse => "email_sent" in value && value.email_sent === true;

export function isSafeHttpUrl(url: string | null | undefined): url is string {
  if (!url) return false;
  try {
    const parsed = new URL(url);
    return parsed.protocol === "https:" || parsed.protocol === "http:";
  } catch {
    return false;
  }
}

export function formatBytes(bytes: number): string {
  if (!Number.isFinite(bytes) || bytes <= 0) return "0 B";
  const units = ["B", "KB", "MB", "GB", "TB"];
  let value = bytes;
  let idx = 0;
  while (value >= 1024 && idx < units.length - 1) {
    value /= 1024;
    idx += 1;
  }
  return idx === 0 ? `${Math.round(value)} B` : `${value.toFixed(1)} ${units[idx]}`;
}

export type ResolvedVendorLicense = {
  id: string;
  summary: string;
  copyright: string;
};

export function resolveModuleClosureList(
  modules: readonly CatalogModuleSpec[],
  selectedNames: readonly string[],
): CatalogModuleSpec[] {
  const byName = new Map(modules.map((m) => [m.name, m]));
  const seen = new Set<string>();
  const ordered: CatalogModuleSpec[] = [];
  const stack = [...selectedNames];
  while (stack.length > 0) {
    const current = stack.shift();
    if (!current || seen.has(current)) continue;
    const spec = byName.get(current);
    if (!spec) continue;
    seen.add(current);
    ordered.push(spec);
    for (const dep of spec.depends) {
      if (!seen.has(dep)) stack.push(dep);
    }
  }
  return ordered;
}

export function collectVendorLicenses(
  modules: readonly CatalogModuleSpec[],
  selectedNames: readonly string[],
): ResolvedVendorLicense[] {
  const closure = resolveModuleClosureList(modules, selectedNames);
  const seen = new Set<string>();
  const out: ResolvedVendorLicense[] = [];
  for (const mod of closure) {
    for (const vendorId of mod.vendor_licenses) {
      const key = vendorId.toLowerCase();
      if (seen.has(key)) continue;
      seen.add(key);
      const notice = mod.vendor_license_notices[vendorId];
      out.push({
        id: vendorId,
        summary: notice?.summary || vendorId,
        copyright: notice?.copyright || "",
      });
    }
  }
  return out;
}

export const isModuleReady = (
  mod: Pick<CatalogModuleSpec, "installed" | "satisfied_by_host">,
): boolean => mod.installed || Boolean(mod.satisfied_by_host);

export function computeSelectedModuleBytes(
  modules: readonly CatalogModuleSpec[],
  selectedNames: readonly string[],
): number {
  const closure = resolveModuleClosureList(modules, selectedNames);
  let total = 0;
  for (const mod of closure) {
    if (!isModuleReady(mod)) total += mod.size_bytes;
  }
  return total;
}

function abortableDelay(ms: number, signal?: AbortSignal): Promise<void> {
  if (signal?.aborted) return Promise.reject(new DOMException("Aborted", "AbortError"));
  return new Promise<void>((resolve, reject) => {
    const onAbort = () => {
      clearTimeout(timer);
      reject(new DOMException("Aborted", "AbortError"));
    };
    const timer = setTimeout(() => {
      signal?.removeEventListener("abort", onAbort);
      resolve();
    }, ms);
    signal?.addEventListener("abort", onAbort, { once: true });
  });
}

export async function waitForToolTaskTerminal(
  taskId: string,
  pollMs = 500,
  timeoutMs = 600_000,
  signal?: AbortSignal,
): Promise<ToolTaskSnapshot> {
  const deadline = Date.now() + timeoutMs;
  while (Date.now() < deadline) {
    if (signal?.aborted) throw new DOMException("Aborted", "AbortError");
    const snap = await fetchToolTask(taskId, signal);
    if (!isTaskActive(snap)) return snap;
    await abortableDelay(pollMs, signal);
  }
  throw new ToolSetupError("timeout");
}
