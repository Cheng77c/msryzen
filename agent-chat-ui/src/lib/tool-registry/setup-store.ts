// Module-level shared store for /api/tools setup state (catalog, async tasks,
// academic profile) with monotonic sequence guards against out-of-order polls,
// single shared polling lifecycle, and automatic registry reload on task settlement.

import { loadRegistry, registryCache } from "./registry";
import {
  acquireRestrictedTool,
  addCustomScanDir,
  cancelToolTask,
  fetchAcademicProfile,
  fetchToolTasks,
  fetchToolsCatalog,
  installToolModules,
  isRequestCodeResponse,
  isTaskActive,
  refreshDiscovery,
  removeCustomScanDir,
  saveAcademicProfile,
  saveSetupState,
  type AcademicProfile,
  type AddScanDirResponse,
  type DiscoveredRestrictedCandidate,
  type ModuleInstallRequest,
  type RefreshDiscoveryResponse,
  type RequestCodeResponse,
  type RestrictedAcquireRequest,
  type ScanDirsResponse,
  type ToolSetupError,
  type ToolTaskSnapshot,
  type ToolsCatalog,
} from "./setup";
import {
  adoptDetectedRestrictedTools,
  adoptRestrictedTool,
  requestNesvilabBatchCodes,
  type AdoptDetectedResponse,
  type AdoptRestrictedRequest,
  type AdoptRestrictedResponse,
  type BatchNesvilabCodesRequest,
  type BatchNesvilabCodesResponse,
} from "./setup-adopt";

export const DEFAULT_TOOL_TASK_POLL_MS = 1500;
const MAX_DISCOVERY_POLL_FAILURES = 3;
const MAX_DISCOVERY_POLL_ATTEMPTS = 20;

export type ToolSetupStoreSnapshot = {
  catalog: ToolsCatalog | null;
  catalogLoaded: boolean;
  tasks: ToolTaskSnapshot[];
  academicProfile: AcademicProfile | null;
  loading: boolean;
  error: ToolSetupError | null;
};

const EMPTY_STATE: ToolSetupStoreSnapshot = {
  catalog: null,
  catalogLoaded: false,
  tasks: [],
  academicProfile: null,
  loading: false,
  error: null,
};

let state: ToolSetupStoreSnapshot = EMPTY_STATE;
let hydrated = false;
let catalogSeq = 0;
let tasksSeq = 0;
let profileSeq = 0;
let resetEpoch = 0;
let catalogInFlightCount = 0;
let discoveryPollFailures = 0;
let discoveryPollAttempts = 0;
let discoveryPollHalted = false;
let activeTaskIds = new Set<string>();
let pollTimer: ReturnType<typeof setInterval> | null = null;
let currentPollMs: number | null = null;
let subscriberPollMap = new Map<symbol, number>();

const stateListeners = new Set<() => void>();
const settledListeners = new Set<() => void>();

function publish(patch: Partial<ToolSetupStoreSnapshot>): void {
  state = { ...state, ...patch };
  stateListeners.forEach((fn) => fn());
}

function upsertTask(
  current: readonly ToolTaskSnapshot[],
  next: ToolTaskSnapshot,
): ToolTaskSnapshot[] {
  const idx = current.findIndex((item) => item.task_id === next.task_id);
  if (idx === -1) return [next, ...current];
  const copy = [...current];
  copy[idx] = next;
  return copy;
}

function stopPolling(): void {
  if (pollTimer !== null) {
    clearInterval(pollTimer);
    pollTimer = null;
    currentPollMs = null;
  }
}

function isDiscoveryScanning(catalog: ToolsCatalog | null): boolean {
  return catalog?.discovery?.status === "scanning";
}

function resetDiscoveryPollState(): void {
  discoveryPollFailures = 0;
  discoveryPollAttempts = 0;
  discoveryPollHalted = false;
}

function shouldPollDiscovery(): boolean {
  return isDiscoveryScanning(state.catalog) && !discoveryPollHalted;
}

function desiredPollMs(): number | null {
  if (subscriberPollMap.size === 0) return null;
  if (!state.tasks.some(isTaskActive) && !shouldPollDiscovery()) return null;
  let minMs = DEFAULT_TOOL_TASK_POLL_MS;
  for (const ms of subscriberPollMap.values()) {
    if (ms < minMs) minMs = ms;
  }
  return minMs;
}

async function pollDiscoveryCatalog(): Promise<void> {
  if (catalogInFlightCount > 0 || discoveryPollHalted) return;
  if (discoveryPollAttempts >= MAX_DISCOVERY_POLL_ATTEMPTS) {
    discoveryPollHalted = true;
    syncPolling();
    return;
  }
  discoveryPollAttempts += 1;
  await fetchCatalogIntoStore(true);
}

function syncPolling(): void {
  const nextMs = desiredPollMs();
  if (nextMs === null) {
    stopPolling();
    return;
  }
  if (pollTimer !== null && currentPollMs === nextMs) return;
  stopPolling();
  currentPollMs = nextMs;
  pollTimer = setInterval(() => {
    if (state.tasks.some(isTaskActive)) void refreshTasksStore();
    if (shouldPollDiscovery()) void pollDiscoveryCatalog();
  }, nextMs);
}

function notifyTasksSettled(): void {
  void refreshCatalogStore();
  if (
    registryCache.rev !== null ||
    registryCache.tools.length > 0 ||
    registryCache.threadId !== null
  ) {
    void loadRegistry(registryCache.threadId, true);
  }
  settledListeners.forEach((fn) => fn());
}

function detectSettledTransition(nextTasks: readonly ToolTaskSnapshot[]): boolean {
  const nextActive = new Set<string>();
  const byId = new Map<string, ToolTaskSnapshot>();
  for (const task of nextTasks) {
    byId.set(task.task_id, task);
    if (isTaskActive(task)) nextActive.add(task.task_id);
  }
  let settled = false;
  for (const prevId of activeTaskIds) {
    const current = byId.get(prevId);
    if (!current || !isTaskActive(current)) {
      settled = true;
      break;
    }
  }
  activeTaskIds = nextActive;
  return settled;
}

export function subscribeToolSetup(listener: () => void): () => void {
  stateListeners.add(listener);
  return () => stateListeners.delete(listener);
}

export function subscribeTaskSettled(listener: () => void): () => void {
  settledListeners.add(listener);
  return () => settledListeners.delete(listener);
}

export function getToolSetupSnapshot(): ToolSetupStoreSnapshot {
  return state;
}

function recordDiscoveryPollFailure(isDiscoveryPoll: boolean): void {
  if (!isDiscoveryPoll) return;
  discoveryPollFailures += 1;
  if (discoveryPollFailures >= MAX_DISCOVERY_POLL_FAILURES) {
    discoveryPollHalted = true;
  }
}

async function fetchCatalogIntoStore(isDiscoveryPoll: boolean): Promise<ToolsCatalog | null> {
  const seq = ++catalogSeq;
  const epoch = resetEpoch;
  catalogInFlightCount += 1;
  try {
    const next = await fetchToolsCatalog();
    if (seq !== catalogSeq) return state.catalog;
    discoveryPollFailures = 0;
    if (!isDiscoveryScanning(next)) {
      resetDiscoveryPollState();
    } else if (isDiscoveryPoll && discoveryPollAttempts >= MAX_DISCOVERY_POLL_ATTEMPTS) {
      discoveryPollHalted = true;
    }
    publish({ catalog: next, catalogLoaded: true, error: null });
    syncPolling();
    return next;
  } catch (err) {
    if (seq === catalogSeq) {
      recordDiscoveryPollFailure(isDiscoveryPoll);
      publish({ catalogLoaded: true, error: err as ToolSetupError });
      syncPolling();
    }
    return null;
  } finally {
    if (epoch === resetEpoch) {
      catalogInFlightCount = Math.max(0, catalogInFlightCount - 1);
    }
  }
}

export async function refreshCatalogStore(): Promise<ToolsCatalog | null> {
  return fetchCatalogIntoStore(false);
}

export async function refreshProfileStore(): Promise<AcademicProfile | null> {
  const seq = ++profileSeq;
  try {
    const profile = await fetchAcademicProfile();
    if (seq !== profileSeq) return state.academicProfile;
    publish({ academicProfile: profile });
    return profile;
  } catch {
    return null;
  }
}

export async function refreshTasksStore(): Promise<ToolTaskSnapshot[]> {
  const seq = ++tasksSeq;
  try {
    const next = await fetchToolTasks();
    if (seq !== tasksSeq) return state.tasks;
    const settled = detectSettledTransition(next);
    publish({ tasks: next });
    syncPolling();
    if (settled) notifyTasksSettled();
    return next;
  } catch {
    return state.tasks;
  }
}

export async function refreshAllStore(): Promise<void> {
  hydrated = true;
  resetDiscoveryPollState();
  publish({ loading: true });
  try {
    await Promise.all([refreshCatalogStore(), refreshTasksStore(), refreshProfileStore()]);
  } finally {
    publish({ loading: false });
  }
}

function applyTaskMutation(task: ToolTaskSnapshot): void {
  // Bump tasksSeq so any already-in-flight older GET /tasks poll cannot overwrite this update.
  tasksSeq += 1;
  const wasActive = activeTaskIds.has(task.task_id);
  const nowActive = isTaskActive(task);
  if (nowActive) activeTaskIds.add(task.task_id);
  else activeTaskIds.delete(task.task_id);
  publish({ tasks: upsertTask(state.tasks, task) });
  syncPolling();
  if (wasActive && !nowActive) notifyTasksSettled();
}

export async function installModulesStore(req: ModuleInstallRequest): Promise<ToolTaskSnapshot> {
  const snap = await installToolModules(req);
  applyTaskMutation(snap);
  return snap;
}

export async function acquireRestrictedStore(
  name: string,
  req: RestrictedAcquireRequest,
): Promise<ToolTaskSnapshot | RequestCodeResponse> {
  const res = await acquireRestrictedTool(name, req);
  if (isRequestCodeResponse(res)) {
    if (req.save_profile) void refreshProfileStore();
    return res;
  }
  applyTaskMutation(res);
  return res;
}

export async function adoptRestrictedStore(
  name: string,
  req: AdoptRestrictedRequest,
): Promise<AdoptRestrictedResponse> {
  const res = await adoptRestrictedTool(name, req);
  await refreshCatalogStore();
  void loadRegistry(registryCache.threadId, true);
  settledListeners.forEach((fn) => fn());
  return res;
}

export async function adoptDetectedRestrictedStore(
  tools?: string[],
): Promise<AdoptDetectedResponse> {
  const res = await adoptDetectedRestrictedTools(tools);
  await refreshCatalogStore();
  void loadRegistry(registryCache.threadId, true);
  settledListeners.forEach((fn) => fn());
  return res;
}

export async function requestNesvilabBatchCodesStore(
  req: BatchNesvilabCodesRequest,
): Promise<BatchNesvilabCodesResponse> {
  const res = await requestNesvilabBatchCodes(req);
  if (req.save_profile) void refreshProfileStore();
  return res;
}

export async function cancelTaskStore(taskId: string): Promise<ToolTaskSnapshot> {
  const snap = await cancelToolTask(taskId);
  applyTaskMutation(snap);
  return snap;
}

export async function updateAcademicProfileStore(profile: AcademicProfile): Promise<AcademicProfile> {
  const saved = await saveAcademicProfile(profile);
  profileSeq += 1;
  publish({ academicProfile: saved });
  return saved;
}

export async function setWizardCompletedStore(completed: boolean): Promise<boolean> {
  const saved = await saveSetupState(completed);
  catalogSeq += 1;
  if (state.catalog) {
    publish({ catalog: { ...state.catalog, wizard_completed: saved.wizard_completed } });
  }
  return saved.wizard_completed;
}

function mergeCandidates(
  existing: readonly DiscoveredRestrictedCandidate[],
  incoming: readonly DiscoveredRestrictedCandidate[],
): DiscoveredRestrictedCandidate[] {
  const seen = new Set(existing.map((c) => c.path));
  const merged = [...existing];
  for (const cand of incoming) {
    if (!seen.has(cand.path)) {
      seen.add(cand.path);
      merged.push(cand);
    }
  }
  return merged;
}

export async function addCustomScanDirStore(path: string): Promise<AddScanDirResponse> {
  const res = await addCustomScanDir(path);
  catalogSeq += 1;
  resetDiscoveryPollState();
  if (state.catalog?.discovery) {
    publish({
      catalog: {
        ...state.catalog,
        discovery: {
          ...state.catalog.discovery,
          default_dirs: res.default_dirs,
          custom_dirs: res.custom_dirs,
          restricted_candidates: mergeCandidates(
            state.catalog.discovery.restricted_candidates,
            res.scan.candidates,
          ),
        },
      },
    });
  }
  await refreshCatalogStore();
  return res;
}

export async function removeCustomScanDirStore(path: string): Promise<ScanDirsResponse> {
  const res = await removeCustomScanDir(path);
  catalogSeq += 1;
  resetDiscoveryPollState();
  if (state.catalog?.discovery) {
    publish({
      catalog: {
        ...state.catalog,
        discovery: {
          ...state.catalog.discovery,
          default_dirs: res.default_dirs,
          custom_dirs: res.custom_dirs,
        },
      },
    });
  }
  await refreshCatalogStore();
  return res;
}

export async function refreshDiscoveryStore(): Promise<RefreshDiscoveryResponse> {
  const res = await refreshDiscovery();
  catalogSeq += 1;
  resetDiscoveryPollState();
  if (state.catalog?.discovery) {
    publish({
      catalog: {
        ...state.catalog,
        discovery: {
          ...state.catalog.discovery,
          status: res.status,
        },
      },
    });
    syncPolling();
  }
  await refreshCatalogStore();
  return res;
}

export function retainSetupSubscriber(pollMs: number): () => void {
  const token = Symbol("setup-sub");
  subscriberPollMap.set(token, pollMs);
  if (!hydrated) {
    void refreshAllStore();
  } else {
    syncPolling();
  }
  return () => {
    subscriberPollMap.delete(token);
    if (subscriberPollMap.size === 0) {
      resetToolSetupStore();
    } else {
      syncPolling();
    }
  };
}

export function resetToolSetupStore(): void {
  stopPolling();
  catalogSeq += 1;
  tasksSeq += 1;
  profileSeq += 1;
  resetEpoch += 1;
  catalogInFlightCount = 0;
  resetDiscoveryPollState();
  hydrated = false;
  activeTaskIds = new Set<string>();
  subscriberPollMap = new Map<symbol, number>();
  state = EMPTY_STATE;
  stateListeners.forEach((fn) => fn());
}
