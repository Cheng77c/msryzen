// Pure helpers for deduplicating Nesvilab agreements and executing sequential downloads.

import type { ToolSetupT } from "@/i18n/tool-setup";
import {
  collectVendorLicenses,
  isRequestCodeResponse,
  isTaskActive,
  type AcademicProfile,
  type CatalogModuleSpec,
  type RequestCodeResponse,
  type RestrictedAcquireRequest,
  type RestrictedAgreementSpec,
  type RestrictedToolCatalogSpec,
  type ToolTaskSnapshot,
} from "@/lib/tool-registry/setup";
import { STAGE_LABEL_KEY, describeSetupError } from "./tool-setup-helpers";

export type DeduplicatedAgreement = {
  key: string;
  testId: string;
  label: string;
  url: string;
  refs: Array<{ tool: string; id: string }>;
};

export type ToolDownloadState = {
  status: "idle" | "downloading" | "completed" | "failed" | "cancelled";
  detail?: string;
};

export type ProfileField = keyof AcademicProfile;

export const EMPTY_PROFILE: AcademicProfile = {
  first_name: "",
  last_name: "",
  email: "",
  institution: "",
};

const PROFILE_FIELDS: readonly ProfileField[] = ["first_name", "last_name", "email", "institution"];

export const isProfileFilled = (p: AcademicProfile): boolean =>
  PROFILE_FIELDS.every((field) => p[field].trim().length > 0);

export const trimProfile = (p: AcademicProfile): AcademicProfile => ({
  first_name: p.first_name.trim(),
  last_name: p.last_name.trim(),
  email: p.email.trim(),
  institution: p.institution.trim(),
});

export const toggleStringSet = (
  prev: ReadonlySet<string>,
  value: string,
  checked: boolean,
): Set<string> => {
  const next = new Set(prev);
  if (checked) next.add(value);
  else next.delete(value);
  return next;
};

export const mergeUntouchedProfile = (
  prev: AcademicProfile,
  incoming: AcademicProfile,
  touched: ReadonlySet<ProfileField>,
): AcademicProfile => {
  const next = { ...prev };
  for (const field of PROFILE_FIELDS) {
    if (!touched.has(field)) next[field] = incoming[field];
  }
  return next;
};

export const agreementKeyOf = (ag: RestrictedAgreementSpec): string => {
  const normalizedUrl = ag.url.trim().toLowerCase();
  return normalizedUrl || `${ag.id.toLowerCase()}::${ag.label.trim().toLowerCase()}`;
};

function mergeAgreementEntry(
  byKey: Map<string, DeduplicatedAgreement>,
  idCounts: Map<string, number>,
  toolName: string,
  ag: RestrictedAgreementSpec,
): void {
  const key = agreementKeyOf(ag);
  const existing = byKey.get(key);
  if (existing) {
    const hasRef = existing.refs.some((ref) => ref.tool === toolName && ref.id === ag.id);
    if (!hasRef) existing.refs.push({ tool: toolName, id: ag.id });
    return;
  }
  idCounts.set(ag.id, (idCounts.get(ag.id) ?? 0) + 1);
  byKey.set(key, {
    key,
    testId: ag.id,
    label: ag.label,
    url: ag.url,
    refs: [{ tool: toolName, id: ag.id }],
  });
}

export function deduplicateAgreements(
  tools: readonly RestrictedToolCatalogSpec[],
): DeduplicatedAgreement[] {
  const byKey = new Map<string, DeduplicatedAgreement>();
  const idCounts = new Map<string, number>();

  for (const tool of tools) {
    for (const ag of tool.agreements) {
      mergeAgreementEntry(byKey, idCounts, tool.name, ag);
    }
  }

  return [...byKey.values()].map((item) => {
    const first = item.refs[0];
    const count = idCounts.get(first.id) ?? 1;
    return count > 1 ? { ...item, testId: `${first.tool}-${first.id}` } : item;
  });
}

export function buildAcceptedAgreementsMap(
  tools: readonly RestrictedToolCatalogSpec[],
  acceptedKeys: ReadonlySet<string>,
): Record<string, string[]> {
  const result: Record<string, string[]> = {};
  for (const tool of tools) {
    const accepted: string[] = [];
    for (const ag of tool.agreements) {
      if (acceptedKeys.has(agreementKeyOf(ag)) && !accepted.includes(ag.id)) {
        accepted.push(ag.id);
      }
    }
    result[tool.name] = accepted;
  }
  return result;
}

const isAbortError = (err: unknown, signal: AbortSignal): boolean =>
  signal.aborted || (err instanceof DOMException && err.name === "AbortError");

export type SequentialNesvilabParams = {
  tools: readonly RestrictedToolCatalogSpec[];
  codes: Readonly<Record<string, string>>;
  agreementsByTool: Readonly<Record<string, string[]>>;
  modules: readonly CatalogModuleSpec[];
  acceptedVendors: ReadonlySet<string>;
  signal: AbortSignal;
  t: ToolSetupT;
  onStatus: (toolName: string, state: ToolDownloadState) => void;
  onAcquire: (
    name: string,
    req: RestrictedAcquireRequest,
  ) => Promise<ToolTaskSnapshot | RequestCodeResponse>;
  waitTask: (taskId: string, signal?: AbortSignal) => Promise<ToolTaskSnapshot>;
};

async function runSingleDownload(
  tool: RestrictedToolCatalogSpec,
  code: string,
  params: SequentialNesvilabParams,
  acceptedLower: ReadonlySet<string>,
): Promise<"continue" | "stop"> {
  params.onStatus(tool.name, { status: "downloading" });
  const vendorIds = collectVendorLicenses(params.modules, tool.requires)
    .map((v) => v.id)
    .filter((id) => acceptedLower.has(id.toLowerCase()));
  try {
    const res = await params.onAcquire(tool.name, {
      mode: "nesvilab_upgrader",
      action: "download",
      accepted_agreements: params.agreementsByTool[tool.name] ?? [],
      accepted_vendor_licenses: vendorIds,
      verification_code: code,
    });
    if (params.signal.aborted) return "stop";
    if (isRequestCodeResponse(res)) {
      params.onStatus(tool.name, { status: "completed" });
      return "continue";
    }
    const finalSnap = isTaskActive(res) ? await params.waitTask(res.task_id, params.signal) : res;
    if (params.signal.aborted) return "stop";
    if (finalSnap.status === "cancelled") {
      params.onStatus(tool.name, { status: "cancelled" });
      return "stop";
    }
    if (finalSnap.status === "failed") {
      const detail = finalSnap.message || finalSnap.error_code || params.t(STAGE_LABEL_KEY.error);
      params.onStatus(tool.name, { status: "failed", detail });
      return "continue";
    }
    params.onStatus(tool.name, { status: "completed" });
    return "continue";
  } catch (err) {
    if (isAbortError(err, params.signal)) return "stop";
    params.onStatus(tool.name, { status: "failed", detail: describeSetupError(err, params.t).message });
    return "continue";
  }
}

export async function runSequentialNesvilabDownloads(
  params: SequentialNesvilabParams,
): Promise<void> {
  const acceptedLower = new Set([...params.acceptedVendors].map((id) => id.toLowerCase()));
  for (const tool of params.tools) {
    if (params.signal.aborted) break;
    const code = (params.codes[tool.name] ?? "").trim();
    if (!code) continue;
    const outcome = await runSingleDownload(tool, code, params, acceptedLower);
    if (outcome === "stop") break;
  }
}
