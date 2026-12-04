// Typed client for restricted host-tool adoption and batch Nesvilab code requests.

import type { AcademicProfile } from "./setup";
import { BATCH_CODE_MS, WRITE_MS, requestJson } from "./setup-http";

export type AdoptRestrictedRequest = {
  path: string;
  allow_unverified_version?: boolean;
};

export type AdoptRestrictedResponse = {
  ok: true;
  tool: string;
  path: string;
  sha256: string;
  sha256_matched: boolean;
  custom_version: boolean;
  registered_tools: string[];
};

export type AdoptDetectedRow = {
  tool: string;
  path: string;
  registered_tools: string[];
};

export type AdoptSkippedRow = {
  tool: string;
  reason: string;
  path?: string;
};

export type AdoptDetectedResponse = {
  ok: true;
  adopted: AdoptDetectedRow[];
  skipped: AdoptSkippedRow[];
};

export type BatchNesvilabCodesRequest = {
  tools: string[];
  profile: AcademicProfile;
  accepted_agreements: Record<string, string[]>;
  save_profile?: boolean;
};

export type BatchNesvilabToolResult = {
  tool: string;
  ok: boolean;
  message: string;
  error_code?: string;
  next_step?: string | null;
};

export type BatchNesvilabCodesResponse = {
  ok: boolean;
  email: string;
  results: BatchNesvilabToolResult[];
};

export const adoptRestrictedTool = (
  name: string,
  req: AdoptRestrictedRequest,
): Promise<AdoptRestrictedResponse> =>
  requestJson<AdoptRestrictedResponse>("POST", `/restricted/${encodeURIComponent(name)}/adopt`, {
    body: req,
    timeoutMs: WRITE_MS,
  });

export const adoptDetectedRestrictedTools = (tools?: string[]): Promise<AdoptDetectedResponse> =>
  requestJson<AdoptDetectedResponse>("POST", "/restricted/adopt-detected", {
    body: tools ? { tools } : {},
    timeoutMs: WRITE_MS,
  });

export const requestNesvilabBatchCodes = (
  req: BatchNesvilabCodesRequest,
): Promise<BatchNesvilabCodesResponse> =>
  requestJson<BatchNesvilabCodesResponse>("POST", "/restricted/nesvilab/request-codes", {
    body: req,
    timeoutMs: BATCH_CODE_MS,
  });
