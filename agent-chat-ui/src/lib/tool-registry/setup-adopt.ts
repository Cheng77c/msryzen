// Typed client for restricted host-tool adoption.

import { WRITE_MS, requestJson } from "./setup-http";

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
