import type { NodeDetailKey, NodeDetailT } from "@/i18n/node-detail";

export type VerificationStatus = "domain_verified" | "format_valid" | "unverified";

export type VerificationReasonCode =
  | "exit_failed"
  | "output_missing"
  | "table_empty"
  | "log_error"
  | "format_invalid"
  | "unchecked_type"
  | "checker_error"
  | "not_checked";

export type VerificationReason = {
  code: VerificationReasonCode;
  message: string;
  file?: string;
  step?: string;
};

export type VerificationSummary = {
  status: VerificationStatus;
  reasons: VerificationReason[];
};

export type VerificationTone = "ok" | "info" | "warn";

const LABEL_KEYS: Record<VerificationStatus, NodeDetailKey> = {
  domain_verified: "nd.verify.domainVerified",
  format_valid: "nd.verify.formatValid",
  unverified: "nd.verify.unverified",
};

const TONES: Record<VerificationStatus, VerificationTone> = {
  domain_verified: "ok",
  format_valid: "info",
  unverified: "warn",
};

const REASON_KEYS: Record<VerificationReasonCode, NodeDetailKey> = {
  exit_failed: "nd.verify.reason.exit_failed",
  output_missing: "nd.verify.reason.output_missing",
  table_empty: "nd.verify.reason.table_empty",
  log_error: "nd.verify.reason.log_error",
  format_invalid: "nd.verify.reason.format_invalid",
  unchecked_type: "nd.verify.reason.unchecked_type",
  checker_error: "nd.verify.reason.checker_error",
  not_checked: "nd.verify.reason.not_checked",
};

const REASON_FILE_KEYS: Partial<Record<VerificationReasonCode, NodeDetailKey>> = {
  table_empty: "nd.verify.reason.table_empty.file",
  format_invalid: "nd.verify.reason.format_invalid.file",
  unchecked_type: "nd.verify.reason.unchecked_type.file",
  checker_error: "nd.verify.reason.checker_error.file",
  not_checked: "nd.verify.reason.not_checked.file",
};

const isVerificationStatus = (value: unknown): value is VerificationStatus =>
  value === "domain_verified" || value === "format_valid" || value === "unverified";

const isReasonCode = (value: unknown): value is VerificationReasonCode =>
  typeof value === "string" && value in REASON_KEYS;

const parseReason = (raw: unknown): VerificationReason | null => {
  if (!raw || typeof raw !== "object") return null;
  const obj = raw as { code?: unknown; message?: unknown; file?: unknown; step?: unknown };
  if (!isReasonCode(obj.code) || typeof obj.message !== "string") return null;
  const message = obj.message.trim();
  if (!message) return null;
  const entry: VerificationReason = { code: obj.code, message };
  if (typeof obj.file === "string" && obj.file.trim()) entry.file = obj.file.trim();
  if (typeof obj.step === "string" && obj.step.trim()) entry.step = obj.step.trim();
  return entry;
};

export const parseVerification = (raw: unknown): VerificationSummary | null => {
  if (!raw || typeof raw !== "object") return null;
  const candidate = raw as { status?: unknown; reasons?: unknown };
  if (!isVerificationStatus(candidate.status)) return null;
  if (candidate.status !== "unverified") {
    return { status: candidate.status, reasons: [] };
  }
  const reasons: VerificationReason[] = [];
  if (Array.isArray(candidate.reasons)) {
    for (const item of candidate.reasons) {
      const parsed = parseReason(item);
      if (parsed) reasons.push(parsed);
    }
  }
  return { status: candidate.status, reasons };
};

export const verificationLabelKey = (status: VerificationStatus): NodeDetailKey =>
  LABEL_KEYS[status];

export const verificationTone = (status: VerificationStatus): VerificationTone =>
  TONES[status];

export const formatVerificationReason = (
  reason: VerificationReason,
  nd: NodeDetailT,
): string => {
  const fileKey = reason.file ? REASON_FILE_KEYS[reason.code] : undefined;
  const text = fileKey && reason.file
    ? nd(fileKey, { file: reason.file })
    : nd(REASON_KEYS[reason.code]);
  return reason.step ? `${reason.step}: ${text}` : text;
};

export const formatVerificationTooltip = (
  reason: VerificationReason,
  nd: NodeDetailT,
): string => {
  const localized = formatVerificationReason(reason, nd);
  return reason.message ? `${localized} (${reason.message})` : localized;
};
