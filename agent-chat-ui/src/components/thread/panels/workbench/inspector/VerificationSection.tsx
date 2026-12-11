"use client";

import React from "react";

import { useNodeDetailT } from "@/i18n/node-detail";

import {
  formatVerificationReason,
  verificationLabelKey,
  verificationTone,
  type VerificationSummary,
} from "../lib/verification";

type VerificationSectionProps = {
  verification: VerificationSummary | null;
  running?: boolean;
};

export function VerificationSection(props: VerificationSectionProps) {
  const nd = useNodeDetailT();
  const { verification, running = false } = props;
  if (!verification || running) return null;

  const label = nd(verificationLabelKey(verification.status));
  const tone = verificationTone(verification.status);

  return (
    <section className="nd-sec" data-testid="verification-section">
      <div className="nd-sec__head">
        <h4 className="nd-sec__title">{nd("nd.verify.title")}</h4>
        <span
          className={`nd-verify-badge nd-verify-badge--${tone}`}
          data-testid="verification-badge"
          data-verification-status={verification.status}
        >
          <span className="nd-verify-badge__dot" aria-hidden />
          {label}
        </span>
      </div>
      {verification.reasons.length > 0 && (
        <ul className="nd-verify-reasons" data-testid="verification-reasons">
          {verification.reasons.map((reason) => (
            <li
              key={`${reason.code}:${reason.file ?? ""}:${reason.step ?? ""}:${reason.message}`}
              className="nd-verify-reasons__item"
              title={reason.message}
            >
              {formatVerificationReason(reason, nd)}
            </li>
          ))}
        </ul>
      )}
    </section>
  );
}
