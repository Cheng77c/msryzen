import { readFileSync } from "node:fs";
import { join } from "node:path";
import { describe, expect, it } from "vitest";

import { GENERATED } from "@/contracts/load";
import { translateNodeDetail } from "@/i18n/node-detail";
import type { NodeRunInfo } from "../../bottom-up/hooks/useDagTabStatus";
import { withShardAggregates } from "./shards";
import {
  formatVerificationReason,
  parseVerification,
  verificationLabelKey,
  verificationTone,
  type VerificationReasonCode,
} from "./verification";

describe("verification helpers", () => {
  it("parses structured verification payloads and rejects malformed input", () => {
    expect(
      parseVerification({ status: "format_valid", reasons: [] }),
    ).toEqual({
      status: "format_valid",
      reasons: [],
    });
    expect(
      parseVerification({
        status: "unverified",
        reasons: [
          { code: "format_invalid", file: "broken.mzML", message: "missing closing tag" },
          { code: "not_a_real_code", message: "ignored" },
        ],
      }),
    ).toEqual({
      status: "unverified",
      reasons: [{ code: "format_invalid", file: "broken.mzML", message: "missing closing tag" }],
    });
    expect(parseVerification({ status: "unknown", reasons: [] })).toBeNull();
    expect(parseVerification(null)).toBeNull();
  });

  it("formats every reason code via zh/en i18n with file and step parameters", () => {
    const zh = (key: Parameters<typeof translateNodeDetail>[1], params?: Record<string, string | number>) =>
      translateNodeDetail("zh", key, params);
    const en = (key: Parameters<typeof translateNodeDetail>[1], params?: Record<string, string | number>) =>
      translateNodeDetail("en", key, params);

    const allCodes: VerificationReasonCode[] = [
      "exit_failed",
      "output_missing",
      "table_empty",
      "log_error",
      "format_invalid",
      "unchecked_type",
      "checker_error",
      "not_checked",
    ];
    for (const code of allCodes) {
      const zhText = formatVerificationReason({ code, message: "raw backend english" }, zh);
      const enText = formatVerificationReason({ code, message: "raw backend english" }, en);
      expect(zhText).not.toContain("raw backend english");
      expect(enText).not.toContain("raw backend english");
      expect(enText).not.toMatch(/[\u4e00-\u9fff]/);
    }

    expect(
      formatVerificationReason(
        { code: "format_invalid", file: "broken.mzML", message: "missing closing tag" },
        zh,
      ),
    ).toBe("broken.mzML 格式校验未通过");
    expect(
      formatVerificationReason(
        { code: "not_checked", step: "step_b", message: "no record" },
        en,
      ),
    ).toBe("step_b: Result verification was not completed");
  });

  it("maps every verification status to a label key and tone", () => {
    expect(verificationLabelKey("domain_verified")).toBe("nd.verify.domainVerified");
    expect(verificationLabelKey("format_valid")).toBe("nd.verify.formatValid");
    expect(verificationLabelKey("unverified")).toBe("nd.verify.unverified");
    expect(verificationTone("domain_verified")).toBe("ok");
    expect(verificationTone("format_valid")).toBe("info");
    expect(verificationTone("unverified")).toBe("warn");
  });

  it("reads verification from the synced dag-tab-status golden fixture and uses backend shard aggregate", () => {
    const fixture = JSON.parse(
      readFileSync(join(GENERATED, "fixtures/dag-tab-status/verified-steps.json"), "utf8"),
    ) as { response: { steps: Record<string, Record<string, unknown>> } };

    const convertVer = parseVerification(fixture.response.steps.convert?.verification);
    const searchVer = parseVerification(fixture.response.steps.search?.verification);
    expect(convertVer).toEqual({ status: "format_valid", reasons: [] });
    expect(searchVer).toEqual({
      status: "unverified",
      reasons: [
        {
          code: "format_invalid",
          file: "broken.tsv",
          message: "TSV has header only and no data rows",
        },
      ],
    });

    const byKey = new Map<string, NodeRunInfo>([
      [
        "stepA[s1]",
        {
          node_id: "n1",
          status: "COMPLETED",
          output_files: [],
          error_message: null,
          resolved_inputs: [],
          verification: searchVer ?? undefined,
        },
      ],
      [
        "stepA[s2]",
        {
          node_id: "n2",
          status: "COMPLETED",
          output_files: [],
          error_message: null,
          resolved_inputs: [],
          verification: searchVer ?? undefined,
        },
      ],
    ]);
    const agg = withShardAggregates(byKey).get("stepA");
    expect(agg?.verification).toEqual(searchVer);
  });
});
