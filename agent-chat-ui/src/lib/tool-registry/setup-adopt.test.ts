import { afterEach, describe, expect, it, vi } from "vitest";

import { ToolSetupError } from "./setup";
import {
  adoptDetectedRestrictedTools,
  adoptRestrictedTool,
  requestNesvilabBatchCodes,
} from "./setup-adopt";

afterEach(() => {
  vi.unstubAllGlobals();
  vi.useRealTimers();
});

const jsonResp = (status: number, body: unknown): Response =>
  ({ ok: status >= 200 && status < 300, status, json: async () => body }) as Response;

describe("setup-adopt API client", () => {
  it("calls adopt, adopt-detected, and batch Nesvilab code endpoints with exact HTTP contracts", async () => {
    const fetchMock = vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
      const url = String(input);
      const method = (init?.method ?? "GET").toUpperCase();
      const body = init?.body ? JSON.parse(String(init.body)) : undefined;

      if (method === "POST" && url.endsWith("/api/tools/restricted/msfragger/adopt")) {
        expect(body).toEqual({
          path: "/opt/proteomics/MSFragger-4.4.jar",
          allow_unverified_version: true,
        });
        return jsonResp(200, {
          ok: true,
          tool: "msfragger",
          path: "/opt/proteomics/MSFragger-4.4.jar",
          sha256: "deadbeef",
          sha256_matched: false,
          custom_version: true,
          registered_tools: ["msfragger-closed"],
        });
      }

      if (method === "POST" && url.endsWith("/api/tools/restricted/adopt-detected")) {
        return jsonResp(200, {
          ok: true,
          adopted: [
            {
              tool: "msfragger",
              path: "/opt/proteomics/MSFragger-4.4.jar",
              registered_tools: ["msfragger-closed"],
            },
          ],
          skipped: [{ tool: "diann", reason: "version_mismatch", path: "/opt/proteomics/diann-old" }],
        });
      }

      if (method === "POST" && url.endsWith("/api/tools/restricted/nesvilab/request-codes")) {
        expect(body).toEqual({
          tools: ["msfragger", "ionquant"],
          profile: {
            first_name: "Ada",
            last_name: "Lovelace",
            email: "ada@example.org",
            institution: "Example Lab",
          },
          accepted_agreements: {
            msfragger: ["academic", "thermo_raw"],
            ionquant: ["academic"],
          },
          save_profile: true,
        });
        return jsonResp(200, {
          ok: true,
          email: "ada@example.org",
          results: [
            { tool: "msfragger", ok: true, message: "Verification email sent" },
            { tool: "ionquant", ok: true, message: "Verification email sent" },
          ],
        });
      }

      return jsonResp(404, {});
    });
    vi.stubGlobal("fetch", fetchMock);

    const adopted = await adoptRestrictedTool("msfragger", {
      path: "/opt/proteomics/MSFragger-4.4.jar",
      allow_unverified_version: true,
    });
    expect(adopted.custom_version).toBe(true);
    expect(adopted.registered_tools).toEqual(["msfragger-closed"]);

    const detected = await adoptDetectedRestrictedTools();
    expect(detected.adopted).toHaveLength(1);
    expect(detected.skipped).toHaveLength(1);

    const detectedFiltered = await adoptDetectedRestrictedTools(["msfragger"]);
    expect(detectedFiltered.adopted[0]?.tool).toBe("msfragger");

    const batch = await requestNesvilabBatchCodes({
      tools: ["msfragger", "ionquant"],
      profile: {
        first_name: "Ada",
        last_name: "Lovelace",
        email: "ada@example.org",
        institution: "Example Lab",
      },
      accepted_agreements: {
        msfragger: ["academic", "thermo_raw"],
        ionquant: ["academic"],
      },
      save_profile: true,
    });
    expect(batch.ok).toBe(true);
    expect(batch.results).toHaveLength(2);
  });

  it("surfaces structured ToolSetupError on VERSION_MISMATCH refusal", async () => {
    vi.stubGlobal(
      "fetch",
      vi.fn(async () =>
        jsonResp(422, {
          ok: false,
          error_code: "VERSION_MISMATCH",
          message: "SHA-256 mismatch",
          next_step: "Pass allow_unverified_version=true to adopt this local version.",
          official_url: "https://msfragger.nesvilab.org/",
        }),
      ),
    );

    const err = await adoptRestrictedTool("msfragger", { path: "/opt/MSFragger.jar" }).catch((e) => e);
    expect(err).toBeInstanceOf(ToolSetupError);
    expect(err.errorCode).toBe("VERSION_MISMATCH");
    expect(err.status).toBe(422);
    expect(err.officialUrl).toBe("https://msfragger.nesvilab.org/");
  });
});
