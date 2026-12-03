import { cleanup, render, screen } from "@testing-library/react";
import { afterEach, describe, expect, it } from "vitest";
import { LangProvider } from "@/i18n";
import type { SweepRun } from "@/lib/sweep-types";
import { SweepCard } from "./sweep-card";

afterEach(() => { cleanup(); localStorage.clear(); });
const run = {
  run_id: "sample", state: "COMPLETED", created_at: "2026-01-01T00:00:00Z",
  started_at: null, finished_at: null, final_pfm: 11, decision: "tuned",
  low_depth_exploratory: true,
} as SweepRun;

describe("exploratory results in the list", () => {
  it.each([
    ["zh", "低深度探索结果，未经独立验证"],
    ["en", "Low-depth exploratory result; not independently validated"],
  ])("shows the marker in %s", async (lang, text) => {
    localStorage.setItem("td.lang", lang);
    render(<LangProvider><SweepCard run={run} onClick={() => {}} /></LangProvider>);
    expect(await screen.findByText(text)).toBeTruthy();
  });
});
