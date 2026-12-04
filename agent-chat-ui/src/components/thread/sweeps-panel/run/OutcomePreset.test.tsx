// OutcomeCard's issue-as-preset entry: shown only when the backend says
// results.preset_eligible === true; the issue dialog posts the chosen scope.
import { cleanup, fireEvent, render, screen, waitFor } from "@testing-library/react";
import { NuqsTestingAdapter } from "nuqs/adapters/testing";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import type { SweepResults } from "@/lib/sweep-types";
import { finishedResults } from "./fixtures.test";
import { OutcomeCard } from "./outcome-card";

const toasts = vi.hoisted(() => ({ success: vi.fn(), error: vi.fn() }));
vi.mock("sonner", () => ({ toast: toasts }));

type Call = { url: string; method: string; body: unknown };
let calls: Call[] = [];
let reply: { status: number; body: unknown } = { status: 200, body: { ok: true } };

beforeEach(() => {
  calls = [];
  reply = { status: 200, body: { ok: true } };
  vi.stubGlobal(
    "fetch",
    vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
      calls.push({
        url: String(input),
        method: (init?.method ?? "GET").toUpperCase(),
        body: init?.body ? JSON.parse(String(init.body)) : null,
      });
      return { ok: reply.status < 300, status: reply.status, json: async () => reply.body } as Response;
    }),
  );
});
afterEach(() => {
  cleanup();
  vi.clearAllMocks();
  vi.unstubAllGlobals();
});

function renderCard(results: SweepResults, threadId?: string | null, search = "") {
  return render(
    <NuqsTestingAdapter searchParams={search}>
      <OutcomeCard results={results} candidates={null} threadId={threadId} />
    </NuqsTestingAdapter>,
  );
}

const withEligible = (v: unknown): SweepResults =>
  ({ ...finishedResults("tuned"), preset_eligible: v }) as unknown as SweepResults;

describe("签发为预设按钮", () => {
  it("shows only for preset_eligible === true", () => {
    render(<OutcomeCard results={withEligible(true)} candidates={null} threadId="t1" />);
    expect(screen.getByTestId("preset-issue-open")).toBeInTheDocument();
  });

  it.each([
    ["false", false],
    ["null", null],
    ["a truthy string", "true"],
    ["the number 1", 1],
  ])("never shows when preset_eligible is %s", (_name, value) => {
    render(<OutcomeCard results={withEligible(value)} candidates={null} threadId="t1" />);
    expect(screen.queryByTestId("preset-issue-open")).toBeNull();
  });

  it("never shows when the field is missing, even for a tuned holdout-verified result", () => {
    const results = finishedResults("tuned");
    expect(results.verification?.decision).toBe("tuned");
    expect(results.verification?.validation).toBe("holdout");
    render(<OutcomeCard results={results} candidates={null} threadId="t1" />);
    expect(screen.queryByTestId("preset-issue-open")).toBeNull();
  });

  it("shows the backend's reason when ineligible", () => {
    const results = {
      ...finishedResults("default"), preset_eligible: false,
      preset_ineligible_reason: "verification decision is 'default', expected 'tuned'",
    } as unknown as SweepResults;
    render(<OutcomeCard results={results} candidates={null} threadId="t1" />);
    expect(screen.getByTestId("preset-ineligible-reason")).toHaveTextContent("expected 'tuned'");
    expect(screen.queryByTestId("preset-issue-open")).toBeNull();
  });
});

describe("签发弹窗", () => {
  function openDialog() {
    renderCard(withEligible(true), "t1");
    fireEvent.click(screen.getByTestId("preset-issue-open"));
  }

  it("posts the run, the typed id and the chosen global scope", async () => {
    openDialog();
    expect(await screen.findByTestId("preset-issue-dialog")).toBeInTheDocument();
    fireEvent.change(screen.getByTestId("preset-issue-id"), { target: { value: "my-tuned" } });
    fireEvent.change(screen.getByTestId("preset-issue-label"), { target: { value: "我的调优" } });
    fireEvent.click(screen.getByTestId("preset-issue-scope-global"));
    fireEvent.click(screen.getByTestId("preset-issue-submit"));

    await waitFor(() => expect(calls).toHaveLength(1));
    expect(calls[0].url).toBe("/api/presets");
    expect(calls[0].method).toBe("POST");
    // Exactly the backend IssueBody fields: no client-side `kind`, description always a string.
    expect(calls[0].body).toEqual({
      thread_id: "t1", source: "autosearch", run_id: "as-joint",
      id: "my-tuned", label: "我的调优", description: "", scope: "global",
    });
    await waitFor(() => expect(toasts.success).toHaveBeenCalled());
    await waitFor(() => expect(screen.queryByTestId("preset-issue-dialog")).toBeNull());
  });

  it("defaults to the workspace scope and refuses an invalid id before any request", async () => {
    openDialog();
    await screen.findByTestId("preset-issue-dialog");
    fireEvent.change(screen.getByTestId("preset-issue-id"), { target: { value: "Bad Id!" } });
    fireEvent.click(screen.getByTestId("preset-issue-submit"));
    expect(await screen.findByTestId("preset-issue-error")).toBeInTheDocument();
    expect(calls).toEqual([]);

    fireEvent.change(screen.getByTestId("preset-issue-id"), { target: { value: "ok-id" } });
    fireEvent.click(screen.getByTestId("preset-issue-submit"));
    await waitFor(() => expect(calls).toHaveLength(1));
    expect((calls[0].body as { scope: string }).scope).toBe("workspace");
  });

  it("keeps the dialog open and shows the backend's reason on a 422", async () => {
    reply = {
      status: 422,
      body: { detail: { code: "EVIDENCE_NOT_ELIGIBLE", message: "holdout validation is required" } },
    };
    openDialog();
    await screen.findByTestId("preset-issue-dialog");
    fireEvent.change(screen.getByTestId("preset-issue-id"), { target: { value: "x1" } });
    fireEvent.click(screen.getByTestId("preset-issue-submit"));

    expect(await screen.findByTestId("preset-issue-error")).toHaveTextContent("holdout validation is required");
    expect(screen.getByTestId("preset-issue-dialog")).toBeInTheDocument();
  });

  it("takes the thread id from the threadId query when none is passed", async () => {
    renderCard(withEligible(true), undefined, "?threadId=t-url");
    fireEvent.click(screen.getByTestId("preset-issue-open"));
    await screen.findByTestId("preset-issue-dialog");
    fireEvent.change(screen.getByTestId("preset-issue-id"), { target: { value: "u1" } });
    fireEvent.click(screen.getByTestId("preset-issue-submit"));
    await waitFor(() => expect(calls).toHaveLength(1));
    expect((calls[0].body as { thread_id: string }).thread_id).toBe("t-url");
  });

  it("sends thread_id as a string even without a conversation (backend requires str)", async () => {
    renderCard(withEligible(true), null);
    fireEvent.click(screen.getByTestId("preset-issue-open"));
    await screen.findByTestId("preset-issue-dialog");
    fireEvent.change(screen.getByTestId("preset-issue-id"), { target: { value: "n1" } });
    fireEvent.click(screen.getByTestId("preset-issue-submit"));
    await waitFor(() => expect(calls).toHaveLength(1));
    expect((calls[0].body as { thread_id: unknown }).thread_id).toBe("");
  });

  it("shows a read-only demo message on 403 and does not retry", async () => {
    reply = { status: 403, body: {} };
    openDialog();
    await screen.findByTestId("preset-issue-dialog");
    fireEvent.change(screen.getByTestId("preset-issue-id"), { target: { value: "d1" } });
    fireEvent.click(screen.getByTestId("preset-issue-submit"));
    expect(await screen.findByTestId("preset-issue-error")).toHaveTextContent(/demo/i);
    expect(calls).toHaveLength(1);
  });

  it("does not retry after a 422", async () => {
    reply = { status: 422, body: { detail: { code: "EVIDENCE_NOT_ELIGIBLE", message: "no" } } };
    openDialog();
    await screen.findByTestId("preset-issue-dialog");
    fireEvent.change(screen.getByTestId("preset-issue-id"), { target: { value: "r1" } });
    fireEvent.click(screen.getByTestId("preset-issue-submit"));
    await screen.findByTestId("preset-issue-error");
    expect(calls).toHaveLength(1);
  });
});

describe("default-kept reason", () => {
  it("explains an unresolved held-out named-PTM gain with the annotation counts and gate", () => {
    const base = finishedResults("default");
    const results = {
      ...base,
      verification: {
        ...base.verification,
        decision: "default",
        reason: "held-out annotation gain not resolved (+4/−0 dictionary named PTMs, p=0.0625 > 0.05): defaults kept",
        adopt_p: 0.1,
        adopt_annotation_p: 0.05,
        heldout_paired: { gained: 1, lost: 1, delta: 0, p_gain: 0.75 },
        heldout_annotation_paired: { gained: 4, lost: 0, delta: 4, p_gain: 0.0625 },
      },
    } as unknown as SweepResults;
    renderCard(results);
    expect(screen.getByText(/\+4\/−0/)).toBeInTheDocument();
    expect(screen.queryByText(/selection bias|选择偏差/)).not.toBeInTheDocument();
  });
});
