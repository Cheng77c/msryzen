import { cleanup, fireEvent, render, screen, waitFor } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import { ExclusionRemedy } from "./ExclusionRemedy";

const toast = vi.hoisted(() => ({ success: vi.fn(), warning: vi.fn(), error: vi.fn() }));
vi.mock("sonner", () => ({ toast }));

let landed: boolean;
let storedSamples: unknown;
let exclude: ReturnType<typeof vi.fn>;
beforeEach(() => {
  landed = false;
  storedSamples = { manifest_id: "m1", version: 1, excluded: [] };
  exclude = vi.fn(() => {
    storedSamples = { manifest_id: "m1", version: 1, excluded: ["S2"] };
    return { outcome: "queued", added: ["S2"] };
  });
  vi.stubGlobal("fetch", vi.fn(async (u: RequestInfo | URL) => {
    const url = String(u);
    const r = (b: unknown) => ({ ok: true, status: 200, json: async () => b }) as Response;
    if (url.endsWith("/decision")) {
      return r({ state: "RUNNING", pass: 2, offered: null, samples: null,
        history: landed ? [{ kind: "decided", pass: 1, action: "exclude_and_continue" }] : [] });
    }
    return r({ doc: { tabs: [{ tab_id: "tab-1", panel: "bottom-up", samples: storedSamples }] }, version: 3 });
  }));
});
afterEach(() => { cleanup(); vi.unstubAllGlobals(); vi.clearAllMocks(); });

const mount = (uncertain = true) => {
  const onDone = vi.fn();
  render(
    <ExclusionRemedy
      info={{ tabId: "tab-1", samples: ["S2"], run: { manifest_id: "m1", version: 1 },
        ...(uncertain ? { uncertain: { group: "jg1", pass: 1, action: "exclude_and_continue" as const } } : {}) }}
      deps={{ threadId: "t1", tabId: "tab-1", panel: "bottom-up", exclude: exclude as never, budgetMs: 500 }}
      onDone={onDone}
    />,
  );
  return onDone;
};

describe("ExclusionRemedy (P3-D2 fix2)", () => {
  it("an unconfirmed decision is not written to the graph; the user is told it is not confirmed", async () => {
    mount();
    expect(screen.getByTestId("wb-decision-remedy")).toHaveTextContent("尚未确认");
    fireEvent.click(screen.getByTestId("wb-decision-remedy-go"));
    await waitFor(() => expect(toast.warning).toHaveBeenCalled(), { timeout: 8000 });
    expect(String(toast.warning.mock.calls[0][0])).toContain("尚未确认");
    expect(exclude).not.toHaveBeenCalled();
  });

  it("once the backend log shows the decision, the exclusion is written and the remedy goes", async () => {
    landed = true;
    const onDone = mount();
    fireEvent.click(screen.getByTestId("wb-decision-remedy-go"));
    await waitFor(() => expect(onDone).toHaveBeenCalled(), { timeout: 8000 });
    expect(exclude).toHaveBeenCalledTimes(1);
    expect(toast.success).toHaveBeenCalled();
  });

  it("the button is off while one try is under way", async () => {
    landed = true;
    mount();
    fireEvent.click(screen.getByTestId("wb-decision-remedy-go"));
    expect((screen.getByTestId("wb-decision-remedy-go") as HTMLButtonElement).disabled).toBe(true);
    await waitFor(() => expect(exclude).toHaveBeenCalledTimes(1), { timeout: 8000 });
  });
});
