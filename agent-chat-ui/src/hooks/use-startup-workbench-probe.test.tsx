import { beforeEach, describe, expect, it, vi } from "vitest";
import { renderHook } from "@testing-library/react";

const report = vi.fn();
const load = vi.fn(async (_t: string | null) => undefined);
const fetchDoc = vi.fn();
let shell: unknown = { markStartup: () => undefined };
let releaseUi: () => void = () => undefined;
vi.mock("@/lib/startup-marks", () => ({
  reportStartupItem: (...a: unknown[]) => report(...a),
  whenUiInteractive: () => new Promise<void>((r) => { releaseUi = r; }),
}));
vi.mock("@/lib/tool-registry/registry", () => ({ loadRegistry: (t: string | null) => load(t) }));
vi.mock("@/lib/graph-doc", () => ({ fetchGraphDoc: (...a: unknown[]) => fetchDoc(...a) }));
vi.mock("@/lib/desktop-shell", () => ({ getDesktopShell: () => shell }));

const flush = async () => { for (let i = 0; i < 4; i++) await Promise.resolve(); };

async function fresh() {
  vi.resetModules();
  return (await import("./use-startup-workbench-probe")).useStartupWorkbenchProbe;
}

describe("useStartupWorkbenchProbe (F1b)", () => {
  beforeEach(() => {
    report.mockClear(); load.mockClear(); fetchDoc.mockReset();
    shell = { markStartup: () => undefined };
  });

  it("no conversation: loads tools and reports the empty canvas as no_thread, no document request", async () => {
    const use = await fresh();
    renderHook(() => use(null));
    await flush();
    expect(load).not.toHaveBeenCalled();
    releaseUi(); await flush();
    expect(load).toHaveBeenCalledWith(null);
    expect(report.mock.calls).toEqual([["canvas", true, "no_thread"]]);
    expect(fetchDoc).not.toHaveBeenCalled();
  });

  it("conversation open: reads the canvas document once and reports the result", async () => {
    fetchDoc.mockResolvedValue({ doc: null, version: 0 });
    const use = await fresh();
    const { rerender } = renderHook(({ t }) => use(t), { initialProps: { t: "t-1" as string | null } });
    await flush();
    expect(fetchDoc).not.toHaveBeenCalled();
    expect(load).not.toHaveBeenCalled();
    releaseUi(); await flush();
    expect(fetchDoc).toHaveBeenCalledWith("t-1");
    expect(report.mock.calls).toEqual([["canvas", true]]);
    rerender({ t: "t-2" });
    expect(fetchDoc).toHaveBeenCalledTimes(1);
  });

  it("a failed document read reports the canvas as failed", async () => {
    fetchDoc.mockResolvedValue({ doc: null, version: 0, failed: true });
    const use = await fresh();
    renderHook(() => use("t-1"));
    releaseUi(); await flush();
    expect(report.mock.calls).toEqual([["canvas", false]]);
  });

  it("outside the desktop shell: does nothing and requests nothing", async () => {
    shell = null;
    const use = await fresh();
    renderHook(() => use(null));
    expect(load).not.toHaveBeenCalled();
    expect(report).not.toHaveBeenCalled();
  });
});
