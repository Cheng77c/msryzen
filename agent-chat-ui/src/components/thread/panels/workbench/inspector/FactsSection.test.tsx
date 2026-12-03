import { beforeEach, describe, expect, it, vi } from "vitest";
import { render, screen, waitFor } from "@testing-library/react";

import { FactsSection } from "./FactsSection";

/** GET /api/nodes answers with one node carrying `metadata`. */
function stubNodes(metadata: unknown) {
  const fetchMock = vi.fn(
    async () =>
      ({
        ok: true,
        json: async () => ({ nodes: [{ node_id: "n1", metadata }] }),
      }) as Response,
  );
  vi.stubGlobal("fetch", fetchMock);
  return fetchMock;
}

const FACTS = {
  psm: {
    file: "/w/run/psm.tsv", rows: 1200, target: 1100, decoy: 100,
    target_at_q: 950, q_threshold: 0.01, q_in_range: true,
  },
  identifications: { file: "/w/run/ids.tsv", count: 831, proteins: 214 },
  database: { file: "/w/db/2024-decoys.fas", has_decoys: true, decoy_prefix: "rev_" },
  facts_status: "ok",
};

beforeEach(() => {
  vi.unstubAllGlobals();
});

describe("FactsSection", () => {
  it("renders the psm, identification and database facts", async () => {
    stubNodes({ execution: { facts: FACTS } });
    render(<FactsSection nodeId="n1" />);

    const psm = await screen.findByTestId("facts-psm");
    expect(psm).toHaveTextContent("PSM 行数1200");
    expect(psm).toHaveTextContent("target1100");
    expect(psm).toHaveTextContent("decoy100");
    expect(psm).toHaveTextContent("q ≤ 0.01 的 target950");
    expect(psm).toHaveTextContent("q 值均在 [0,1]是");
    // Only the file name, never the path.
    expect(psm).toHaveTextContent("psm.tsv");
    expect(psm).not.toHaveTextContent("/w/run");

    const ids = screen.getByTestId("facts-identifications");
    expect(ids).toHaveTextContent("鉴定数831");
    expect(ids).toHaveTextContent("蛋白数214");

    const db = screen.getByTestId("facts-database");
    expect(db).toHaveTextContent("序列库含 decoy是");
    expect(db).toHaveTextContent("decoy 前缀rev_");

    // C11: numbers only — nothing here passes judgement on them.
    expect(screen.queryByTestId("facts-status")).toBeNull();
  });

  it("renders a count object it has no bespoke row for (B1b's spectra)", async () => {
    stubNodes({
      execution: { facts: { spectra: { file: "/w/run/x.mgf", count: 40000 }, facts_status: "ok" } },
    });
    render(<FactsSection nodeId="n1" />);
    const spectra = await screen.findByTestId("facts-spectra");
    expect(spectra).toHaveTextContent("谱图数40000");
    expect(spectra).toHaveTextContent("x.mgf");
  });

  it("reports a non-ok facts_status as a neutral note, with no verdict on the run", async () => {
    stubNodes({
      execution: { facts: { facts_status: "error:ValueError: psm.tsv has no q-value column" } },
    });
    render(<FactsSection nodeId="n1" />);
    const note = await screen.findByTestId("facts-status");
    expect(note).toHaveTextContent("部分事实未能计算");
    expect(note).toHaveTextContent("no q-value column");
    expect(screen.queryByTestId("facts-psm")).toBeNull();
  });

  it("renders nothing for a node that carries no facts", async () => {
    stubNodes({ execution: { params_effective: {} } });
    const { container } = render(<FactsSection nodeId="n1" />);
    await waitFor(() => expect(screen.queryByTestId("facts-section")).toBeNull());
    expect(container).toBeEmptyDOMElement();
  });

  it("renders nothing, and does not throw, when the request fails", async () => {
    const fetchMock = vi.fn(async () => {
      throw new TypeError("Failed to fetch");
    });
    vi.stubGlobal("fetch", fetchMock);
    const { container } = render(<FactsSection nodeId="n1" />);
    await waitFor(() => expect(fetchMock).toHaveBeenCalled());
    expect(container).toBeEmptyDOMElement();
  });

  it("renders nothing without a node id, and asks the backend nothing", async () => {
    const fetchMock = stubNodes({ execution: { facts: FACTS } });
    const { container } = render(<FactsSection nodeId={null} />);
    expect(container).toBeEmptyDOMElement();
    expect(fetchMock).not.toHaveBeenCalled();
  });
});

describe("FactsSection: scope fields (phase 4 A1)", () => {
  const psm = { file: "/w/p.tsv", rows: 10, target_at_q: 9, q_threshold: 0.01, q_in_range: true };

  it("says so when a fact read only part of what it matched", async () => {
    stubNodes({ execution: { facts: {
      psm: { ...psm, coverage: { files_considered: 3, files_read: 1, complete: false, why: "unreadable:OSError" } },
      identifications: { count: 5, coverage: { complete: false, why: "truncated_input" } },
    } } });
    render(<FactsSection nodeId="n1" />);
    const notes = await screen.findAllByTestId("facts-coverage");
    expect(notes).toHaveLength(2);
    expect(notes[0]).toHaveTextContent("只统计了部分内容：有文件无法读取（OSError）（已读 1 / 3 个文件、原码 unreadable:OSError）");
    expect(notes[1]).toHaveTextContent("只统计了部分内容：输入被截断（原码 truncated_input）");
  });

  it("is silent about a fact that was read in full, or one from before the field existed", async () => {
    stubNodes({ execution: { facts: {
      psm: { ...psm, coverage: { files_considered: 1, files_read: 1, complete: true } },
      identifications: { count: 5 },
    } } });
    render(<FactsSection nodeId="n1" />);
    await screen.findByTestId("facts-psm");
    expect(screen.queryByTestId("facts-coverage")).toBeNull();
  });

  it("explains why a decoy count is absent, in the declared terms", async () => {
    stubNodes({ execution: { facts: { psm: { ...psm, decoy_status: "not_in_product" } } } });
    render(<FactsSection nodeId="n1" />);
    expect(await screen.findByTestId("facts-decoy-status")).toHaveTextContent("产物内不含 decoy，只给目标行数");
  });

  it("says nothing extra when decoys were present, and shows an unknown status as it came", async () => {
    stubNodes({ execution: { facts: { psm: { ...psm, target: 8, decoy: 2, decoy_status: "present" } } } });
    const { unmount } = render(<FactsSection nodeId="n1" />);
    await screen.findByTestId("facts-psm");
    expect(screen.queryByTestId("facts-decoy-status")).toBeNull();
    unmount();
    stubNodes({ execution: { facts: { psm: { ...psm, decoy_status: "something_new" } } } });
    render(<FactsSection nodeId="n1" />);
    expect(await screen.findByTestId("facts-decoy-status")).toHaveTextContent("something_new");
  });
});

describe("FactsSection: coverage codes A1 produces (fix1 #4)", () => {
  const psm = { file: "/w/p.tsv", rows: 10, target_at_q: 9, q_threshold: 0.01, q_in_range: true };
  const note = async (why: string) => {
    stubNodes({ execution: { facts: { psm: { ...psm, coverage: { complete: false, why } } } } });
    render(<FactsSection nodeId="n1" />);
    return (await screen.findByTestId("facts-coverage")).textContent ?? "";
  };

  it("puts a column code in words, keeping the code as a note", async () => {
    const t = await note("missing_column:Spectrum");
    expect(t).toContain("有文件缺少所需的列（Spectrum）");
    expect(t).toContain("原码 missing_column:Spectrum");
  });

  it("shows a code it does not know as it came", async () => {
    const t = await note("something_new:x");
    expect(t).toContain("something_new:x");
  });

  it("a code the old dictionary had but A1 never produces is no longer translated", async () => {
    expect(await note("row_cap")).not.toContain("达到行数上限");
  });
});
