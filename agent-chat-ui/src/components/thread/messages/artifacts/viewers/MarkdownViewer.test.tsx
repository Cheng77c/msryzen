import { render, screen } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";

import type { ArtifactDescriptor } from "../ArtifactCard";
import { MarkdownViewer } from "./MarkdownViewer";

const artifact: ArtifactDescriptor = {
  artifact_id: "markdown-1",
  version: 1,
  title: "Analysis report",
  kind: "markdown",
  mime: "text/markdown",
  bytes: 100,
  sha256: "abc",
  url: "/artifacts/markdown-1?version=1",
};

afterEach(() => vi.unstubAllGlobals());

describe("MarkdownViewer", () => {
  it("uses the styled markdown renderer for headings and GFM tables", async () => {
    vi.stubGlobal(
      "fetch",
      vi.fn().mockResolvedValue({
        ok: true,
        text: async () =>
          "# Analysis report\n\n| Metric | Value |\n|---|---:|\n| Proteins | 31 |\n",
      }),
    );

    render(<MarkdownViewer artifact={artifact} />);

    expect(
      await screen.findByRole("heading", { name: "Analysis report" }),
    ).toHaveClass("text-xl");
    expect(screen.getByRole("table")).toHaveClass("border-separate");
    expect(screen.getByText("Proteins")).toBeInTheDocument();
  });
});
