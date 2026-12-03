import { fireEvent, render, screen } from "@testing-library/react";
import { describe, expect, it } from "vitest";

import {
  ArtifactProvider,
  useArtifactOpen,
} from "@/components/thread/artifact";
import { ArtifactCard, type ArtifactDescriptor } from "./ArtifactCard";

const descriptor: ArtifactDescriptor = {
  artifact_id: "artifact-1",
  version: 1,
  title: "Results table",
  kind: "table",
  mime: "text/tab-separated-values",
  bytes: 1536,
  sha256: "abc",
  url: "/artifacts/artifact-1?version=1",
};

function OpenState() {
  const [open] = useArtifactOpen();
  return <output>{open ? "open" : "closed"}</output>;
}

describe("ArtifactCard", () => {
  it("shows artifact metadata and opens the artifact panel", () => {
    render(
      <ArtifactProvider>
        <ArtifactCard artifact={descriptor} />
        <OpenState />
      </ArtifactProvider>,
    );

    expect(screen.getByText("Results table")).toBeInTheDocument();
    expect(screen.getByText("表格 · TSV · 1.5 KB")).toBeInTheDocument();
    fireEvent.click(screen.getByRole("button", { name: "打开 Results table" }));
    expect(screen.getByText("open")).toBeInTheDocument();
  });

  // B14: with one card per artifact, the version number is what says the report
  // on screen is the fifth edit rather than the first.
  it("names the version once the artifact has been edited", () => {
    render(
      <ArtifactProvider>
        <ArtifactCard artifact={{ ...descriptor, version: 5 }} />
      </ArtifactProvider>,
    );

    expect(
      screen.getByText("表格 · TSV · 1.5 KB · 第 5 版"),
    ).toBeInTheDocument();
  });

  it("renders unknown-kind artifacts as downloads without an open action", () => {
    render(
      <ArtifactProvider>
        <ArtifactCard artifact={{ ...descriptor, kind: null }} />
      </ArtifactProvider>,
    );

    expect(
      screen.getByRole("link", { name: "下载 Results table" }),
    ).toHaveAttribute("href", `${window.location.origin}/api${descriptor.url}`);
    expect(screen.queryByText("Open")).not.toBeInTheDocument();
  });
});
