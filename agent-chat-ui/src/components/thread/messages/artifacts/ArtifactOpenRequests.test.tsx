import { fireEvent, render, screen } from "@testing-library/react";
import { describe, expect, it } from "vitest";

import {
  ArtifactProvider,
  useArtifactOpenRequests,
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

function Requests() {
  return <output>{useArtifactOpenRequests()}</output>;
}

describe("artifact open requests", () => {
  // The shell opens the dock on each request. When it keyed on `open` turning
  // true instead, a second click on an already-open card did nothing, so the
  // report never came back after the dock was closed or switched away.
  it("counts every click on a card, including re-opening the open artifact", () => {
    render(
      <ArtifactProvider>
        <ArtifactCard artifact={descriptor} />
        <Requests />
      </ArtifactProvider>,
    );

    const card = screen.getByRole("button", { name: "打开 Results table" });
    expect(screen.getByRole("status")).toHaveTextContent("0");
    fireEvent.click(card);
    expect(screen.getByRole("status")).toHaveTextContent("1");
    fireEvent.click(card);
    expect(screen.getByRole("status")).toHaveTextContent("2");
  });
});
