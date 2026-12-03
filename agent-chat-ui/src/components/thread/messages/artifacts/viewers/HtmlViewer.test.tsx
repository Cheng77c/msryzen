import { render, screen, waitFor } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";

import type { ArtifactDescriptor } from "../ArtifactCard";
import { HtmlViewer } from "./HtmlViewer";
import { DEFAULT_CSP, injectCsp } from "../lib/inject-csp";

const artifact: ArtifactDescriptor = {
  artifact_id: "html-1",
  version: 1,
  title: "Interactive report",
  kind: "html",
  mime: "text/html",
  bytes: 50,
  sha256: "abc",
  url: "/artifacts/html-1?version=1",
  provenance: "tool",
};

afterEach(() => vi.unstubAllGlobals());

describe("HtmlViewer", () => {
  it("uses an exact sandbox and a non-empty first CSP meta", async () => {
    vi.stubGlobal(
      "fetch",
      vi.fn().mockResolvedValue({
        ok: true,
        text: async () =>
          "<html><head><title>x</title></head><body>ok</body></html>",
      }),
    );
    render(<HtmlViewer artifact={artifact} />);

    const frame = await screen.findByTitle("Interactive report");
    expect(frame).toHaveAttribute("sandbox", "allow-scripts allow-downloads");
    expect(frame.getAttribute("sandbox")).not.toContain("allow-same-origin");
    await waitFor(() => {
      const srcdoc = frame.getAttribute("srcdoc") ?? "";
      expect(DEFAULT_CSP.length).toBeGreaterThan(0);
      expect(srcdoc.indexOf("Content-Security-Policy")).toBeGreaterThan(
        srcdoc.indexOf("<head>"),
      );
      expect(srcdoc.indexOf("Content-Security-Policy")).toBeLessThan(
        srcdoc.indexOf("<title>"),
      );
    });
  });

  it("renders external HTML as escaped text instead of an iframe", async () => {
    vi.stubGlobal(
      "fetch",
      vi.fn().mockResolvedValue({
        ok: true,
        text: async () => "<script>window.evil = true</script>",
      }),
    );
    render(<HtmlViewer artifact={{ ...artifact, provenance: "external" }} />);

    expect(await screen.findByText(/window\.evil/)).toBeInTheDocument();
    expect(screen.queryByTitle("Interactive report")).not.toBeInTheDocument();
  });

  it("renders external SVG as a safe image instead of source code", async () => {
    vi.stubGlobal(
      "fetch",
      vi.fn().mockResolvedValue({
        ok: true,
        text: async () => '<svg><circle cx="5" cy="5" r="5" /></svg>',
      }),
    );
    render(
      <HtmlViewer
        artifact={{
          ...artifact,
          kind: "svg",
          mime: "image/svg+xml",
          provenance: "external",
        }}
      />,
    );

    expect(
      await screen.findByRole("img", { name: "Interactive report" }),
    ).toHaveAttribute("src", `${window.location.origin}/api${artifact.url}`);
    expect(screen.queryByText(/<circle/)).not.toBeInTheDocument();
    expect(screen.queryByTitle("Interactive report")).not.toBeInTheDocument();
  });

  it("injects CSP immediately after a synthesized head", () => {
    const result = injectCsp("<p>hello</p>", DEFAULT_CSP);
    expect(result).toMatch(/^<html><head><meta http-equiv=/i);
  });
});
