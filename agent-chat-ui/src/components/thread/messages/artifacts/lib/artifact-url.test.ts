import { afterEach, describe, expect, it, vi } from "vitest";

import { resolveArtifactUrl } from "./artifact-url";

afterEach(() => {
  vi.unstubAllEnvs();
  window.history.replaceState({}, "", "/");
});

describe("resolveArtifactUrl", () => {
  it("sends relative artifact URLs to the configured backend", () => {
    vi.stubEnv("NEXT_PUBLIC_API_URL", "http://localhost:2024/");

    expect(
      resolveArtifactUrl("/artifacts/artifact-1?version=1&thread_id=thread-1"),
    ).toBe(
      "http://localhost:2024/artifacts/artifact-1?version=1&thread_id=thread-1",
    );
  });

  it("prefers the runtime apiUrl query parameter", () => {
    vi.stubEnv("NEXT_PUBLIC_API_URL", "http://localhost:2024");
    window.history.replaceState(
      {},
      "",
      "/?apiUrl=https%3A%2F%2Fbackend.example",
    );

    expect(resolveArtifactUrl("/artifacts/artifact-1?version=1")).toBe(
      "https://backend.example/artifacts/artifact-1?version=1",
    );
  });

  it("falls back to same-origin /api when NEXT_PUBLIC_API_URL is unset", () => {
    vi.stubEnv("NEXT_PUBLIC_API_URL", "");
    expect(resolveArtifactUrl("/artifacts/artifact-1?version=1")).toBe(
      `${window.location.origin}/api/artifacts/artifact-1?version=1`,
    );
  });
});
