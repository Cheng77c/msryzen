import fs from "node:fs";
import path from "node:path";

import { describe, expect, it } from "vitest";

import { ARTIFACT_VIEWER_KINDS } from "./ArtifactPanel";

describe("artifact kind vocabulary", () => {
  it("matches the backend in both directions", () => {
    const backend = fs.readFileSync(
      path.resolve(__dirname, "../../../../../../topdown_agent/runtime/artifact_store.py"),
      "utf8",
    );
    const declaration = backend.match(/KNOWN_KINDS\s*=\s*\(([\s\S]*?)\)/);
    expect(declaration, "backend KNOWN_KINDS declaration").not.toBeNull();
    const backendKinds = Array.from(
      declaration![1].matchAll(/["']([^"']+)["']/g),
      (match) => match[1],
    ).sort();

    expect([...ARTIFACT_VIEWER_KINDS].sort()).toEqual(backendKinds);
  });
});
