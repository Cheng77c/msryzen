import { describe, expect, it } from "vitest";

import { apiError } from "./api-error";

describe("apiError body extraction", () => {
  it("reads FastAPI and ThreadWriteGate message fields as well as error and detail", () => {
    expect(apiError({ error: "workspace is not available" }, "fallback")).toBe("workspace is not available");
    expect(apiError({ detail: "Method Not Allowed" }, "fallback")).toBe("Method Not Allowed");
    expect(
      apiError(
        { code: "READ_ONLY_THREAD", message: "Example conversations are read-only." },
        "fallback",
      ),
    ).toBe("Example conversations are read-only.");
  });
});
