import { describe, expect, it } from "vitest";

import { sampleFailureCode } from "./submit-refusal";
import { absoluteFile, enabledRows, readRef, toggleExcluded, type SampleRow } from "./sample-manifests";

const rows: SampleRow[] = ["N01", "N02", "N03"].map((k) => ({ sample_key: k, file: `raw/${k}.mzML` }));

describe("manifest helpers", () => {
  it("toggles a sample off and on, keeping the version's row order", () => {
    const off = toggleExcluded({ manifest_id: "m", version: 1, excluded: ["N03"] }, rows, "N01");
    expect(off.excluded).toEqual(["N01", "N03"]);
    expect(toggleExcluded(off, rows, "N03").excluded).toEqual(["N01"]);
  });
  it("runs every row but the excluded ones", () => {
    expect(enabledRows(rows, ["N02"]).map((r) => r.sample_key)).toEqual(["N01", "N03"]);
  });
  it.each([
    ["raw/a.mzML", "/p", "/p/raw/a.mzML"],
    ["/abs/a.mzML", "/p", "/abs/a.mzML"],
    ["C:\\d\\a.mzML", "/p", "C:\\d\\a.mzML"],
    ["raw/a.mzML", "C:\\proj\\", "C:\\proj\\raw/a.mzML"],
  ])("makes %s absolute against %s", (file, project, want) => {
    expect(absoluteFile(file, project)).toBe(want);
  });
  it("reads a well-formed reference only", () => {
    expect(readRef({ manifest_id: "m", version: 2, excluded: ["a", 3] })).toEqual({ manifest_id: "m", version: 2, excluded: ["a"] });
    expect(readRef({ manifest_id: "m", version: 0 })).toBeNull();
    expect(readRef("x")).toBeNull();
    expect(readRef(null)).toBeNull();
  });
  it("finds a pairing code in the error code or at the head of a message, and no other", () => {
    expect(sampleFailureCode("PAIRING_AMBIGUOUS", "")).toBe("PAIRING_AMBIGUOUS");
    expect(sampleFailureCode(null, "[PAIRING_UNMATCHED] these files belong to no sample")).toBe("PAIRING_UNMATCHED");
    expect(sampleFailureCode("RUNTIME_ERROR", "[DISK_LOW] x")).toBeNull();
    expect(sampleFailureCode(null, "plain")).toBeNull();
  });
});
