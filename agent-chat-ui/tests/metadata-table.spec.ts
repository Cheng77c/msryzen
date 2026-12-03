import { expect, test } from "@playwright/test";
import { buildMetadataSections } from "../src/components/thread/jobs-panel/metadata-table";

test("buildMetadataSections expands nested pipeline metadata into readable sections", () => {
  const sections = buildMetadataSections({
    feature_handoff_enabled: true,
    msconvert: {
      spectrum_count: 1234,
      format: "mzML",
    },
    topfd: {
      ms2_spectrum_blocks: 88,
    },
    toppic: {
      prsm_count: 42,
      proteoform_count: 17,
    },
  });

  expect(sections).toEqual([
    {
      title: null,
      rows: [{ label: "feature handoff enabled", value: "true" }],
    },
    {
      title: "msconvert",
      rows: [
        { label: "spectrum count", value: "1,234" },
        { label: "format", value: "mzML" },
      ],
    },
    {
      title: "topfd",
      rows: [{ label: "ms2 spectrum blocks", value: "88" }],
    },
    {
      title: "toppic",
      rows: [
        { label: "prsm count", value: "42" },
        { label: "proteoform count", value: "17" },
      ],
    },
  ]);
});
