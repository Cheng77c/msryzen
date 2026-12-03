import { describe, it, expect } from "vitest";

import {
  defaultPanelType,
  getPanelTypeFromThreadMetadata,
  normalizePanelType,
} from "./panel-type";

describe("normalizePanelType", () => {
  it("passes through valid 'top-down'", () => {
    expect(normalizePanelType("top-down")).toBe("top-down");
  });

  it("passes through valid 'bottom-up'", () => {
    expect(normalizePanelType("bottom-up")).toBe("bottom-up");
  });

  it("falls back to default for unknown strings", () => {
    expect(normalizePanelType("sideways")).toBe("top-down");
  });

  it("falls back to default for non-strings", () => {
    expect(normalizePanelType(undefined)).toBe("top-down");
    expect(normalizePanelType(null)).toBe("top-down");
    expect(normalizePanelType(42)).toBe("top-down");
    expect(normalizePanelType({})).toBe("top-down");
  });
});

describe("getPanelTypeFromThreadMetadata", () => {
  it("reads panel_type from metadata", () => {
    expect(getPanelTypeFromThreadMetadata({ panel_type: "bottom-up" })).toBe(
      "bottom-up",
    );
  });

  it("defaults when metadata is null/undefined", () => {
    expect(getPanelTypeFromThreadMetadata(null)).toBe("top-down");
    expect(getPanelTypeFromThreadMetadata(undefined)).toBe("top-down");
  });

  it("defaults when panel_type missing", () => {
    expect(getPanelTypeFromThreadMetadata({})).toBe("top-down");
  });

  it("defaults when panel_type is invalid", () => {
    expect(getPanelTypeFromThreadMetadata({ panel_type: "garbage" })).toBe(
      "top-down",
    );
  });
});

describe("defaultPanelType", () => {
  it("returns 'top-down'", () => {
    expect(defaultPanelType()).toBe("top-down");
  });
});
