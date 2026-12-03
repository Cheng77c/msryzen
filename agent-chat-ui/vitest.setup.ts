import "@testing-library/jest-dom/vitest";
import { beforeEach } from "vitest";

// P5-W2: a window's workbench view (its active graph, its selected steps) lives in sessionStorage,
// per thread. Every test is a fresh window: one test's view is not carried into the next.
beforeEach(() => {
  if (typeof window !== "undefined") window.sessionStorage?.clear();
});
