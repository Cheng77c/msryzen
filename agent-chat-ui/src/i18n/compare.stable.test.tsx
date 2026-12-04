import { renderHook } from "@testing-library/react";
import { describe, expect, it } from "vitest";
import { LANG_STORAGE_KEY, LangProvider } from "@/i18n";
import { useCompareT } from "./compare";

describe("useCompareT", () => {
  it("returns the same function on every render of one language, a new one when the language changes", () => {
    window.localStorage.clear();
    const { result, rerender } = renderHook(() => useCompareT(), { wrapper: LangProvider });
    const first = result.current;
    rerender();
    expect(result.current).toBe(first);
    expect(first("compare.plan.title")).toBe("各图的运行计划");
    window.localStorage.setItem(LANG_STORAGE_KEY, "en");
    const en = renderHook(() => useCompareT(), { wrapper: LangProvider });
    expect(en.result.current).not.toBe(first);
    window.localStorage.clear();
  });
});
