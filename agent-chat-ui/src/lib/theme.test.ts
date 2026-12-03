import { describe, expect, it } from "vitest";

import { THEME_BOOT_SCRIPT, isThemeSetting, resolveTheme } from "./theme";

describe("主题解析", () => {
  it("跟随系统时取系统深浅色，显式选择时不看系统", () => {
    expect(resolveTheme("system", true)).toBe("dark");
    expect(resolveTheme("system", false)).toBe("light");
    expect(resolveTheme("light", true)).toBe("light");
    expect(resolveTheme("dark", false)).toBe("dark");
  });

  it("只认三个合法取值", () => {
    for (const ok of ["system", "light", "dark"]) expect(isThemeSetting(ok)).toBe(true);
    for (const no of ["auto", "", null, undefined, 1]) expect(isThemeSetting(no)).toBe(false);
  });

  it("首帧脚本：存储值为深色即套深色，未知值按系统，出错留浅色", () => {
    const run = (stored: string | null, systemDark: boolean, throws = false) => {
      const root = { dataset: {} as Record<string, string>, style: {} as Record<string, string> };
      const doc = { documentElement: root };
      const ls = { getItem: () => { if (throws) throw new Error("denied"); return stored; } };
      const win = { matchMedia: () => ({ matches: systemDark }) };
      new Function("localStorage", "document", "window", THEME_BOOT_SCRIPT)(ls, doc, win);
      return root.dataset.theme;
    };
    expect(run("dark", false)).toBe("dark");
    expect(run("light", true)).toBe("light");
    expect(run(null, true)).toBe("dark");
    expect(run("garbage", false)).toBe("light");
    expect(run(null, true, true)).toBeUndefined();
  });
});
