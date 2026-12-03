import { act, cleanup, fireEvent, render, screen } from "@testing-library/react";
import { hydrateRoot, type Root } from "react-dom/client";
import { renderToString } from "react-dom/server";
import { afterEach, describe, expect, it, vi } from "vitest";

import type { Lang } from "./index";

async function loadI18n(value: string | undefined) {
  vi.stubEnv("NEXT_PUBLIC_DEFAULT_LANG", value);
  vi.resetModules();
  return import("./index");
}

afterEach(() => {
  cleanup();
  window.localStorage.clear();
  vi.unstubAllEnvs();
});

describe("configured default language", () => {
  it.each([
    ["unset", undefined, "zh", "设置"],
    ["English", "en", "en", "Settings"],
    ["Chinese", "zh", "zh", "设置"],
    ["invalid", "fr", "zh", "设置"],
    ["empty", "", "zh", "设置"],
  ] as const)("uses %s configuration", async (_label, configured, expected, title) => {
    const { DEFAULT_LANG, LangProvider, translate, useLang } = await loadI18n(configured);
    function Probe() {
      const { lang, t } = useLang();
      return <span data-testid="language">{lang}: {t("settings.title")}</span>;
    }

    expect(DEFAULT_LANG).toBe(expected);
    expect(translate("unrecognized" as Lang, "settings.title")).toBe(title);
    const outside = render(<Probe />);
    expect(screen.getByTestId("language")).toHaveTextContent(`${expected}: ${title}`);
    outside.unmount();
    render(<LangProvider><Probe /></LangProvider>);
    expect(screen.getByTestId("language")).toHaveTextContent(`${expected}: ${title}`);
    expect(document.documentElement.lang).toBe(expected === "zh" ? "zh-CN" : "en");
  });

  it("uses the configured default for a missing translation", async () => {
    const { translate } = await loadI18n("en");
    const { zh } = await import("./zh");
    const dictionary = zh as Record<string, string>;
    const original = dictionary["settings.title"];
    try {
      delete dictionary["settings.title"];
      expect(translate("zh", "settings.title")).toBe("Settings");
    } finally {
      dictionary["settings.title"] = original;
    }
  });

  it.each([
    ["en", "zh", "en"],
    ["zh", "en", "zh"],
  ] as const)("keeps a saved %s build's %s choice", async (configured, saved, next) => {
    const { LANG_STORAGE_KEY, LangProvider, useLang } = await loadI18n(configured);
    window.localStorage.setItem(LANG_STORAGE_KEY, saved);
    function Probe() {
      const { lang, setLang } = useLang();
      return <button onClick={() => setLang(next)}>{lang}</button>;
    }

    render(<LangProvider><Probe /></LangProvider>);
    expect(screen.getByRole("button")).toHaveTextContent(saved);
    fireEvent.click(screen.getByRole("button"));
    expect(screen.getByRole("button")).toHaveTextContent(next);
    expect(window.localStorage.getItem(LANG_STORAGE_KEY)).toBe(next);
  });

  it("hydrates the configured first frame before loading a saved choice", async () => {
    const { LANG_STORAGE_KEY, LangProvider, useLang } = await loadI18n("en");
    window.localStorage.setItem(LANG_STORAGE_KEY, "zh");
    const seen: Lang[] = [];
    function Probe() {
      const { lang, t } = useLang();
      seen.push(lang);
      return <span>{t("settings.title")}</span>;
    }
    const element = <LangProvider><Probe /></LangProvider>;
    const html = renderToString(element);
    expect(html).toContain("Settings");
    seen.length = 0;
    const container = document.createElement("div");
    container.innerHTML = html;
    document.body.appendChild(container);
    const errors: unknown[] = [];
    let root: Root | undefined;
    try {
      await act(async () => {
        root = hydrateRoot(container, element, { onRecoverableError: (error) => errors.push(error) });
      });
      expect(seen[0]).toBe("en");
      expect(seen.at(-1)).toBe("zh");
      expect(container).toHaveTextContent("设置");
      expect(errors).toEqual([]);
    } finally {
      if (root) await act(async () => root?.unmount());
      container.remove();
    }
  });
});
