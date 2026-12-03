import type { ReactNode } from "react";
import { renderToString } from "react-dom/server";
import { afterEach, describe, expect, it, vi } from "vitest";

vi.mock("@/components/thread/shell/DesktopTitleBar", () => ({
  DesktopChrome: () => null,
}));
vi.mock("nuqs/adapters/next/app", () => ({
  NuqsAdapter: ({ children }: { children: ReactNode }) => children,
}));
vi.mock("@/lib/theme", () => ({ THEME_BOOT_SCRIPT: "" }));

afterEach(() => vi.unstubAllEnvs());

describe("root layout language", () => {
  it.each([
    [undefined, "zh-CN"],
    ["en", "en"],
    ["zh", "zh-CN"],
    ["invalid", "zh-CN"],
  ] as const)("renders the configured language for %s", async (configured, expected) => {
    vi.stubEnv("NEXT_PUBLIC_DEFAULT_LANG", configured);
    vi.resetModules();
    const { default: RootLayout } = await import("./layout");
    const html = renderToString(<RootLayout><main>content</main></RootLayout>);
    expect(html).toContain(`<html lang="${expected}">`);
  });
});
