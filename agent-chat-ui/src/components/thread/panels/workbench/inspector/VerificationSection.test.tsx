import { cleanup, render, screen } from "@testing-library/react";
import { afterEach, describe, expect, it } from "vitest";

import { LANG_STORAGE_KEY, LangProvider } from "@/i18n";
import { VerificationSection } from "./VerificationSection";

afterEach(() => {
  cleanup();
  window.localStorage.removeItem(LANG_STORAGE_KEY);
});

describe("VerificationSection", () => {
  it("renders nothing when verification is null or the step is still running", () => {
    const { container, rerender } = render(<VerificationSection verification={null} />);
    expect(container.firstChild).toBeNull();

    rerender(
      <VerificationSection
        verification={{ status: "format_valid", reasons: [] }}
        running={true}
      />,
    );
    expect(container.firstChild).toBeNull();
  });

  it("displays localized Chinese reasons while keeping backend English detail in tooltip only", () => {
    render(
      <VerificationSection
        verification={{
          status: "unverified",
          reasons: [
            {
              code: "format_invalid",
              file: "broken.mzML",
              message: "missing closing </mzML> tag",
            },
            {
              code: "unchecked_type",
              file: "out.bin",
              message: "no format checker registered",
            },
          ],
        }}
      />,
    );
    expect(screen.getByTestId("verification-section")).toHaveTextContent("结果校验");
    const badge = screen.getByTestId("verification-badge");
    expect(badge).toHaveTextContent("未验证");
    expect(badge).toHaveAttribute("data-verification-status", "unverified");

    const list = screen.getByTestId("verification-reasons");
    expect(list).toHaveTextContent("broken.mzML 格式校验未通过");
    expect(list).toHaveTextContent("out.bin 暂无可用格式检查器");
    expect(list.textContent).not.toContain("missing closing");
    expect(list.textContent).not.toContain("no format checker registered");
    const items = list.querySelectorAll("li");
    expect(items[0].getAttribute("title")).toBe("missing closing </mzML> tag");
    expect(items[1].getAttribute("title")).toBe("no format checker registered");
  });

  it("displays English status badge and omits empty reasons list for format_valid", () => {
    window.localStorage.setItem(LANG_STORAGE_KEY, "en");
    render(
      <LangProvider>
        <VerificationSection verification={{ status: "format_valid", reasons: [] }} />
      </LangProvider>,
    );
    expect(screen.getByTestId("verification-section")).toHaveTextContent("Result verification");
    const badge = screen.getByTestId("verification-badge");
    expect(badge).toHaveTextContent("Format valid");
    expect(screen.queryByTestId("verification-reasons")).toBeNull();
  });
});
