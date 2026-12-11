import { cleanup, render, screen } from "@testing-library/react";
import { afterEach, describe, expect, it } from "vitest";

import { NodeCard, type NodeCardData } from "./NodeCard";

const cardData = (extra: Partial<NodeCardData> = {}): NodeCardData => ({
  step_id: "S1",
  family: "conversion",
  tool: "demo-step",
  toolLabel: "Demo Step",
  paramsCount: 1,
  dimmed: false,
  selected: false,
  dataMissing: false,
  runStatus: "COMPLETED",
  ...extra,
});

const color = { bg: "#eef0f3", border: "#6a737e" };

afterEach(() => {
  cleanup();
});

describe("NodeCard verification badge", () => {
  it("renders localized verification badge for format_valid without noisy English text", () => {
    const { container } = render(
      <NodeCard
        data={cardData({
          verification: { status: "format_valid", reasons: [] },
        })}
        familyColor={color}
      />,
    );
    const badge = screen.getByTestId("wb-card-verification-S1");
    expect(badge).toHaveTextContent("格式有效");
    expect(badge).toHaveAttribute("data-verification-status", "format_valid");
    expect(badge.getAttribute("title")).toBe("格式有效");
    expect(screen.queryByTestId("wb-card-verification-reason-S1")).toBeNull();
    expect(container.querySelectorAll('[data-testid^="bu-node-"]')).toHaveLength(2);
    expect(container.querySelectorAll('[data-testid^="wb-card-verification-"]')).toHaveLength(1);
  });

  it("renders localized Chinese reason inline and keeps raw English detail only in title", () => {
    render(
      <NodeCard
        data={cardData({
          verification: {
            status: "unverified",
            reasons: [
              {
                code: "format_invalid",
                file: "broken.mzML",
                message: "missing closing </mzML> tag",
              },
            ],
          },
        })}
        familyColor={color}
      />,
    );
    const badge = screen.getByTestId("wb-card-verification-S1");
    expect(badge).toHaveTextContent("未验证");
    expect(badge).toHaveAttribute("data-verification-status", "unverified");
    expect(badge.getAttribute("title")).toContain("broken.mzML 格式校验未通过");
    expect(badge.getAttribute("title")).toContain("missing closing </mzML> tag");

    const reason = screen.getByTestId("wb-card-verification-reason-S1");
    expect(reason).toHaveTextContent("broken.mzML 格式校验未通过");
    expect(reason.textContent).not.toContain("missing closing");
    expect(reason.getAttribute("title")).toContain("missing closing </mzML> tag");
  });

  it("renders English badge and reason text when lang='en' is passed without provider", () => {
    render(
      <NodeCard
        data={cardData({
          lang: "en",
          verification: {
            status: "unverified",
            reasons: [
              {
                code: "format_invalid",
                file: "broken.mzML",
                message: "missing closing </mzML> tag",
              },
            ],
          },
        })}
        familyColor={color}
      />,
    );
    const badge = screen.getByTestId("wb-card-verification-S1");
    expect(badge).toHaveTextContent("Unverified");
    expect(badge.textContent).not.toMatch(/[\u4e00-\u9fff]/);
    const reason = screen.getByTestId("wb-card-verification-reason-S1");
    expect(reason).toHaveTextContent("broken.mzML failed format validation");
    expect(reason.textContent).not.toMatch(/[\u4e00-\u9fff]/);
  });

  it("omits verification badge while node is not completed", () => {
    render(
      <NodeCard
        data={cardData({
          runStatus: "RUNNING",
          verification: { status: "format_valid", reasons: [] },
        })}
        familyColor={color}
      />,
    );
    expect(screen.queryByTestId("wb-card-verification-S1")).toBeNull();
  });
});
