import { cleanup, fireEvent, render, screen, waitFor } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";

import { LangProvider } from "@/i18n";
import { ViewerHubButton } from "./ViewerHubButton";

afterEach(() => {
  cleanup();
  vi.unstubAllGlobals();
  window.localStorage.clear();
});

const json = (b: unknown, status = 200) =>
  new Response(JSON.stringify(b), {
    status,
    headers: { "content-type": "application/json" },
  });

describe("ViewerHubButton", () => {
  it("renders button with recipe badge when online and opens datasets_url", async () => {
    const opened = vi.fn();
    vi.stubGlobal("open", opened);
    vi.stubGlobal(
      "fetch",
      vi.fn(async () =>
        json({
          available: true,
          datasets_url: "https://viewer.example.org/datasets",
          agent_import_enabled: true,
          recipe_count: 3,
        }),
      ),
    );
    render(
      <LangProvider>
        <ViewerHubButton />
      </LangProvider>,
    );
    const btn = await screen.findByTestId("viewer-hub-button");
    expect(btn).not.toBeDisabled();
    expect(screen.getByTestId("viewer-hub-badge")).toHaveTextContent("3");
    fireEvent.click(btn);
    expect(opened).toHaveBeenCalledWith(
      "https://viewer.example.org/datasets",
      "_blank",
      "noopener,noreferrer",
    );
  });

  it("renders disabled button with when-available explanation when viewer reports available=false", async () => {
    vi.stubGlobal(
      "fetch",
      vi.fn(async () =>
        json({
          available: false,
          datasets_url: "https://viewer.example.org/datasets",
          agent_import_enabled: false,
          recipe_count: 0,
        }),
      ),
    );
    const { container } = render(
      <LangProvider>
        <ViewerHubButton />
      </LangProvider>,
    );
    const btn = await screen.findByTestId("viewer-hub-button");
    expect(btn).toBeDisabled();
    expect(btn).toHaveAttribute("aria-label", expect.stringContaining("可用"));
    expect(container.querySelector("[title*='接入独立可视化服务后可用']")).not.toBeNull();

    cleanup();
    window.localStorage.setItem("td.lang", "en");
    const { container: enContainer } = render(
      <LangProvider>
        <ViewerHubButton />
      </LangProvider>,
    );
    const enBtn = await screen.findByTestId("viewer-hub-button");
    expect(enBtn).toBeDisabled();
    expect(enBtn).toHaveAttribute(
      "aria-label",
      expect.stringContaining("available when"),
    );
    expect(
      enContainer.querySelector("[title*='standalone visualization service is connected']"),
    ).not.toBeNull();
  });

  it("renders nothing cleanly when fetch fails or returns non-hub payload", async () => {
    vi.stubGlobal("fetch", vi.fn(async () => Promise.reject(new Error("offline"))));
    render(
      <LangProvider>
        <ViewerHubButton />
      </LangProvider>,
    );
    await waitFor(() => expect(screen.queryByTestId("viewer-hub-button")).toBeNull());
  });
});
