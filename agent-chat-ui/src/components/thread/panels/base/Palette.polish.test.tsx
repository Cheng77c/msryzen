import { cleanup, fireEvent, render, screen } from "@testing-library/react";
import { afterEach, expect, it, vi } from "vitest";
import { Palette } from "./Palette";
import type { PanelPlugin } from "./types";

afterEach(cleanup);

const plugin = {
  palette: {
    tools: [
      { id: "convert", label: "Convert spectra", family: "convert" },
      { id: "custom", label: "Custom analysis", family: "workspace-family" },
    ],
  },
} as unknown as PanelPlugin;

it("keeps tools with a new family when the host supplies a preferred order", () => {
  const add = vi.fn();
  render(
    <Palette
      plugin={plugin}
      familyOrder={["convert"]}
      onAddTool={add}
    />,
  );
  fireEvent.keyDown(screen.getByRole("button", { name: "Custom analysis" }), {
    key: "Enter",
  });
  expect(add).toHaveBeenCalledWith("custom");
});

it("reveals matches in collapsed families during a search and restores the collapse afterwards", () => {
  const view = render(<Palette plugin={plugin} />);
  fireEvent.click(screen.getAllByRole("button", { expanded: true })[0]);
  expect(screen.queryByText("Convert spectra")).toBeNull();
  view.rerender(
    <Palette
      plugin={plugin}
      searching
    />,
  );
  expect(screen.getByText("Convert spectra")).toBeVisible();
  view.rerender(
    <Palette
      plugin={plugin}
      searching={false}
    />,
  );
  expect(screen.queryByText("Convert spectra")).toBeNull();
});
