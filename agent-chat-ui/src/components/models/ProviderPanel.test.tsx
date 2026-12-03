import { cleanup, fireEvent, render, screen, waitFor } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";
import type { Preset } from "@/lib/models";
import { ProviderPanel } from "./ProviderPanel";

vi.mock("@/i18n/models", () => ({ useModelsT: () => (key: string) => key }));

const ANTHROPIC_PRESET: Preset = {
  id: "anthropic",
  name: "Anthropic",
  family: "anthropic",
  protocol: "anthropic",
  provider: "anthropic",
  base_url: "https://api.anthropic.com",
  needs_key: true,
  icon: "anthropic",
  timeout: { connect: 10, idle: 240, total: 900 },
  models: [
    {
      id: "claude-haiku-5-5",
      name: "Claude Haiku",
      tool_call: true,
      reasoning: true,
      vision: true,
      context: 1_000_000,
      output: 32_000,
    },
  ],
};

afterEach(() => {
  cleanup();
});

describe("ProviderPanel protocol default timeouts", () => {
  it("applies per-protocol default idle timeouts when switching protocols and restores 240 for anthropic", async () => {
    const onSave = vi.fn(async () => {});
    render(
      <ProviderPanel
        role="main"
        record={undefined}
        presets={[ANTHROPIC_PRESET]}
        revision={1}
        onSave={onSave}
      />,
    );

    fireEvent.click(screen.getByRole("button", { name: "advanced" }));
    const protocolSelect = screen.getByLabelText("main protocolLabel");
    const connectInput = screen.getByLabelText("main timeoutConnect");
    const idleInput = screen.getByLabelText("main timeoutIdle");
    const totalInput = screen.getByLabelText("main timeoutTotal");

    expect(idleInput).toHaveValue(240);

    fireEvent.change(protocolSelect, { target: { value: "openai_compat" } });
    expect(connectInput).toHaveValue(10);
    expect(idleInput).toHaveValue(383);
    expect(totalInput).toHaveValue(900);
    fireEvent.click(screen.getByRole("button", { name: "save main" }));
    await waitFor(() => expect(onSave).toHaveBeenCalledTimes(1));
    expect(onSave).toHaveBeenLastCalledWith(
      "main",
      expect.objectContaining({
        protocol: "openai_compat",
        timeout: { connect: 10, idle: 383, total: 900 },
      }),
    );

    fireEvent.change(protocolSelect, { target: { value: "gemini" } });
    expect(connectInput).toHaveValue(10);
    expect(idleInput).toHaveValue(600);
    expect(totalInput).toHaveValue(900);
    fireEvent.click(screen.getByRole("button", { name: "save main" }));
    await waitFor(() => expect(onSave).toHaveBeenCalledTimes(2));
    expect(onSave).toHaveBeenLastCalledWith(
      "main",
      expect.objectContaining({
        protocol: "gemini",
        timeout: { connect: 10, idle: 600, total: 900 },
      }),
    );

    fireEvent.change(protocolSelect, { target: { value: "anthropic" } });
    expect(connectInput).toHaveValue(10);
    expect(idleInput).toHaveValue(240);
    expect(totalInput).toHaveValue(900);
    fireEvent.click(screen.getByRole("button", { name: "save main" }));
    await waitFor(() => expect(onSave).toHaveBeenCalledTimes(3));
    expect(onSave).toHaveBeenLastCalledWith(
      "main",
      expect.objectContaining({
        protocol: "anthropic",
        timeout: { connect: 10, idle: 240, total: 900 },
      }),
    );
  });
});
