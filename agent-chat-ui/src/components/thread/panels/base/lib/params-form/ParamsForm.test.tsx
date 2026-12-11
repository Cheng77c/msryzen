import { cleanup, fireEvent, render, screen } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";

import { LANG_STORAGE_KEY, LangProvider } from "@/i18n";
import { resetToolRegistry, schemaCache, type ToolDetail } from "@/lib/tool-registry/registry";
import { ParamsForm } from "./params-form";
import { __resetValidatorCachesForTests } from "../validators";

const USER_TOOL_DETAIL: ToolDetail = {
  name: "user-search",
  label: "User Search",
  summary: "custom search pack",
  family: ["bottom-up"],
  version: "1.0",
  origin: "user",
  available: true,
  unavailable_reason: null,
  multi_parent: "single",
  inputs: [],
  outputs: [],
  params_schema: {
    type: "object",
    properties: {
      threads: {
        type: "integer",
        default: 4,
        minimum: 1,
        maximum: 16,
        primary: true,
        description: "Worker threads",
      },
      fdr: {
        type: "number",
        default: 0.01,
        exclusiveMinimum: 0,
        maximum: 1,
        primary: true,
        description: "FDR threshold",
      },
      min_len: {
        type: "integer",
        default: 7,
        minimum: 1,
        description: "Minimum peptide length",
      },
      extra_cmdline: {
        type: "string",
        default: "",
        description: "Extra native CLI options",
      },
    },
    additionalProperties: false,
  },
  core_params: ["threads", "fdr"],
  escape_hatches: [{ param: "extra_cmdline", style: "argv" }],
};

afterEach(() => {
  cleanup();
  resetToolRegistry();
  __resetValidatorCachesForTests();
  window.localStorage.clear();
});

describe("ParamsForm", () => {
  it("shows only core parameters by default and toggles non-core parameters with i18n labels", () => {
    schemaCache.set("user-search", USER_TOOL_DETAIL);
    render(
      <LangProvider>
        <ParamsForm tool="user-search" initialParams={{}} mode="edit" />
      </LangProvider>,
    );

    expect(screen.getByLabelText(/threads/i)).toBeInTheDocument();
    expect(screen.getByLabelText(/fdr/i)).toBeInTheDocument();
    expect(screen.queryByLabelText(/min_len/i)).toBeNull();

    const toggle = screen.getByRole("button", { name: "显示全部参数" });
    expect(toggle).toHaveAttribute("aria-expanded", "false");
    fireEvent.click(toggle);

    expect(screen.getByLabelText(/min_len/i)).toBeInTheDocument();
    expect(screen.getByRole("button", { name: "只显示核心参数" })).toHaveAttribute(
      "aria-expanded",
      "true",
    );
  });

  it("renders English toggle and passthrough labels when lang is en", () => {
    window.localStorage.setItem(LANG_STORAGE_KEY, "en");
    schemaCache.set("user-search", USER_TOOL_DETAIL);
    render(
      <LangProvider>
        <ParamsForm tool="user-search" initialParams={{}} mode="edit" />
      </LangProvider>,
    );

    expect(screen.getByRole("button", { name: "Show all parameters" })).toBeInTheDocument();
    expect(screen.getByLabelText(/Native options/)).toBeInTheDocument();
    expect(
      screen.getByText(
        "Extra command-line options passed to the tool as is; protected options are rejected.",
      ),
    ).toBeInTheDocument();
  });

  it("binds passthrough textbox to escape_hatch param and displays backend rejection reason", () => {
    schemaCache.set("user-search", USER_TOOL_DETAIL);
    const onChange = vi.fn();
    render(
      <LangProvider>
        <ParamsForm
          tool="user-search"
          initialParams={{ threads: 4 }}
          mode="edit"
          onChange={onChange}
          errors={{
            extra_cmdline: "extra_cmdline 里的 '--testFDR' 对应 user-search 已声明的参数",
          }}
        />
      </LangProvider>,
    );

    // Escape hatch is rendered once as the passthrough textbox, not duplicated inside advanced params.
    const passthrough = screen.getByLabelText(/原生参数透传/) as HTMLTextAreaElement;
    expect(
      screen.getByText("直接传给工具的额外命令行参数；受保护的参数会被拒绝。"),
    ).toBeInTheDocument();
    expect(screen.getByRole("alert")).toHaveTextContent("--testFDR");

    fireEvent.change(passthrough, { target: { value: "--Cpos 1.0" } });
    const lastCall = onChange.mock.calls[onChange.mock.calls.length - 1];
    expect(lastCall[0]).toEqual({ threads: 4, extra_cmdline: "--Cpos 1.0" });
    expect(lastCall[1]).toBe(true);
  });

  it("reports min/max/exclusiveMinimum boundary violations and unknown parameters", () => {
    schemaCache.set("user-search", USER_TOOL_DETAIL);
    const onChange = vi.fn();
    render(
      <LangProvider>
        <ParamsForm
          tool="user-search"
          initialParams={{ threads: 32, fdr: 0, bogus_param: 1 }}
          mode="edit"
          onChange={onChange}
        />
      </LangProvider>,
    );

    const lastCall = onChange.mock.calls[onChange.mock.calls.length - 1];
    expect(lastCall[1]).toBe(false);
    const alerts = screen.getAllByRole("alert").map((el) => el.textContent ?? "");
    expect(alerts.some((t) => /16/.test(t))).toBe(true);
    expect(alerts.some((t) => /> 0|greater than 0|exclusive/i.test(t))).toBe(true);
    expect(alerts.some((t) => t.includes("bogus_param"))).toBe(true);
  });

  it("renders an explicit error state when registry schema is unavailable (no silent fallback)", () => {
    const onRetry = vi.fn();
    render(
      <LangProvider>
        <ParamsForm
          tool="toppic"
          initialParams={{}}
          mode="edit"
          schemaError="GET /api/tools/toppic → 503"
          onRetrySchema={onRetry}
        />
      </LangProvider>,
    );

    const alert = screen.getByTestId("params-schema-error");
    expect(alert).toHaveTextContent("GET /api/tools/toppic → 503");
    expect(screen.queryByLabelText(/threads/i)).toBeNull();
    fireEvent.click(screen.getByRole("button", { name: "重试" }));
    expect(onRetry).toHaveBeenCalledTimes(1);
  });

  it("hides the passthrough textbox when the tool declares no escape hatches", () => {
    schemaCache.set("no-hatch-tool", {
      ...USER_TOOL_DETAIL,
      name: "no-hatch-tool",
      params_schema: {
        type: "object",
        properties: {
          threads: {
            type: "integer",
            default: 4,
            minimum: 1,
            maximum: 16,
            primary: true,
            description: "Worker threads",
          },
        },
        additionalProperties: false,
      },
      core_params: ["threads"],
      escape_hatches: [],
    });
    const { unmount } = render(
      <LangProvider>
        <ParamsForm tool="no-hatch-tool" initialParams={{}} mode="edit" />
      </LangProvider>,
    );

    expect(screen.getByLabelText(/threads/i)).toBeInTheDocument();
    expect(screen.queryByLabelText(/原生参数透传/)).toBeNull();
    expect(document.querySelector('[data-section="passthrough"]')).toBeNull();
    unmount();

    // Omitted escape_hatches field also renders no passthrough section.
    const withoutField: ToolDetail = {
      ...USER_TOOL_DETAIL,
      name: "omitted-hatch-tool",
      escape_hatches: undefined,
    };
    schemaCache.set("omitted-hatch-tool", withoutField);
    render(
      <LangProvider>
        <ParamsForm tool="omitted-hatch-tool" initialParams={{}} mode="edit" />
      </LangProvider>,
    );
    expect(screen.queryByLabelText(/原生参数透传/)).toBeNull();
    expect(document.querySelector('[data-section="passthrough"]')).toBeNull();
  });
});
