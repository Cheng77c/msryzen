import { afterEach, describe, expect, it, vi, beforeEach } from "vitest";
import { act, cleanup, render, screen, fireEvent } from "@testing-library/react";
import { Interrupt } from "@langchain/langgraph-sdk";
import { LANG_STORAGE_KEY, LangProvider } from "@/i18n";
import { ApprovalInterruptValue } from "@/lib/params-review-interrupt";
import {
  loadRegistry,
  resetToolRegistry,
  type RegistryTool,
} from "@/lib/tool-registry/registry";
import { ApprovalForm } from "./approval-form";

const submit = vi.fn();
vi.mock("@/providers/Stream", () => ({
  useStreamContext: () => ({ submit }),
}));

function makeInterrupt(
  value: ApprovalInterruptValue,
): Interrupt<ApprovalInterruptValue> {
  return { value } as Interrupt<ApprovalInterruptValue>;
}

beforeEach(() => submit.mockClear());

describe("ApprovalForm — register_toolpack", () => {
  const HAN = /[㐀-䶿一-鿿豈-﫿]/;
  const iv: ApprovalInterruptValue = {
    approval_id: "appr-reg",
    action: "register_toolpack",
    tool_names: ["register_toolpack"],
    rationale: "",
    permission: {
      reason: "register_toolpack 对所有对话生效，每次都需确认",
      tool: "register_toolpack",
    },
    params: { path: "toolpacks/msgfplus" },
    toolpack: {
      name: "msgfplus",
      label: "MS-GF+",
      version: "2024.03.26",
      family: ["bottom-up", "search-engine"],
      params_count: 7,
      inputs: [
        { role: "spectra", extensions: [".mzML"] },
        { role: "database", extensions: [".fasta"] },
      ],
      outputs: ["*.mzid"],
      has_example: true,
      available: true,
      path: "toolpacks/msgfplus",
      scope: "global",
    },
  };

  afterEach(() => {
    cleanup();
    window.localStorage.clear();
  });

  it("shows what becomes global, in Chinese by default", () => {
    render(<ApprovalForm interrupt={makeInterrupt(iv)} />);
    expect(screen.getByText("注册全局工具 MS-GF+")).toBeInTheDocument();
    expect(screen.getByText("msgfplus")).toBeInTheDocument();
    expect(screen.getByText("2024.03.26")).toBeInTheDocument();
    expect(screen.getByText("spectra (.mzML)、database (.fasta)")).toBeInTheDocument();
    expect(screen.getByText("*.mzid")).toBeInTheDocument();
    expect(screen.getByText("所有对话")).toBeInTheDocument();
    expect(screen.getByText("批准并注册")).toBeInTheDocument();
    // the backend's reason is never shown
    expect(screen.queryByText(/每次都需确认/)).not.toBeInTheDocument();
  });

  it("says a demo registration stays in this conversation", () => {
    const session = { ...iv, toolpack: { ...iv.toolpack!, scope: "session" as const } };
    render(<ApprovalForm interrupt={makeInterrupt(session)} />);
    expect(screen.getByText("仅本会话")).toBeInTheDocument();
    expect(screen.queryByText("所有对话")).not.toBeInTheDocument();
  });

  it("says This conversation only for a session registration in English", async () => {
    window.localStorage.setItem(LANG_STORAGE_KEY, "en");
    const session = { ...iv, toolpack: { ...iv.toolpack!, scope: "session" as const } };
    render(
      <LangProvider>
        <ApprovalForm interrupt={makeInterrupt(session)} />
      </LangProvider>,
    );
    expect(await screen.findByText("This conversation only")).toBeInTheDocument();
    expect(screen.queryByText("All conversations")).not.toBeInTheDocument();
  });

  it("has no Chinese at all in the English interface", async () => {
    window.localStorage.setItem(LANG_STORAGE_KEY, "en");
    const { container } = render(
      <LangProvider>
        <ApprovalForm interrupt={makeInterrupt(iv)} />
      </LangProvider>,
    );
    expect(await screen.findByText("Approve and register")).toBeInTheDocument();
    expect(screen.getByText("Register MS-GF+ as a global tool")).toBeInTheDocument();
    expect(screen.getByText("All conversations")).toBeInTheDocument();
    expect(screen.getByText("Included")).toBeInTheDocument();
    expect(screen.getByText(/the example data are run first/)).toBeInTheDocument();
    expect(screen.getByText("spectra (.mzML), database (.fasta)")).toBeInTheDocument();
    expect(HAN.test(container.textContent ?? "")).toBe(false);
  });

  it("without the structured detail still shows no backend reason", async () => {
    window.localStorage.setItem(LANG_STORAGE_KEY, "en");
    const { container } = render(
      <LangProvider>
        <ApprovalForm interrupt={makeInterrupt({ ...iv, toolpack: undefined })} />
      </LangProvider>,
    );
    expect(await screen.findByText("Register a global tool")).toBeInTheDocument();
    expect(HAN.test(container.textContent ?? "")).toBe(false);
  });
});

describe("ApprovalForm — cancel_workflow", () => {
  const HAN = /[㐀-䶿一-鿿豈-﫿]/;
  const iv: ApprovalInterruptValue = {
    approval_id: "appr-cancel",
    action: "cancel_workflow",
    tool_names: ["run_workflow"],
    rationale: "",
    cancel_target: { target: "job_group", id: "bee0aa71a395" },
  };

  afterEach(() => {
    cleanup();
    window.localStorage.clear();
  });

  it("is a stop card, not a run card", () => {
    render(<ApprovalForm interrupt={makeInterrupt(iv)} />);
    expect(screen.getByText("停止整组运行")).toBeInTheDocument();
    expect(screen.getByText("bee0aa71a395")).toBeInTheDocument();
    expect(screen.getByText("批准并停止")).toBeInTheDocument();
    expect(screen.getByText("整组运行")).toBeInTheDocument();
    expect(screen.queryByText(/运行流程/)).not.toBeInTheDocument();
    expect(screen.queryByText("批准并运行")).not.toBeInTheDocument();
    expect(screen.queryByText("将提交任务")).not.toBeInTheDocument();
  });

  it("reads in English with no Chinese and no run wording", async () => {
    window.localStorage.setItem(LANG_STORAGE_KEY, "en");
    const { container } = render(
      <LangProvider>
        <ApprovalForm
          interrupt={makeInterrupt({
            ...iv,
            cancel_target: { target: "node", id: "search" },
          })}
        />
      </LangProvider>,
    );
    expect(await screen.findByText("Approve and stop")).toBeInTheDocument();
    expect(screen.getByText("Stop step")).toBeInTheDocument();
    expect(screen.getByText("This step only")).toBeInTheDocument();
    expect(screen.queryByText(/Run the workflow/)).not.toBeInTheDocument();
    expect(screen.queryByText(/A task will be submitted/)).not.toBeInTheDocument();
    expect(HAN.test(container.textContent ?? "")).toBe(false);
  });

  it("still renders an older cancel payload under action run_workflow as a stop card", () => {
    render(
      <ApprovalForm
        interrupt={makeInterrupt({ ...iv, action: "run_workflow" })}
      />,
    );
    expect(screen.getByText("批准并停止")).toBeInTheDocument();
    expect(screen.queryByText("批准并运行")).not.toBeInTheDocument();
  });
});

describe("ApprovalForm — fallback & actions", () => {
  it("falls back to rationale when no structured detail", () => {
    const iv: ApprovalInterruptValue = {
      approval_id: "appr-3",
      action: "permission",
      tool_names: ["expose_workspace_file"],
      rationale: "需要提权访问文件",
      permission: { category: "filesystem", reason: "需要提权访问文件" },
    };
    render(<ApprovalForm interrupt={makeInterrupt(iv)} />);
    expect(screen.getByText("需要提权访问文件")).toBeInTheDocument();
    expect(screen.getByText("批准")).toBeInTheDocument();
  });

  it("shows the call params (and a friendly label) for a permission gate", () => {
    const iv: ApprovalInterruptValue = {
      approval_id: "appr-6",
      action: "permission",
      tool_names: ["start_autosearch"],
      rationale: "start_autosearch 高危，自动模式下仍需确认",
      permission: {
        category: "risk:start_autosearch",
        reason: "start_autosearch 高危，自动模式下仍需确认",
        tool: "start_autosearch",
      },
      params: {
        dataset_path: "/share/jubao/.../topfd/st_1_ms2.msalign",
        fasta_path: "/share/jubao/.../uniprot-st.fasta",
        goal_value: 99999,
        max_cycles: null,
      },
    };
    render(<ApprovalForm interrupt={makeInterrupt(iv)} />);
    // friendly label in the header — never the raw function name
    expect(screen.getByText(/AutoSearch/)).toBeInTheDocument();
    expect(screen.queryByText(/start_autosearch/)).not.toBeInTheDocument();
    // the substance: what is actually being run
    expect(screen.getByText("dataset_path")).toBeInTheDocument();
    expect(screen.getByText("fasta_path")).toBeInTheDocument();
    expect(screen.getByText("goal_value")).toBeInTheDocument();
    // null-valued args are dropped
    expect(screen.queryByText("max_cycles")).not.toBeInTheDocument();
  });

  it("does not crash when structured detail is missing for an unknown action", () => {
    const iv: ApprovalInterruptValue = {
      approval_id: "appr-4",
      action: "custom_action",
      tool_names: ["write_file"],
      rationale: "需要确认该操作",
    };
    expect(() =>
      render(<ApprovalForm interrupt={makeInterrupt(iv)} />),
    ).not.toThrow();
    expect(screen.getByText("需要确认该操作")).toBeInTheDocument();
  });

  it("resumes with approved + approval_id on confirm and reject", () => {
    const iv: ApprovalInterruptValue = {
      approval_id: "appr-5",
      action: "permission",
      tool_names: ["x"],
      rationale: "r",
      permission: { reason: "r" },
    };
    render(<ApprovalForm interrupt={makeInterrupt(iv)} />);

    fireEvent.click(screen.getByText("批准"));
    expect(submit).toHaveBeenCalledTimes(1);
    expect(submit).toHaveBeenCalledWith(
      {},
      { command: { resume: { approved: true, approval_id: "appr-5" } } },
    );
  });

  it("humanizes python_kernel labels, hides raw action exec, and preserves multiline code", async () => {
    const multilineCode = [
      "import pandas as pd",
      "path = '/w/demo/walk3_small.csv'",
      "df = pd.read_csv(path)",
      "print(df['value'].mean())",
    ].join("\n");
    const iv: ApprovalInterruptValue = {
      approval_id: "appr-pk-1",
      action: "permission",
      tool_names: ["python_kernel"],
      rationale: "python_kernel 需审批",
      permission: {
        category: "op:python_kernel.exec",
        reason: "python_kernel 需审批",
        tool: "python_kernel",
        code: "needs_approval",
        args: { tool: "python_kernel" },
      },
      params: { action: "exec", code: multilineCode },
    };

    const { container } = render(<ApprovalForm interrupt={makeInterrupt(iv)} />);
    expect(screen.getByText("请求执行 Python")).toBeInTheDocument();
    expect(screen.getByText("操作")).toBeInTheDocument();
    expect(screen.getByText("执行代码")).toBeInTheDocument();
    expect(screen.getByText("代码")).toBeInTheDocument();
    expect(screen.getByText("Python 需审批")).toBeInTheDocument();
    expect(container.textContent).not.toContain("python_kernel");
    expect(screen.queryByText("exec")).not.toBeInTheDocument();
    expect(screen.queryByText("action")).not.toBeInTheDocument();
    const codeNode = container.querySelector("dd.font-mono.whitespace-pre-wrap");
    expect(codeNode).not.toBeNull();
    expect(codeNode?.textContent).toBe(multilineCode);

    cleanup();
    window.localStorage.setItem(LANG_STORAGE_KEY, "en");
    const { container: enContainer } = render(
      <LangProvider>
        <ApprovalForm interrupt={makeInterrupt(iv)} />
      </LangProvider>,
    );
    expect(await screen.findByText("Requests to run Python")).toBeInTheDocument();
    expect(screen.getByText("Operation")).toBeInTheDocument();
    expect(screen.getByText("Execute code")).toBeInTheDocument();
    expect(screen.getByText("Code")).toBeInTheDocument();
    expect(screen.getByText("Python needs approval")).toBeInTheDocument();
    expect(enContainer.textContent).not.toContain("python_kernel");
    expect(screen.queryByText("exec")).not.toBeInTheDocument();
  });

  it("humanizes python_kernel reset and terminal approval cards", () => {
    const resetIv: ApprovalInterruptValue = {
      approval_id: "appr-pk-reset",
      action: "permission",
      tool_names: ["python_kernel"],
      rationale: "python_kernel 需审批",
      permission: {
        tool: "python_kernel",
        code: "needs_approval",
        args: { tool: "python_kernel" },
      },
      params: { action: "reset" },
    };
    render(<ApprovalForm interrupt={makeInterrupt(resetIv)} />);
    expect(screen.getByText("请求执行 Python")).toBeInTheDocument();
    expect(screen.getByText("重置环境")).toBeInTheDocument();
    cleanup();

    const termIv: ApprovalInterruptValue = {
      approval_id: "appr-term-1",
      action: "permission",
      tool_names: ["terminal"],
      rationale: "terminal 需审批",
      permission: {
        tool: "terminal",
        code: "needs_approval",
        args: { tool: "terminal" },
      },
      params: { action: "write", text: "ls -la\n" },
    };
    const { container } = render(<ApprovalForm interrupt={makeInterrupt(termIv)} />);
    expect(screen.getByText("请求执行 终端会话")).toBeInTheDocument();
    expect(screen.getByText("发送输入")).toBeInTheDocument();
    expect(screen.getByText("输入内容")).toBeInTheDocument();
    expect(screen.getByText("终端会话 需审批")).toBeInTheDocument();
    expect(container.textContent).not.toContain("terminal 需审批");
  });

  describe("P2-1: permission note grammar vs noun-mapped tools", () => {
    afterEach(() => {
      cleanup();
      window.localStorage.removeItem(LANG_STORAGE_KEY);
    });

    it("keeps 4da06d49 permission notes for verb-phrase tools in zh and en while keeping friendly headers", async () => {
      const cases: Array<{
        iv: ApprovalInterruptValue;
        zhHeader: string;
        enHeader: string;
        zhNote: string;
        enNote: string;
        zhBad: string;
        enBad: string;
      }> = [
        {
          iv: {
            approval_id: "appr-wf-1",
            action: "permission",
            tool_names: ["write_file"],
            rationale: "write_file 将覆盖已有文件 raw/sample.txt，需确认",
            permission: {
              reason: "write_file 将覆盖已有文件 raw/sample.txt，需确认",
              tool: "write_file",
              code: "overwrite_file",
              args: { tool: "write_file", path: "raw/sample.txt" },
            },
            params: { path: "raw/sample.txt", content: "hi" },
          },
          zhHeader: "写入文件",
          enHeader: "Write a file",
          zhNote: "write_file 将覆盖已有文件 raw/sample.txt，需确认",
          enNote: "write_file needs confirmation to overwrite the existing file raw/sample.txt",
          zhBad: "写入文件 将覆盖",
          enBad: "Write a file needs confirmation",
        },
        {
          iv: {
            approval_id: "appr-vi-1",
            action: "permission",
            tool_names: ["view_image"],
            rationale: "view_image 读取项目文件夹外的路径 /shared/qc.png；批准后本对话内可读取 /shared",
            permission: {
              reason: "view_image 读取项目文件夹外的路径 /shared/qc.png；批准后本对话内可读取 /shared",
              tool: "view_image",
              code: "outside_workspace_read",
              args: { tool: "view_image", path: "/shared/qc.png", scope: "/shared" },
            },
            params: { path: "/shared/qc.png" },
          },
          zhHeader: "查看图像",
          enHeader: "View an image",
          zhNote: "view_image 读取项目文件夹外的路径 /shared/qc.png；批准后本对话内可读取 /shared",
          enNote: "view_image reads /shared/qc.png, outside the project folder; once approved, /shared stays readable for this conversation",
          zhBad: "查看图像 读取",
          enBad: "View an image reads",
        },
        {
          iv: {
            approval_id: "appr-rw-1",
            action: "permission",
            tool_names: ["run_workflow"],
            rationale: "run_workflow 需审批",
            permission: {
              reason: "run_workflow 需审批",
              tool: "run_workflow",
              code: "needs_approval",
              args: { tool: "run_workflow" },
            },
            params: { description: "demo" },
          },
          zhHeader: "运行流程",
          enHeader: "Run the workflow",
          zhNote: "run_workflow 需审批",
          enNote: "run_workflow needs approval",
          zhBad: "运行流程 需审批",
          enBad: "Run the workflow needs approval",
        },
      ];

      for (const c of cases) {
        window.localStorage.setItem(LANG_STORAGE_KEY, "zh");
        const { container: zhC } = render(
          <LangProvider>
            <ApprovalForm interrupt={makeInterrupt(c.iv)} />
          </LangProvider>,
        );
        expect(await screen.findByText(c.zhHeader)).toBeInTheDocument();
        expect(screen.getByText(c.zhNote)).toBeInTheDocument();
        expect(zhC.textContent).not.toContain(c.zhBad);
        cleanup();

        window.localStorage.setItem(LANG_STORAGE_KEY, "en");
        const { container: enC } = render(
          <LangProvider>
            <ApprovalForm interrupt={makeInterrupt(c.iv)} />
          </LangProvider>,
        );
        expect(await screen.findByText(c.enHeader)).toBeInTheDocument();
        expect(screen.getByText(c.enNote)).toBeInTheDocument();
        expect(enC.textContent).not.toContain(c.enBad);
        cleanup();
      }
    });

    it("humanizes terminal.write every_call permission note without leaking terminal.write", async () => {
      const iv: ApprovalInterruptValue = {
        approval_id: "appr-tw-1",
        action: "permission",
        tool_names: ["terminal"],
        rationale: "terminal.write 对所有对话生效，每次都需确认",
        permission: {
          reason: "terminal.write 对所有对话生效，每次都需确认",
          tool: "terminal",
          code: "every_call",
          args: { tool: "terminal.write" },
        },
        params: { action: "write", text: "ls\n" },
      };

      window.localStorage.setItem(LANG_STORAGE_KEY, "zh");
      const { container: zhC } = render(
        <LangProvider>
          <ApprovalForm interrupt={makeInterrupt(iv)} />
        </LangProvider>,
      );
      expect(await screen.findByText("请求执行 终端会话")).toBeInTheDocument();
      expect(screen.getByText("发送输入")).toBeInTheDocument();
      expect(screen.getByText("终端写入 对所有对话生效，每次都需确认")).toBeInTheDocument();
      expect(zhC.textContent).not.toContain("terminal.write");
      cleanup();

      window.localStorage.setItem(LANG_STORAGE_KEY, "en");
      const { container: enC } = render(
        <LangProvider>
          <ApprovalForm interrupt={makeInterrupt(iv)} />
        </LangProvider>,
      );
      expect(await screen.findByText("Requests to run Terminal")).toBeInTheDocument();
      expect(screen.getByText("Send input")).toBeInTheDocument();
      expect(
        screen.getByText("Terminal input takes effect in every conversation, so each call needs confirmation"),
      ).toBeInTheDocument();
      expect(enC.textContent).not.toContain("terminal.write");
    });
  });
});

describe("ApprovalForm — preset issuance", () => {
  const issuance = {
    id: "my-flow", scope: "workspace", kind: "workflow_template", label: "闭式流程",
    description: "两步闭式检索", overwrite: false, run_id: "node-77", validation: "workflow_completed",
    verified_at: "2026-09-10T10:00:00Z",
    metrics: [{ id: "psm", value: 9000, constraint: null, constraint_label: "无约束口径" }],
    unconstrained: true,
    slots: [{ step_id: "search", kind: "param", name: "database_path" }],
  };
  const iv = (over: Record<string, unknown> = {}) =>
    ({
      approval_id: "appr-p1", action: "edit_workflow", tool_names: ["edit_workflow"], rationale: "",
      workflow_edit: { tab_id: "tab-1", new_tab: false, ops: [], preset_issuance: { ...issuance, ...over } },
    }) as unknown as ApprovalInterruptValue;

  afterEach(() => {
    cleanup();
    window.localStorage.clear();
  });

  it("renders a dedicated card with name, scope, run id and the unconstrained marker", () => {
    render(<ApprovalForm interrupt={makeInterrupt(iv())} />);
    expect(screen.getByTestId("preset-issuance")).toBeInTheDocument();
    expect(screen.getByText("my-flow")).toBeInTheDocument();
    expect(screen.getByText("闭式流程")).toBeInTheDocument();
    expect(screen.getByText("本工作区")).toBeInTheDocument();
    expect(screen.getByText("node-77")).toBeInTheDocument();
    expect(screen.getByTestId("preset-issuance-unconstrained")).toHaveTextContent("无约束口径");
    expect(screen.getByText("批准签发")).toBeInTheDocument();
  });

  it("shows the constraint instead of the marker for a constrained metric, and the global scope", () => {
    const constrained = iv({
      scope: "global", unconstrained: false,
      metrics: [{ id: "psm", value: 9000, constraint: { fdr: 0.01 }, constraint_label: "1% FDR" }],
    });
    render(<ApprovalForm interrupt={makeInterrupt(constrained)} />);
    expect(screen.queryByTestId("preset-issuance-unconstrained")).toBeNull();
    expect(screen.getByText("1% FDR")).toBeInTheDocument();
    expect(screen.getByText("全局")).toBeInTheDocument();
  });

  it("warns that an existing template will be overwritten", () => {
    render(<ApprovalForm interrupt={makeInterrupt(iv({ overwrite: true }))} />);
    expect(screen.getByTestId("preset-issuance-overwrite")).toBeInTheDocument();
  });

  it("approves through the usual resume command", () => {
    render(<ApprovalForm interrupt={makeInterrupt(iv())} />);
    fireEvent.click(screen.getByTestId("approval-approve"));
    expect(submit).toHaveBeenCalledWith(
      {}, { command: { resume: { approved: true, approval_id: "appr-p1" } } },
    );
  });

  it("leaves an edit_workflow card without a preset_issuance on the generic body", () => {
    const plain = {
      approval_id: "appr-p2", action: "edit_workflow", tool_names: ["edit_workflow"], rationale: "",
      workflow_edit: { ops: [] },
    } as unknown as ApprovalInterruptValue;
    render(<ApprovalForm interrupt={makeInterrupt(plain)} />);
    expect(screen.queryByTestId("preset-issuance")).toBeNull();
  });
});

describe("ApprovalForm — non-blank display contract", () => {
  const HAN = /[㐀-䶿一-鿿豈-﫿]/;

  afterEach(() => {
    cleanup();
    window.localStorage.clear();
  });

  it("renders structured workflow_edit body with target tab, ops, step delta, and preflight issues", async () => {
    const iv = {
      approval_id: "appr-we-1",
      action: "edit_workflow",
      tool_names: ["edit_workflow"],
      rationale: "",
      workflow_edit: {
        tab_id: "tab-alpha",
        new_tab: false,
        ops: [
          { op: "remove_step", step_id: "convert" },
          { op: "set_params", step_id: "search", changed: ["threads"] },
        ],
        before: { steps: ["convert", "db", "search"], edges: [] },
        after: { steps: ["db", "search"], edges: [] },
        preflight: {
          valid: false,
          errors: [{ code: "MISSING_INPUT", field: "steps.search", message: "spectra input is missing" }],
          warnings: [{ code: "PARAM_OVERRIDE", field: "steps.search.params", message: "database_path overridden" }],
        },
      },
    } as unknown as ApprovalInterruptValue;

    const { container } = render(<ApprovalForm interrupt={makeInterrupt(iv)} />);
    const body = container.querySelector(".border-t.border-line.px-4.py-3");
    expect(body).not.toBeNull();
    expect((body?.textContent ?? "").trim().length).toBeGreaterThan(0);
    expect(screen.getByTestId("workflow-edit-body")).toBeInTheDocument();
    expect(screen.getByText("tab-alpha")).toBeInTheDocument();
    expect(screen.getByText("convert")).toBeInTheDocument();
    expect(screen.getByText(/3\s*→\s*2/)).toBeInTheDocument();
    expect(screen.getByTestId("workflow-edit-errors")).toHaveTextContent("spectra input is missing");
    expect(screen.getByTestId("workflow-edit-warnings")).toHaveTextContent("database_path overridden");
    cleanup();

    window.localStorage.setItem(LANG_STORAGE_KEY, "en");
    const { container: enContainer } = render(
      <LangProvider>
        <ApprovalForm interrupt={makeInterrupt(iv)} />
      </LangProvider>,
    );
    expect(await screen.findByTestId("workflow-edit-body")).toBeInTheDocument();
    expect(HAN.test(enContainer.textContent ?? "")).toBe(false);
  });

  it("renders non-blank cancel body for whole-graph cancel when target is absent", async () => {
    const iv: ApprovalInterruptValue = {
      approval_id: "appr-cancel-whole",
      action: "cancel_workflow",
      tool_names: ["run_workflow"],
      rationale: "",
      cancel_target: { target: null, id: "run-9981" },
    };

    const { container } = render(<ApprovalForm interrupt={makeInterrupt(iv)} />);
    const body = container.querySelector(".border-t.border-line.px-4.py-3");
    expect(body).not.toBeNull();
    expect((body?.textContent ?? "").trim().length).toBeGreaterThan(0);
    expect(screen.getByText("run-9981")).toBeInTheDocument();
    cleanup();

    window.localStorage.setItem(LANG_STORAGE_KEY, "en");
    const { container: enContainer } = render(
      <LangProvider>
        <ApprovalForm interrupt={makeInterrupt(iv)} />
      </LangProvider>,
    );
    expect(await screen.findByText("run-9981")).toBeInTheDocument();
    const enBody = enContainer.querySelector(".border-t.border-line.px-4.py-3");
    expect((enBody?.textContent ?? "").trim().length).toBeGreaterThan(0);
    expect(HAN.test(enContainer.textContent ?? "")).toBe(false);
  });

  it("renders non-blank fallback body when action is unknown and params/rationale are empty", async () => {
    const iv: ApprovalInterruptValue = {
      approval_id: "appr-fallback-empty",
      action: "unknown_action",
      tool_names: ["write_file"],
      rationale: "",
    };

    const { container } = render(<ApprovalForm interrupt={makeInterrupt(iv)} />);
    const body = container.querySelector(".border-t.border-line.px-4.py-3");
    expect(body).not.toBeNull();
    expect((body?.textContent ?? "").trim().length).toBeGreaterThan(0);
    expect(screen.getByTestId("permission-fallback")).toBeInTheDocument();
    cleanup();

    window.localStorage.setItem(LANG_STORAGE_KEY, "en");
    const { container: enContainer } = render(
      <LangProvider>
        <ApprovalForm interrupt={makeInterrupt(iv)} />
      </LangProvider>,
    );
    expect(await screen.findByTestId("permission-fallback")).toBeInTheDocument();
    expect(HAN.test(enContainer.textContent ?? "")).toBe(false);
  });

  it("highlights risky sub-command and reason in compound bash approvals while preserving full command", async () => {
    const fullCmd = "ls -la && rm -rf build && echo done";
    const iv = {
      approval_id: "appr-bash-compound",
      action: "permission",
      tool_names: ["bash"],
      rationale: "`rm -rf build`：删除目录需确认",
      permission: {
        category: "bash:rm:rm",
        reason: "`rm -rf build`：删除目录需确认",
        tool: "bash",
        code: "bash_command",
        args: { command: "rm -rf build", detail: "删除目录需确认" },
      },
      params: { commands: fullCmd },
      bash: {
        parsed: true,
        reason: "删除目录需确认",
        commands: [
          { text: "ls -la", rule_id: "ls", decision: "allow", justification: "只读列目录" },
          { text: "rm -rf build", rule_id: "rm", decision: "ask", justification: "删除目录需确认" },
          { text: "echo done", rule_id: "echo", decision: "allow", justification: "纯输出" },
        ],
      },
    } as unknown as ApprovalInterruptValue;

    render(<ApprovalForm interrupt={makeInterrupt(iv)} />);
    const flagged = screen.getByTestId("bash-flagged-commands");
    expect(flagged).toHaveTextContent("rm -rf build");
    expect(flagged).toHaveTextContent("删除目录需确认");
    expect(flagged).not.toHaveTextContent("ls -la");
    expect(screen.getByText(fullCmd)).toBeInTheDocument();
    cleanup();

    window.localStorage.setItem(LANG_STORAGE_KEY, "en");
    const { container: enContainer } = render(
      <LangProvider>
        <ApprovalForm interrupt={makeInterrupt(iv)} />
      </LangProvider>,
    );
    const enFlagged = await screen.findByTestId("bash-flagged-commands");
    expect(enFlagged).toHaveTextContent("rm -rf build");
    expect(screen.getByText(fullCmd)).toBeInTheDocument();
    expect(HAN.test(enContainer.textContent ?? "")).toBe(false);
  });

  it("guarantees non-empty body across every real backend approval action", () => {
    const payloads = [
      {
        approval_id: "m-run",
        action: "run_workflow",
        tool_names: ["run_workflow"],
        rationale: "Run workflow (1 step)",
        runner: { steps: [{ id: "topfd", tool: "topfd", display_params: {} }] },
      },
      {
        approval_id: "m-cancel-whole",
        action: "cancel_workflow",
        tool_names: ["run_workflow"],
        rationale: "Cancel workflow run",
        cancel_target: { target: null, id: null },
      },
      {
        approval_id: "m-edit",
        action: "edit_workflow",
        tool_names: ["edit_workflow"],
        rationale: "Edit workflow (new tab)",
        workflow_edit: {
          tab_id: null,
          new_tab: true,
          ops: [{ op: "add_step", step_id: "s1", tool: "topfd" }],
          before: { steps: [], edges: [] },
          after: { steps: ["s1"], edges: [] },
          preflight: { valid: true, errors: [], warnings: [] },
        },
      },
      {
        approval_id: "m-reg",
        action: "register_toolpack",
        tool_names: ["register_toolpack"],
        rationale: "",
        toolpack: {
          name: "demo",
          params_count: 1,
          inputs: [],
          outputs: [],
          has_example: false,
          available: true,
          path: ".msryzen/toolpacks/demo",
        },
      },
      {
        approval_id: "m-perm",
        action: "permission",
        tool_names: ["python_kernel"],
        rationale: "",
      },
    ] as unknown as ApprovalInterruptValue[];

    for (const payload of payloads) {
      const { container } = render(<ApprovalForm interrupt={makeInterrupt(payload)} />);
      const body = container.querySelector(".border-t.border-line.px-4.py-3");
      expect(body, payload.approval_id).not.toBeNull();
      expect((body?.textContent ?? "").trim().length, payload.approval_id).toBeGreaterThan(0);
      cleanup();
    }
  });
});

describe("ApprovalForm — reactive tool label updates when registry loads", () => {
  const regTool = (name: string, label: string): RegistryTool => ({
    name,
    label,
    summary: "",
    family: ["top-down"],
    version: "1",
    origin: "builtin",
    available: true,
    unavailable_reason: null,
    multi_parent: "single",
    inputs: [],
    outputs: [],
  });

  const stubTools = (tools: RegistryTool[]) => {
    vi.stubGlobal(
      "fetch",
      vi.fn(async (input: RequestInfo | URL) =>
        /\/api\/tools(\?|$)/.test(String(input))
          ? ({ ok: true, json: async () => ({ rev: "r1", tools, invalid: [] }) } as Response)
          : ({ ok: false, status: 404 } as Response),
      ),
    );
  };

  afterEach(() => {
    cleanup();
    resetToolRegistry();
    vi.unstubAllGlobals();
  });

  it("refreshes StepListBody, WorkflowEditBody, ApprovalForm header, and PermissionBody after loadRegistry", async () => {
    stubTools([
      regTool("msconvert", "MSConvert"),
      regTool("topfd", "TopFD"),
      regTool("flashdeconv", "FlashDeconv"),
      regTool("toppic", "TopPIC"),
    ]);

    const runnerIv = {
      approval_id: "appr-run",
      action: "run_workflow",
      tool_names: ["msconvert", "topfd"],
      rationale: "",
      runner: {
        steps: [
          { step_id: "s1", tool: "msconvert", valid: true, display_params: {} },
          { step_id: "s2", tool: "topfd", valid: true, display_params: {} },
        ],
      },
    } as unknown as ApprovalInterruptValue;

    const editIv = {
      approval_id: "appr-edit",
      action: "edit_workflow",
      tool_names: ["edit_workflow"],
      rationale: "",
      workflow_edit: {
        tab_id: "t1",
        ops: [{ op: "add_step", step_id: "fd", tool: "flashdeconv" }],
      },
    } as unknown as ApprovalInterruptValue;

    const permIv = {
      approval_id: "appr-perm",
      action: "permission",
      tool_names: ["toppic"],
      rationale: "",
      permission: { tool: "toppic" },
    } as unknown as ApprovalInterruptValue;

    render(
      <>
        <ApprovalForm interrupt={makeInterrupt(runnerIv)} />
        <ApprovalForm interrupt={makeInterrupt(editIv)} />
        <ApprovalForm interrupt={makeInterrupt(permIv)} />
      </>,
    );

    // Before registry loads: raw ids render without throwing.
    expect(screen.getByText("msconvert")).toBeInTheDocument();
    expect(screen.getByText("topfd")).toBeInTheDocument();
    expect(screen.getByText(/fd \(flashdeconv\)/)).toBeInTheDocument();
    expect(screen.getByTestId("permission-fallback")).toHaveTextContent("toppic");

    await act(() => loadRegistry("t1"));

    // After registry loads: all four approval surfaces re-render with pack labels.
    expect(screen.getByText("MSConvert")).toBeInTheDocument();
    expect(screen.getByText("TopFD")).toBeInTheDocument();
    expect(screen.getByText(/fd \(FlashDeconv\)/)).toBeInTheDocument();
    expect(screen.getAllByText(/TopPIC/).length).toBeGreaterThanOrEqual(2);
    expect(screen.getByTestId("permission-fallback")).toHaveTextContent("TopPIC");
    expect(screen.queryByText(/\btoppic\b/)).toBeNull();
  });
});
