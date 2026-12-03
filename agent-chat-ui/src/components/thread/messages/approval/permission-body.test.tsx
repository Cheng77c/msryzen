import { afterEach, describe, expect, it, vi } from "vitest";
import { cleanup, render, screen } from "@testing-library/react";
import { Interrupt } from "@langchain/langgraph-sdk";

import { en } from "@/i18n/en";
import { LANG_STORAGE_KEY, LangProvider, translate, type TranslationKey } from "@/i18n";
import { ApprovalInterruptValue } from "@/lib/params-review-interrupt";
import { ApprovalForm } from "./approval-form";
import { permissionNote } from "./permission-body";

vi.mock("@/providers/Stream", () => ({
  useStreamContext: () => ({ submit: vi.fn() }),
}));

const HAN = /[㐀-䶿一-鿿豈-﫿]/;
const tEn = (key: TranslationKey, params?: Record<string, string | number>) =>
  translate("en", key, params);
const tZh = (key: TranslationKey, params?: Record<string, string | number>) =>
  translate("zh", key, params);

afterEach(() => {
  cleanup();
  window.localStorage.clear();
});

describe("permissionNote (B28)", () => {
  const highRisk = {
    reason: "python_kernel 高危，自动模式下仍需确认",
    category: "op:python_kernel.exec",
    code: "high_risk_auto",
    args: { tool: "python_kernel" },
  };

  it("words a coded reason in English", () => {
    expect(permissionNote(highRisk, "en", tEn)).toBe(
      "python_kernel is high-risk and still needs confirmation in automatic mode",
    );
  });

  it("keeps the Chinese interface's wording for a coded reason", () => {
    expect(permissionNote(highRisk, "zh", tZh)).toBe(highRisk.reason);
  });

  it("drops bash's Chinese rule detail in English", () => {
    const note = permissionNote(
      {
        reason: "`find . -delete`：find 带 -delete / -exec 会删除或执行",
        category: "bash:find-delete:find",
        code: "bash_commands",
        args: { command: "find . -delete", detail: "find 带 -delete / -exec 会删除或执行", more: 2 },
      },
      "en",
      tEn,
    );
    expect(note).toBe(
      "`find . -delete` needs confirmation (2 more in this call also need confirmation)",
    );
  });

  it.each([
    ["path:/share/data", "approval.reasonGeneric.path"],
    ["destructive:file_delete", "approval.reasonGeneric.destructive"],
    ["quota:active_jobs", "approval.reasonGeneric.quota"],
    ["bash:rm:rm", "approval.reasonGeneric.bash"],
    ["op:python_kernel.exec", "approval.reasonGeneric.default"],
    [undefined, "approval.reasonGeneric.default"],
  ] as const)(
    "without a code, English shows a note for category %s, never the Chinese",
    (category, key) => {
      const note = permissionNote(
        { reason: "访问项目文件夹外的路径 /share/data，需提权批准", category },
        "en",
        tEn,
      );
      expect(note).toBe(tEn(key));
      expect(HAN.test(note ?? "")).toBe(false);
    },
  );

  it("without a code, Chinese keeps showing the backend's reason", () => {
    expect(permissionNote({ reason: "需要提权访问文件", category: "filesystem" }, "zh", tZh)).toBe(
      "需要提权访问文件",
    );
  });

  it("words an outside-the-project ask as a write request, with the folder that stays writable", () => {
    const args = { tool: "write_file", path: "/srv/out/a.tsv", scope: "/srv/out" };
    expect(permissionNote({ code: "outside_workspace", args }, "zh", tZh)).toBe(
      "write_file 申请写入项目文件夹外的路径 /srv/out/a.tsv；批准后本对话内可写入 /srv/out",
    );
    expect(permissionNote({ code: "outside_workspace", args }, "en", tEn)).toContain("write access");
    // 只有读授权（read:）的旧载荷没有代码时回落到读的通用说明
    expect(permissionNote({ reason: "x", category: "read:/srv/a" }, "en", tEn)).toBe(
      en["approval.reasonGeneric.read"],
    );
  });

  it("every English reason template renders without Chinese or a leftover placeholder", () => {
    const keys = Object.keys(en).filter((k) => k.startsWith("approval.reason")) as TranslationKey[];
    expect(keys.length).toBeGreaterThanOrEqual(15);
    for (const key of keys) {
      const text = tEn(key, {
        tool: "bash", path: "/tmp/x", scope: "/tmp", limit: 20, command: "rm -rf build", detail: "中文细节", more: 2,
      });
      expect(HAN.test(text), key).toBe(false);
      expect(text, key).not.toMatch(/\{\w+\}/);
    }
  });
});

describe("ApprovalForm — permission cards in English", () => {
  function renderEn(value: ApprovalInterruptValue) {
    window.localStorage.setItem(LANG_STORAGE_KEY, "en");
    return render(
      <LangProvider>
        <ApprovalForm interrupt={{ value } as Interrupt<ApprovalInterruptValue>} />
      </LangProvider>,
    );
  }

  it("shows no Chinese for a python_kernel card", async () => {
    const { container } = renderEn({
      approval_id: "a-1",
      action: "permission",
      tool_names: ["python_kernel"],
      rationale: "python_kernel 高危，自动模式下仍需确认",
      permission: {
        category: "op:python_kernel.exec",
        reason: "python_kernel 高危，自动模式下仍需确认",
        tool: "python_kernel",
        code: "high_risk_auto",
        args: { tool: "python_kernel" },
      },
      params: { action: "exec", code: "print(1)" },
    });
    expect(await screen.findByText(/is high-risk and still needs confirmation/)).toBeInTheDocument();
    expect(HAN.test(container.textContent ?? "")).toBe(false);
  });

  it("shows no Chinese for an old card without a code", async () => {
    const { container } = renderEn({
      approval_id: "a-2",
      action: "permission",
      tool_names: ["read_file"],
      rationale: "read_file 访问项目文件夹外的路径 /share/x，需提权批准",
      permission: {
        category: "path:/share/x",
        reason: "read_file 访问项目文件夹外的路径 /share/x，需提权批准",
        tool: "read_file",
      },
      params: { file_path: "/share/x" },
    });
    expect(
      await screen.findByText(tEn("approval.reasonGeneric.path")),
    ).toBeInTheDocument();
    expect(HAN.test(container.textContent ?? "")).toBe(false);
  });
});
