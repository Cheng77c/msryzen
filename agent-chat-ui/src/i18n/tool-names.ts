/**
 * agent 工具的显示名，以及每个工具的行内摘要取自哪个调用参数。
 *
 * 为什么住在词典里：后端的 `topdown_agent/agent/tool_registry.py::TOOL_POLICY`
 * 只登记风险与边界（`ToolPolicy` 的四个字段全是策略），没有任何人类可读名称，
 * 前端因此长期把函数名直接显示给用户。显示名纯属界面层的事，所以只在这里存在，
 * 后端一行不改。
 *
 * **Do not** populate this table from `lib/tool-registry/registry.ts`
 * (`RegistryTool.label / summary`): `GET /api/tools` describes external mass-spec
 * tool packs, which are separate from the agent's built-in tools.
 *
 * 表里查不到的工具回落到 `toolName.fallback`（「执行操作」）。刻意不把
 * snake_case 拆成短语当兜底——`file_search` 显示成「file search」仍旧是在把内部
 * 标识甩给用户。漏写靠 `tool-names.drift.test.ts` 逐个比对挡住，而不是靠一个好看
 * 的兜底把漏写掩盖过去。
 */
import { parseToolEnvelope } from "@/providers/agui/events";
import type { TranslationKey } from "./zh";

/** 行内摘要取自哪个调用参数，以及怎么把参数值收成一句话。 */
export type SummarySpec =
  /** 路径参数，只显示末段（文件名或目录名）。 */
  | { from: "pathTail"; arg: string }
  /** 自由文本参数，原样显示（过长截断）。 */
  | { from: "text"; arg: string }
  /** 多行文本参数，只显示首行。 */
  | { from: "firstLine"; arg: string }
  /** 整段指令，只显示第一句。 */
  | { from: "firstSentence"; arg: string }
  /** 列表参数，显示条数。 */
  | { from: "listCount"; arg: string; key: TranslationKey }
  /** 计划条目，显示「已完成 / 总数」。 */
  | { from: "planItems"; arg: string }
  /** 运行流程：提交了哪些数据文件（首个文件名 + 其余个数）、整张流程，或停止。 */
  | { from: "workflowRun" }
  /** 查找工具：选定某个工具时显示选了谁，否则显示查询词。 */
  | { from: "toolQuery" };

/**
 * 折叠行右侧那个「有意义的数量」取自结果的哪一种统计。
 *
 * 只登记含义确定、且结果里真能数出来的三种。后端绝大多数工具返回的是纯文本，
 * 没有任何结构化计数字段（见报告 §5），所以其余工具这一栏一律不显示——宁可空着，
 * 也不拿一个含义不明的数字冒充统计。
 */
export type CountSpec = "readLines" | "searchMatches" | "directoryEntries";

export interface ToolDisplay {
  /** 显示名在词典里的键。 */
  key: TranslationKey;
  /** 行内摘要；没有可显示的用户语义参数时省略。 */
  summary?: SummarySpec;
  /** 结果里可取得的数量；取不到时省略。 */
  count?: CountSpec;
}

/** 查不到显示名时的统一回退。 */
export const FALLBACK_TOOL_KEY: TranslationKey = "toolName.fallback";

/**
 * 键与 `TOOL_POLICY` 的键逐字相同。新增后端工具而漏在这里登记，
 * `tool-names.drift.test.ts` 会报红并点名漏的是哪一个。
 */
export const TOOL_DISPLAY: Record<string, ToolDisplay> = {
  // ── core ──
  find_tools: { key: "toolName.find_tools", summary: { from: "toolQuery" } },
  // m6-a 加的。摘要取 `server` 而不是 `tool`：用户配过服务器、认得那个名字，
  // 远端工具名则是对面定义的，对用户没有意义。
  mcp_call: { key: "toolName.mcp_call", summary: { from: "text", arg: "server" } },
  uniprot_search: {
    key: "toolName.uniprot_search",
    summary: { from: "text", arg: "query" },
  },
  uniprot_fetch: {
    key: "toolName.uniprot_fetch",
    summary: { from: "text", arg: "ids" },
  },
  edit_workflow: {
    key: "toolName.edit_workflow",
    summary: { from: "listCount", arg: "ops", key: "toolSummary.opsCount" },
  },
  // run_workflow 的摘要不取 `scope`（内部枚举）与 `step_id`（内部 id），只说用户
  // 认得的东西：提交的数据文件名、跑整张流程、停止运行。
  run_workflow: { key: "toolName.run_workflow", summary: { from: "workflowRun" } },

  // ── file ──
  read_file: {
    key: "toolName.read_file",
    summary: { from: "pathTail", arg: "file_path" },
    count: "readLines",
  },
  write_file: {
    key: "toolName.write_file",
    summary: { from: "pathTail", arg: "file_path" },
  },
  edit_file: {
    key: "toolName.edit_file",
    summary: { from: "pathTail", arg: "file_path" },
  },
  list_directory: {
    key: "toolName.list_directory",
    summary: { from: "pathTail", arg: "dir_path" },
    count: "directoryEntries",
  },
  file_search: {
    key: "toolName.file_search",
    summary: { from: "text", arg: "pattern" },
    count: "searchMatches",
  },
  convert_library: {
    key: "toolName.convert_library",
    summary: { from: "pathTail", arg: "output_path" },
  },
  // 复制与移动显示去向：用户关心的是文件到了哪里。
  copy_file: {
    key: "toolName.copy_file",
    summary: { from: "pathTail", arg: "destination_path" },
  },
  move_file: {
    key: "toolName.move_file",
    summary: { from: "pathTail", arg: "destination_path" },
  },
  file_delete: {
    key: "toolName.file_delete",
    summary: { from: "pathTail", arg: "file_path" },
  },

  // ── artifact ──
  create_artifact: {
    key: "toolName.create_artifact",
    summary: { from: "text", arg: "title" },
  },
  // edit_artifact 的参数只有 artifact_id（内部 id）与改动前后的原文，没有可做摘要的。
  edit_artifact: { key: "toolName.edit_artifact" },

  // ── exec ──
  bash: { key: "toolName.bash", summary: { from: "firstLine", arg: "commands" } },
  python_kernel: {
    key: "toolName.python_kernel",
    summary: { from: "firstLine", arg: "code" },
  },
  // terminal 的参数是 action 与 session_id，都是内部标识。
  terminal: { key: "toolName.terminal" },

  // ── sweep ──
  start_autosearch: {
    key: "toolName.start_autosearch",
    summary: { from: "pathTail", arg: "dataset_path" },
  },
  inspect_autosearch: { key: "toolName.inspect_autosearch" },
  control_autosearch: { key: "toolName.control_autosearch" },
  manage_autosearch: { key: "toolName.manage_autosearch" },

  // ── knowledge ──
  load_skill: { key: "toolName.load_skill", summary: { from: "text", arg: "name" } },
  memory: { key: "toolName.memory", summary: { from: "text", arg: "name" } },
  run_history: { key: "toolName.run_history", summary: { from: "text", arg: "tool" } },
  ptm_lookup: { key: "toolName.ptm_lookup" },

  // ── web / vision ──
  web_fetch: { key: "toolName.web_fetch", summary: { from: "text", arg: "url" } },
  web_search: { key: "toolName.web_search", summary: { from: "text", arg: "query" } },
  view_image: {
    key: "toolName.view_image",
    summary: { from: "pathTail", arg: "file_path" },
  },

  // ── 可视化 / 展示 / 计划 / 委派 / 工具管理 ──
  visualize: { key: "toolName.visualize" },
  // 摘要留空：可显示的只有组件 id，而它是内部标识，不该甩给用户。
  show_result: { key: "toolName.show_result" },
  update_plan: {
    key: "toolName.update_plan",
    summary: { from: "planItems", arg: "items" },
  },
  // 摘要留空：status 是内部枚举（complete / blocked），目标条已用中文显示状态。
  update_goal: { key: "toolName.update_goal" },
  task: { key: "toolName.task", summary: { from: "firstSentence", arg: "instruction" } },
  register_toolpack: {
    key: "toolName.register_toolpack",
    summary: { from: "pathTail", arg: "path" },
  },
};

/** 行内摘要的长度上限：再长就挤掉状态与数量。 */
const SUMMARY_MAX = 72;

function clip(text: string): string | null {
  const flat = text.replace(/\s+/g, " ").trim();
  if (!flat) return null;
  return flat.length > SUMMARY_MAX ? `${flat.slice(0, SUMMARY_MAX)}…` : flat;
}

/**
 * 一次调用的行内摘要。取不到就返回 null——这一行只显示动作名，不编造内容。
 * `t` 由调用方传入，因为计数类摘要要按语言选词形。
 */
export function toolSummary(
  tool: string | undefined,
  args: Record<string, unknown> | undefined,
  t: (key: TranslationKey, params?: Record<string, string | number>) => string,
): string | null {
  const spec = tool ? TOOL_DISPLAY[tool]?.summary : undefined;
  if (!spec || !args) return null;

  if (spec.from === "workflowRun") {
    if (args.action === "cancel") return t("toolSummary.runCancel");
    const files = Array.isArray(args.datasets)
      ? args.datasets.filter((d): d is string => typeof d === "string")
      : [];
    if (files.length > 0) {
      const first = files[0].split(/[\\/]/).filter(Boolean).pop() ?? files[0];
      return files.length === 1
        ? clip(first)
        : t("toolSummary.runFiles", { file: clip(first) ?? first, count: files.length - 1 });
    }
    return args.scope === "all" ? t("toolSummary.runAll") : null;
  }
  if (spec.from === "toolQuery") {
    if (args.op === "choose" && typeof args.tool === "string" && args.tool) {
      return t("toolSummary.chooseTool", { tool: args.tool });
    }
    return typeof args.query === "string" ? clip(args.query) : null;
  }
  const raw = args[spec.arg];

  switch (spec.from) {
    case "pathTail": {
      if (typeof raw !== "string") return null;
      const tail = raw.split(/[\\/]/).filter(Boolean).pop();
      // "." 是「工作区根目录」的默认值，显示出来只是个点。
      return !tail || tail === "." ? null : clip(tail);
    }
    case "text":
      return raw === null || raw === undefined || typeof raw === "object"
        ? null
        : clip(String(raw));
    case "firstLine": {
      if (typeof raw !== "string") return null;
      const line = raw.split("\n").find((l) => l.trim().length > 0);
      return line ? clip(line) : null;
    }
    case "firstSentence": {
      if (typeof raw !== "string") return null;
      const sentence = raw.split(/[。！？.!?\n]/).find((s) => s.trim().length > 0);
      return sentence ? clip(sentence) : null;
    }
    case "listCount":
      return Array.isArray(raw) ? t(spec.key, { count: raw.length }) : null;
    case "planItems": {
      if (!Array.isArray(raw) || raw.length === 0) return null;
      const done = raw.filter(
        (item) =>
          typeof item === "object" &&
          item !== null &&
          (item as { status?: unknown }).status === "completed",
      ).length;
      return t("toolSummary.planItems", { done, total: raw.length });
    }
  }
}

/**
 * 结果里那个「有意义的数量」。
 *
 * 这三种都得按后端返回的**文本格式**去数——后端这些工具返回的是纯文本，不是带
 * 计数字段的信封（`file_ops.py`）。所以这里对格式是有耦合的，格式一变数字就不对；
 * 下面每条都注明了它对应后端的哪一句，`tool-names.drift.test.ts` 用与后端一字不差
 * 的样本把三种格式钉住。数不出来就返回 null，界面上这一栏直接不出现。
 */
export function toolResultCount(
  spec: CountSpec | undefined,
  content: string | undefined,
): number | null {
  if (!spec || typeof content !== "string") return null;
  const text = content.trimEnd();
  if (!text || parseToolEnvelope(text)?.ok === false) return null;

  switch (spec) {
    case "readLines": {
      // `read_file` 逐行返回 "   12\t正文"，截断时在末尾补一行
      // "… [output truncated; continue with offset=N]"。
      if (text.startsWith("[empty file")) return 0;
      const lines = text.split("\n");
      const last = lines[lines.length - 1];
      if (last.startsWith("… [output truncated")) lines.pop();
      return lines.length;
    }
    case "searchMatches": {
      // `file_search` 每行一个路径；无匹配时是一句话；超过上限时补
      // "…" 与 "[+N more matches truncated — …]" 两行。
      if (text.startsWith("No files matched pattern")) return 0;
      const lines = text.split("\n");
      const truncated = lines[lines.length - 1].match(
        /^\[\+(\d+) more matches truncated/,
      );
      if (truncated) {
        // 末两行是 "…" 与那句说明，不是匹配项。
        return lines.length - 2 + Number(truncated[1]);
      }
      return lines.filter((l) => l.trim().length > 0).length;
    }
    case "directoryEntries": {
      // `list_directory` 首行是 "Contents of …:"，其后每行一个条目。
      if (text.startsWith("(empty directory)")) return 0;
      const lines = text.split("\n");
      if (!lines[0].startsWith("Contents of ")) return null;
      return lines.length - 1;
    }
  }
}
