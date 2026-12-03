import { AIMessage, ToolMessage } from "@langchain/langgraph-sdk";
import { useEffect, useRef, useState } from "react";
import { Check, ChevronRight, Loader2, PauseCircle, Square, X } from "lucide-react";
import { useT, type TranslationKey, type Translator } from "@/i18n";
import {
  FALLBACK_TOOL_KEY,
  TOOL_DISPLAY,
  toolResultCount,
  toolSummary,
} from "@/i18n/tool-names";
import { cn } from "@/lib/utils";
import { parseToolEnvelope } from "@/providers/agui/events";
import { ArtifactCard } from "./artifacts/ArtifactCard";
import { getArtifactDescriptor } from "./artifacts/lib/collect-artifacts";
import { RenderBlock } from "../shell/blocks/renderBlock";
import { ToolProgressView } from "./ToolProgressView";

type ToolCall = NonNullable<AIMessage["tool_calls"]>[number];

export type ToolRunStatus =
  | "running"
  | "success"
  | "error"
  | "awaitingApproval"
  | "stopped";

/** 一次工具调用连同它的结果。结果尚未到达时 `result` 为空。 */
export interface ToolRun {
  call: ToolCall;
  result?: ToolMessage;
  status: ToolRunStatus;
}

/**
 * 这条工具结果是不是一个 `ui_block`（设计稿 §5.2）。是就返回信封的 `data` 与
 * `message`，否则 `undefined`。
 *
 * 与产物一样，它是 agent **刻意做给用户看**的东西，所以和 `getArtifactDescriptor`
 * 并列判断：「隐藏工具调用」隐藏的是过程，不该把结论一起藏掉。
 */
export function getUiBlock(
  message: ToolMessage,
): { data: unknown; message?: string } | undefined {
  const envelope = parseToolEnvelope(message.content);
  if (!envelope || envelope.kind !== "ui_block") return undefined;
  return { data: envelope.data, message: envelope.message };
}

export function shouldHideToolResult(
  message: ToolMessage,
  hideToolCalls: boolean,
): boolean {
  if (!hideToolCalls) return false;
  return getArtifactDescriptor(message) == null && getUiBlock(message) == null && !isDemoConfirmation(message);
}

function isDemoConfirmation(message: ToolMessage | undefined): boolean {
  const applied = parseToolEnvelope(message?.content)?.data?.applied;
  return Array.isArray(applied) && applied.some((entry) =>
    entry && typeof entry === "object" && entry.auto_confirmed_demo === true);
}

function contentString(message: ToolMessage | undefined): string {
  if (!message) return "";
  return typeof message.content === "string"
    ? message.content
    : JSON.stringify(message.content, null, 2);
}

/** 命令输出拆成三部分：正文、退出码、附在末尾的说明。 */
export interface ShellOutput {
  output: string;
  exitCode: number | null;
  /** `[Command terminated …]` / `[Command ended by …]`：命令被掐断。 */
  stopped: string | null;
  /** `[Permission rules: …]` / `[Network: …]` 的正文。 */
  notes: string[];
  failed: boolean;
}

/**
 * 执行结果的结束标记：退出码，或输出超限被掐断（此时没有退出码）。
 * `bash_ops.py` 的拼接顺序是「输出 + 结束标记 + 可选的 `[Command ended by …]`
 * + `_egress_note` + `_rule_note`」，所以**最后一个**结束标记就是输出与尾注的分界：
 * 分界之前哪怕有同样形状的行也是命令自己的输出。
 */
const SHELL_END =
  /\[Command (?:(?:succeeded|failed) with exit code (-?\d+)|(terminated after exceeding [^\]\n]*))\]/g;
const SHELL_ENDED_BY = /^\[(Command ended by [^\]\n]*)\]/;
/** 规则说明里的命令原文可以跨多行，所以按「下一条尾注的开头」切，而不是按行。 */
const SHELL_NOTE = /\[(?:Permission rules|Network): ([\s\S]*?)\](?=\n\[(?:Permission rules|Network): |\s*$)/g;

/**
 * 解析命令结果末尾的尾注（`agent/tools/bash_ops.py` 的 `_render` 与
 * `_rule_note` / `_egress_note`）。
 */
export function parseShellOutput(content: string): ShellOutput {
  const text = content.replace(/\s+$/, "");
  let last: RegExpExecArray | null = null;
  for (const m of text.matchAll(SHELL_END)) last = m;
  if (!last || last.index === undefined) {
    return { output: text, exitCode: null, stopped: null, notes: [], failed: false };
  }
  const exitCode = last[1] !== undefined ? Number(last[1]) : null;
  let stopped: string | null = last[2] !== undefined ? `Command ${last[2]}` : null;
  let tail = text.slice(last.index + last[0].length).replace(/^\n/, "");
  const endedBy = tail.match(SHELL_ENDED_BY);
  if (endedBy) {
    stopped = endedBy[1];
    tail = tail.slice(endedBy[0].length).replace(/^\n/, "");
  }
  const notes = [...tail.matchAll(SHELL_NOTE)].map((m) => m[1]);
  return {
    output: text.slice(0, last.index).replace(/\s+$/, ""),
    exitCode,
    stopped,
    notes,
    failed: (exitCode !== null && exitCode !== 0) || stopped !== null,
  };
}

/**
 * 一次调用处在四态中的哪一态。
 *
 * A tool failure is read from `status` alone: the tools node sets `status="error"` from the
 * backend's one reader (`agent/tool_result.py`), so the content is not judged a second time here.
 * A command's non-zero exit is not a tool failure; it is only shown in red.
 */
export function deriveToolStatus(
  result: ToolMessage | undefined,
  awaitingApproval: boolean,
  turnActive = true,
): ToolRunStatus {
  if (!result) {
    return awaitingApproval ? "awaitingApproval" : turnActive ? "running" : "stopped";
  }
  if (result.status === "error") return "error";
  // The command exited non-zero or was cut off: the tool ran, the command did not succeed.
  if (parseShellOutput(contentString(result)).failed) return "error";
  return "success";
}

/**
 * 四态各有自己的**形状**与状态文字，不靠颜色单独承担区分：进度环 / 对勾 /
 * 叉号 / 暂停。动画尊重 `prefers-reduced-motion`。
 */
const STATUS_META: Record<
  ToolRunStatus,
  {
    key: TranslationKey;
    icon: typeof Check;
    tone: string;
    spin?: boolean;
  }
> = {
  running: {
    key: "toolRow.status.running",
    icon: Loader2,
    tone: "text-foreground",
    spin: true,
  },
  success: {
    key: "toolRow.status.success",
    icon: Check,
    tone: "text-[#3f7d54]",
  },
  error: {
    key: "toolRow.status.error",
    icon: X,
    tone: "text-destructive",
  },
  awaitingApproval: {
    key: "toolRow.status.awaitingApproval",
    icon: PauseCircle,
    tone: "text-[#a8761f]",
  },
  stopped: {
    key: "toolRow.status.stopped",
    icon: Square,
    tone: "text-fg-subtle",
  },
};

function StatusIcon({ status }: { status: ToolRunStatus }) {
  const meta = STATUS_META[status];
  const Icon = meta.icon;
  return (
    <Icon
      aria-hidden
      strokeWidth={2}
      className={cn(
        "size-[15px] shrink-0",
        meta.tone,
        meta.spin && "animate-spin motion-reduce:animate-none",
      )}
    />
  );
}

/** 「有意义的数量」这一栏：只有真数得出来才出现。 */
function countLabel(run: ToolRun, t: Translator): string | null {
  if (run.status !== "success") return null;
  const spec = TOOL_DISPLAY[run.call.name]?.count;
  const n = toolResultCount(spec, contentString(run.result));
  if (n == null) return null;
  const key: TranslationKey =
    spec === "readLines"
      ? "toolRow.count.readLines"
      : spec === "searchMatches"
        ? "toolRow.count.searchMatches"
        : "toolRow.count.directoryEntries";
  return t(key, { count: n });
}

function formatDuration(seconds: number, t: Translator): string {
  return seconds < 60
    ? t("toolRow.duration.seconds", { s: seconds })
    : t("toolRow.duration.minutes", {
        m: Math.floor(seconds / 60),
        s: seconds % 60,
      });
}

/** 进行中才显示耗时，且要跑够这么久才显示——短调用不值得占一栏。 */
const ELAPSED_VISIBLE_AFTER_S = 10;

/**
 * 已经跑了多久。消息本身不带任何时间戳（SDK 的 `BaseMessage` 只有
 * content / id / name / metadata），所以耗时只能由前端从看见这次调用起自己数，
 * 也因此只有「进行中」这一档说得出耗时，历史调用说不出。
 */
function useElapsedSeconds(active: boolean): number {
  const startedAt = useRef<number | null>(null);
  const [seconds, setSeconds] = useState(0);

  useEffect(() => {
    if (!active) {
      startedAt.current = null;
      setSeconds(0);
      return;
    }
    if (startedAt.current === null) startedAt.current = Date.now();
    const tick = () =>
      setSeconds(Math.floor((Date.now() - (startedAt.current ?? Date.now())) / 1000));
    tick();
    const id = setInterval(tick, 1000);
    return () => clearInterval(id);
  }, [active]);

  return seconds;
}

/** 待批准行要能到得了真正的审批入口——它在输入框上方的审批卡里。 */
function focusApprovalEntry() {
  const entry = document.querySelector<HTMLElement>(
    '[data-testid="approval-approve"]',
  );
  if (!entry) return;
  entry.scrollIntoView?.({ block: "center", behavior: "smooth" });
  entry.focus();
}

function DetailRow({ label, children }: { label: string; children: React.ReactNode }) {
  return (
    <div className="min-w-0">
      <div className="mb-1 text-[11px] tracking-[0.06em] text-fg-subtle uppercase">
        {label}
      </div>
      {children}
    </div>
  );
}

function ParamList({ args }: { args: Record<string, unknown> }) {
  const t = useT();
  const entries = Object.entries(args);
  if (entries.length === 0) {
    return <p className="text-[12.5px] text-fg-subtle">{t("approval.noParams")}</p>;
  }
  return (
    <dl className="min-w-0 space-y-1.5">
      {entries.map(([key, value]) => (
        <div
          key={key}
          className="grid min-w-0 gap-x-3 sm:grid-cols-[minmax(0,10rem)_minmax(0,1fr)]"
        >
          <dt className="truncate font-mono text-[12px] text-fg-subtle">{key}</dt>
          <dd className="min-w-0 font-mono text-[12px] break-words whitespace-pre-wrap text-secondary-foreground">
            {typeof value === "object" && value !== null
              ? JSON.stringify(value, null, 2)
              : String(value)}
          </dd>
        </div>
      ))}
    </dl>
  );
}

/** 输出超过这么多行才折叠；折叠时露出前后各 `SHELL_EDGE_LINES` 行（Codex 的做法）。 */
const SHELL_FOLD_OVER_LINES = 12;
const SHELL_EDGE_LINES = 5;

/**
 * 命令的展开区：终端样式的「$ 命令」+ 输出，退出码与规则说明从输出末尾摘出来单独
 * 显示。命令文本之外的参数（如 `timeout_s`）另起一行灰字。
 */
function ShellDetail({
  args,
  result,
}: {
  args: Record<string, unknown>;
  result: string | null;
}) {
  const t = useT();
  const [showAll, setShowAll] = useState(false);
  const command = typeof args.commands === "string" ? args.commands : "";
  const others = Object.entries(args).filter(([key]) => key !== "commands");
  const parsed = result === null ? null : parseShellOutput(result);
  const lines = parsed?.output ? parsed.output.split("\n") : [];
  const folded = !showAll && lines.length > SHELL_FOLD_OVER_LINES;
  const hidden = lines.length - 2 * SHELL_EDGE_LINES;

  return (
    <div className="min-w-0 space-y-1.5">
      <div className="min-w-0 overflow-hidden rounded-md bg-muted font-mono text-[12px] leading-[1.55] text-secondary-foreground">
        <pre className="min-w-0 px-2.5 pt-2 pb-1.5 break-words whitespace-pre-wrap">
          <span
            aria-hidden
            className="text-brand select-none"
          >
            ${" "}
          </span>
          {command}
        </pre>
        {parsed && (
          <div className="max-h-72 min-w-0 overflow-auto border-t border-line px-2.5 py-1.5 text-fg-muted">
            {lines.length === 0 ? (
              <span className="text-fg-subtle">{t("toolRow.shellNoOutput")}</span>
            ) : folded ? (
              <>
                <pre className="break-words whitespace-pre-wrap">
                  {lines.slice(0, SHELL_EDGE_LINES).join("\n")}
                </pre>
                <button
                  type="button"
                  onClick={() => setShowAll(true)}
                  className="my-0.5 rounded px-1 text-[11.5px] text-fg-subtle hover:bg-secondary hover:text-secondary-foreground focus-visible:ring-2 focus-visible:ring-line-strong focus-visible:outline-none"
                >
                  … {t("toolRow.shellMore", { count: hidden })}
                </button>
                <pre className="break-words whitespace-pre-wrap">
                  {lines.slice(-SHELL_EDGE_LINES).join("\n")}
                </pre>
              </>
            ) : (
              <pre className="break-words whitespace-pre-wrap">{parsed.output}</pre>
            )}
          </div>
        )}
      </div>
      {parsed && (parsed.exitCode !== null || parsed.stopped || parsed.notes.length > 0) && (
        <div className="flex min-w-0 flex-wrap items-center gap-x-3 gap-y-1 text-[11.5px] text-fg-subtle">
          {parsed.exitCode !== null && (
            <span className={cn(parsed.exitCode !== 0 && "font-medium text-destructive")}>
              {t("toolRow.exitCode", { code: parsed.exitCode })}
            </span>
          )}
          {parsed.stopped && <span className="text-destructive">{parsed.stopped}</span>}
          {parsed.notes.map((note, idx) => (
            <span
              key={idx}
              className="min-w-0 break-words"
            >
              {note}
            </span>
          ))}
        </div>
      )}
      {others.length > 0 && (
        <p className="min-w-0 font-mono text-[11.5px] break-words text-fg-subtle">
          {others.map(([key, value]) => `${key}=${String(value)}`).join("  ")}
        </p>
      )}
    </div>
  );
}

/**
 * 一次调用一行。行上只有动作名、摘要、数量与状态；参数、完整结果与排障用的调用
 * 编号都在展开区里。
 */
export function ToolRunRow({
  run,
  inGroup = false,
}: {
  run: ToolRun;
  inGroup?: boolean;
}) {
  const t = useT();
  const [open, setOpen] = useState(false);
  const elapsed = useElapsedSeconds(run.status === "running");

  const args = (run.call.args ?? {}) as Record<string, unknown>;
  const label = t(TOOL_DISPLAY[run.call.name]?.key ?? FALLBACK_TOOL_KEY);
  const summary = toolSummary(run.call.name, args, t);
  const count = countLabel(run, t);
  const elapsedLabel =
    run.status === "running" && elapsed >= ELAPSED_VISIBLE_AFTER_S
      ? t("toolRow.elapsed", { duration: formatDuration(elapsed, t) })
      : null;
  const result = contentString(run.result);

  // 组内不重复三遍同一个动作名：有摘要就只显示摘要。
  const primary = inGroup && summary ? summary : label;
  const secondary = inGroup && summary ? null : summary;

  return (
    <div className="min-w-0">
      <div className="flex min-w-0 items-center gap-1">
        <button
          type="button"
          onClick={() => setOpen((v) => !v)}
          aria-expanded={open}
          aria-label={open ? t("toolRow.collapse") : t("toolRow.expand")}
          className={cn(
            "flex min-w-0 flex-1 items-center gap-2 rounded-md px-1.5 py-[5px] text-left",
            "text-[13.5px] text-secondary-foreground",
            "hover:bg-muted",
            "focus-visible:ring-2 focus-visible:ring-line-strong focus-visible:outline-none",
            "transition-colors",
          )}
        >
          <StatusIcon status={run.status} />
          {/* 动作名不截断；组内行的主文本是摘要（文件名一类），窄屏放不下时它让位。 */}
          <span
            className={cn(
              "font-medium",
              inGroup && summary ? "min-w-0 flex-1 truncate" : "shrink-0",
            )}
          >
            {primary}
          </span>
          {secondary && (
            <span className="min-w-0 flex-1 truncate font-mono text-[12.5px] text-fg-subtle">
              {secondary}
            </span>
          )}
          <span className="ml-auto flex shrink-0 items-center gap-2 text-[12px] text-fg-subtle">
            {/* 窄屏（~400px）一行放不下四样东西：先让数量退场，动作名与状态文字
                必须始终看得见，否则这一行就只剩一个图标在说话。 */}
            {(count ?? elapsedLabel) && (
              <span className="hidden min-[480px]:inline">
                {count ?? elapsedLabel}
              </span>
            )}
            {/* 成功只靠对勾形状表达，文字留给读屏；另外三态照旧「形状 + 文字」。 */}
            <span className={cn(run.status === "success" && "sr-only")}>
              {t(STATUS_META[run.status].key)}
            </span>
            <ChevronRight
              aria-hidden
              className={cn(
                "size-3.5 transition-transform motion-reduce:transition-none",
                open && "rotate-90",
              )}
              strokeWidth={1.5}
            />
          </span>
        </button>
        {run.status === "awaitingApproval" && (
          <button
            type="button"
            onClick={focusApprovalEntry}
            className={cn(
              "shrink-0 rounded-md px-2 py-[5px] text-[12px] whitespace-nowrap",
              "text-[#a8761f] hover:bg-muted",
              "focus-visible:ring-2 focus-visible:ring-line-strong focus-visible:outline-none",
            )}
          >
            {t("toolRow.goToApproval")}
          </button>
        )}
      </div>

      {isDemoConfirmation(run.result) && (
        <p className="ml-6 text-sm text-fg-muted">{t("demo.samplesConfirmed")}</p>
      )}
      <ToolProgressView run={run} />

      {open && (
        <div className="mt-1 mb-2 ml-[8px] min-w-0 space-y-3 border-l border-line-strong pl-4">
          {run.call.name === "bash" ? (
            <ShellDetail
              args={args}
              result={run.result ? result : null}
            />
          ) : (
            <DetailRow label={t("common.params")}>
              <ParamList args={args} />
            </DetailRow>
          )}
          {result && run.call.name !== "bash" && (
            <DetailRow label={t("toolRow.result")}>
              <pre className="max-h-72 min-w-0 overflow-auto rounded-md bg-background p-2.5 font-mono text-[12px] leading-[1.5] break-words whitespace-pre-wrap text-secondary-foreground">
                {result}
              </pre>
            </DetailRow>
          )}
          {run.call.id && (
            <DetailRow label={t("toolRow.callId")}>
              <code className="font-mono text-[11.5px] break-all text-fg-subtle">
                {run.call.id}
              </code>
            </DetailRow>
          )}
        </div>
      )}
    </div>
  );
}

/**
 * 成组的口径：**同一条消息内、连续、同类、同状态的成功调用**。
 *
 * 「同类」按用户看到的动作类别算，也就是显示名——不是内部函数名。认不出的工具
 * 各归各：它们在界面上都叫「执行操作」，混成一组会把两件不同的事说成同一件。
 * 失败与待批准一律不并组：那两种各自需要被单独看见。
 */
export function groupToolRuns(runs: ToolRun[]): ToolRun[][] {
  const groups: ToolRun[][] = [];
  for (const run of runs) {
    const last = groups[groups.length - 1];
    const category = TOOL_DISPLAY[run.call.name]?.key ?? run.call.name;
    const lastCategory = last
      ? (TOOL_DISPLAY[last[0].call.name]?.key ?? last[0].call.name)
      : null;
    if (
      last &&
      run.status === "success" &&
      last[0].status === "success" &&
      category === lastCategory
    ) {
      last.push(run);
    } else {
      groups.push([run]);
    }
  }
  return groups;
}

function ToolRunGroup({ runs }: { runs: ToolRun[] }) {
  const t = useT();
  if (runs.length === 1) return <ToolRunRow run={runs[0]} />;

  const label = t(TOOL_DISPLAY[runs[0].call.name]?.key ?? FALLBACK_TOOL_KEY);
  return (
    <div className="min-w-0">
      <div className="flex items-center gap-2 px-1.5 py-[5px] text-[13.5px] text-secondary-foreground">
        <StatusIcon status="success" />
        <span className="font-medium">
          {t("toolRow.group", { label, count: runs.length })}
        </span>
      </div>
      <div className="ml-[15px] min-w-0 space-y-0.5 border-l border-line-strong pl-2">
        {runs.map((run, idx) => (
          <ToolRunRow
            key={run.call.id || idx}
            run={run}
            inGroup
          />
        ))}
      </div>
    </div>
  );
}

/**
 * 聊天流里的工具执行。默认形态是一次调用一行、详情收起。
 *
 * `results` 与 `awaitingApprovalTools` 由调用点（`messages/ai.tsx`）从线程里算好
 * 传进来，这个组件保持纯函数、不自己读上下文，单测才能直接渲染它。
 */
export function ToolCalls({
  toolCalls,
  results,
  awaitingApprovalTools,
  turnActive = true,
}: {
  toolCalls: AIMessage["tool_calls"];
  results?: Record<string, ToolMessage>;
  awaitingApprovalTools?: string[];
  turnActive?: boolean;
}) {
  // 计划更新由输入框顶上的计划托盘常驻显示，流里不再重复一行。
  const shown = (toolCalls ?? []).filter((call) => call.name !== "update_plan");
  if (shown.length === 0) return null;

  const runs: ToolRun[] = shown.map((call) => {
    const result = call.id ? results?.[call.id] : undefined;
    return {
      call,
      result,
      status: deriveToolStatus(
        result,
        !!awaitingApprovalTools?.includes(call.name),
        turnActive,
      ),
    };
  });

  return (
    <div className="-mx-1.5 min-w-0 space-y-0.5 py-1">
      {groupToolRuns(runs).map((group, idx) => (
        <ToolRunGroup
          key={group[0].call.id || idx}
          runs={group}
        />
      ))}
    </div>
  );
}

/**
 * 单独一条工具结果。
 *
 * 常态下结果并进它那次调用的行里（见 `ToolCalls`），`callShownInline` 就是在说
 * 「那一行已经在显示这条结果了」，此处不再重复。剩下两种情形仍要渲染：产物结果
 * 渲染成卡片；找不到对应调用的孤儿结果单独一行——否则内容会凭空消失。
 * 原先那张写死英文 `Tool Result` 的大卡片已经去掉。
 */
export function ToolResult({
  message,
  callShownInline = false,
}: {
  message: ToolMessage;
  callShownInline?: boolean;
}) {
  const t = useT();
  const artifact = getArtifactDescriptor(message);

  if (artifact) {
    return (
      <div className="grid w-full grid-rows-[1fr_auto] gap-2">
        <ArtifactCard artifact={artifact} />
      </div>
    );
  }

  // `ui_block`：agent 从预批准目录里指名一个组件来展示长尾结果。接在这里而不是
  // 另起一个渲染入口——产物卡片已经证明这个位置就是「这条结果自己会画」的分支。
  const block = getUiBlock(message);
  if (block) {
    return (
      <div className="-mx-1.5 min-w-0 py-1">
        <RenderBlock
          data={block.data}
          message={block.message}
        />
      </div>
    );
  }

  if (callShownInline) return null;
  if (isDemoConfirmation(message)) {
    return <p className="text-sm text-fg-muted">{t("demo.samplesConfirmed")}</p>;
  }

  const run: ToolRun = {
    call: {
      name: message.name ?? "",
      args: {},
      id: message.tool_call_id,
      type: "tool_call",
    },
    result: message,
    status: deriveToolStatus(message, false),
  };

  return (
    <div className="-mx-1.5 min-w-0 py-1">
      <ToolRunRow run={run} />
    </div>
  );
}
