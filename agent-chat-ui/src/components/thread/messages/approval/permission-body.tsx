import {
  isTranslationKey,
  useLang,
  useT,
  type Lang,
  type TranslationKey,
  type Translator,
} from "@/i18n";
import type { BashApprovalInfo } from "@/lib/params-review-interrupt";
import { useToolRegistrySnapshot } from "@/lib/tool-registry/useToolRegistry";
import { BashApprovalDetail } from "./BashApprovalDetail";
import { resolvePermissionToolDisplay } from "./tool-labels";

const HUMANIZED_PARAM_TOOLS = new Set(["python_kernel", "terminal", "bash"]);

const PARAM_LABEL_KEYS: Record<string, TranslationKey> = {
  action: "approval.param.action",
  code: "approval.param.code",
  command: "approval.param.command",
  commands: "approval.param.commands",
  text: "approval.param.input",
  session_id: "approval.param.session",
  timeout_s: "approval.param.timeout",
};

const ACTION_VALUE_KEYS: Record<string, TranslationKey> = {
  exec: "approval.op.exec",
  reset: "approval.op.reset",
  open: "approval.op.open",
  write: "approval.op.write",
  read: "approval.op.read",
  close: "approval.op.close",
};

function formatParamEntry(
  tool: string | undefined,
  key: string,
  value: unknown,
  t: Translator,
): { label: string; text: string; isCode: boolean } {
  if (!tool || !HUMANIZED_PARAM_TOOLS.has(tool.toLowerCase())) {
    return { label: key, text: String(value), isCode: true };
  }
  const labelKey = PARAM_LABEL_KEYS[key];
  const label = labelKey ? t(labelKey) : key;
  if (key === "action" && typeof value === "string") {
    const opKey = ACTION_VALUE_KEYS[value];
    if (opKey) return { label, text: t(opKey), isCode: false };
  }
  return { label, text: String(value), isCode: true };
}

// Only noun-phrase tool labels fit `{tool} ...` permission notes; verb-phrase
// action labels stay in card headers so non-target tool notes keep 4da06d49 text.
function resolvePermissionNoteToolLabel(
  tool: string | undefined,
  t: Translator,
): string | undefined {
  if (!tool) return undefined;
  const display = resolvePermissionToolDisplay(tool, t);
  if (display.isVerbPhrase || display.label === tool) return undefined;
  return display.label;
}

function localizeReasonText(
  reason: string | undefined,
  rawTool: string | undefined,
  t: Translator,
): string | undefined {
  if (!reason || !rawTool) return reason;
  const friendly = resolvePermissionNoteToolLabel(rawTool, t);
  if (!friendly) return reason;
  if (reason === rawTool || reason.startsWith(`${rawTool} `) || reason.startsWith(`${rawTool}：`)) {
    return friendly + reason.slice(rawTool.length);
  }
  return reason;
}

// A payload without a reason code (a thread paused before codes existed) still
// carries the backend's reason, which is Chinese. The English interface shows a
// note for the category's kind instead of that text (B28).
const GENERIC_NOTE: Record<string, TranslationKey> = {
  path: "approval.reasonGeneric.path",
  fs_elevation: "approval.reasonGeneric.path",
  read: "approval.reasonGeneric.read",
  destructive: "approval.reasonGeneric.destructive",
  quota: "approval.reasonGeneric.quota",
  bash: "approval.reasonGeneric.bash",
};

export interface PermissionNoteInput {
  reason?: string;
  category?: string;
  code?: string | null;
  args?: Record<string, string | number>;
}

/** The note under a permission card, in the interface's language. */
export function permissionNote(
  p: PermissionNoteInput,
  lang: Lang,
  t: Translator,
): string | undefined {
  // Auto-mode "high risk" reasons are internal boilerplate that names the tool —
  // show a clean generic note instead.
  if (p.category?.startsWith("risk:")) return t("approval.riskNote");
  const key = p.code ? `approval.reason.${p.code}` : "";
  if (key && isTranslationKey(key)) return t(key, p.args);
  if (!p.reason) return undefined;
  if (lang === "zh") return p.reason;
  const kind = p.category?.split(":", 1)[0] ?? "";
  return t(GENERIC_NOTE[kind] ?? "approval.reasonGeneric.default");
}

type PermissionBodyProps = {
  tool?: string;
  params?: Record<string, unknown>;
  reason?: string;
  category?: string;
  code?: string | null;
  args?: Record<string, string | number>;
  bash?: BashApprovalInfo;
};

type ParamEntryListProps = {
  tool?: string;
  entries: [string, unknown][];
  hasFlaggedBash: boolean;
};

function ParamEntryList(props: ParamEntryListProps) {
  const { tool, entries, hasFlaggedBash } = props;
  const t = useT();
  if (entries.length === 0) return null;

  return (
    <dl className="flex flex-col gap-1">
      {entries.map(([k, v]) => {
        const { label, text, isCode } = formatParamEntry(tool, k, v, t);
        const displayLabel =
          hasFlaggedBash && k === "commands"
            ? t("approval.bash.fullCommand")
            : label;
        const multiline = text.includes("\n");
        return (
          <div
            key={k}
            className={
              multiline
                ? "flex flex-col gap-1 text-[13px] leading-snug"
                : "flex gap-2 text-[13px] leading-snug"
            }
          >
            <dt className="shrink-0 font-medium text-fg-muted">{displayLabel}</dt>
            <dd
              className={
                isCode
                  ? "min-w-0 whitespace-pre-wrap break-words [overflow-wrap:anywhere] font-mono text-[12.5px] text-secondary-foreground"
                  : "min-w-0 break-words text-[12.5px] text-secondary-foreground"
              }
            >
              {text}
            </dd>
          </div>
        );
      })}
    </dl>
  );
}

const hasFlaggedBashCommands = (bash?: BashApprovalInfo): boolean => {
  const commands = bash?.commands;
  if (!commands) return false;
  return commands.some((cmd) => cmd.decision === "ask" || cmd.decision === "deny");
};

const filterNonEmptyParams = (
  params?: Record<string, unknown>,
): [string, unknown][] =>
  Object.entries(params ?? {}).filter(
    ([, v]) => v !== null && v !== undefined && v !== "",
  );

/** Body for `action: "permission"` (and the generic fallback). Shows the call's
 *  params so the user can see WHAT is being approved, plus a short note.
 *  Never returns null so approval cards cannot render an empty body. */
export function PermissionBody(props: PermissionBodyProps) {
  const { tool, params, reason, category, code, args, bash } = props;
  const t = useT();
  const { lang } = useLang();
  useToolRegistrySnapshot();
  const entries = filterNonEmptyParams(params);
  const argTool = typeof args?.tool === "string" ? args.tool : undefined;
  const noteTool = resolvePermissionNoteToolLabel(argTool, t);
  const displayArgs = args && noteTool ? { ...args, tool: noteTool } : args;
  const displayReason = localizeReasonText(reason, argTool ?? tool, t);
  const note = permissionNote(
    { reason: displayReason, category, code, args: displayArgs },
    lang,
    t,
  );
  const hasFlaggedBash = hasFlaggedBashCommands(bash);

  if (entries.length === 0 && !note && !hasFlaggedBash) {
    const operation = tool ? resolvePermissionToolDisplay(tool, t).label : null;
    return (
      <p
        data-testid="permission-fallback"
        className="text-[13px] leading-snug text-secondary-foreground"
      >
        {operation
          ? t("approval.fallback.operationSummary", { operation })
          : t("approval.fallback.genericSummary")}
      </p>
    );
  }

  return (
    <div className="flex flex-col gap-2">
      {hasFlaggedBash && <BashApprovalDetail bash={bash} />}
      <ParamEntryList tool={tool} entries={entries} hasFlaggedBash={hasFlaggedBash} />
      {note && (
        <p className="text-[13px] leading-snug text-fg-subtle">{note}</p>
      )}
    </div>
  );
}
