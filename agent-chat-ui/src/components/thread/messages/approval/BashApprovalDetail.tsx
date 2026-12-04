import { AlertTriangle } from "lucide-react";
import { useLang, useT, type Lang, type Translator } from "@/i18n";
import type { BashApprovalInfo, BashCommandItem } from "@/lib/params-review-interrupt";
import { cn } from "@/lib/utils";

const HAN_RE = /[\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff]/;

type BashApprovalDetailProps = {
  bash?: BashApprovalInfo | null;
};

const localizeJustification = (
  cmd: BashCommandItem,
  lang: Lang,
  t: Translator,
): string => {
  const raw = (cmd.justification ?? "").trim();
  const isDeny = cmd.decision === "deny";
  const fallback = isDeny
    ? t("approval.bash.blockedReason")
    : t("approval.bash.requiresConfirmation");
  if (!raw) return fallback;
  // Backend rule justifications are often written in Chinese; avoid leaking CJK into the English UI.
  if (lang === "en" && HAN_RE.test(raw)) return fallback;
  return raw;
};

/** Highlights the specific sub-commands that triggered approval in a compound bash call. */
export function BashApprovalDetail(props: BashApprovalDetailProps) {
  const { bash } = props;
  const t = useT();
  const { lang } = useLang();
  const commands = bash?.commands ?? [];
  const flagged = commands.filter(
    (cmd) => cmd.decision === "ask" || cmd.decision === "deny",
  );
  if (flagged.length === 0) return null;

  return (
    <div
      data-testid="bash-flagged-commands"
      className="flex flex-col gap-1.5 rounded-lg border border-amber-500/35 bg-amber-500/10 px-3 py-2"
    >
      <p className="flex items-center gap-1.5 text-[12px] font-medium text-amber-800 dark:text-amber-200">
        <AlertTriangle className="size-3.5 shrink-0" />
        <span>{t("approval.bash.flaggedTitle", { count: flagged.length })}</span>
      </p>
      <ul className="flex flex-col gap-1.5">
        {flagged.map((cmd, idx) => {
          const isDeny = cmd.decision === "deny";
          return (
            <li
              key={`${cmd.rule_id ?? "cmd"}-${idx}`}
              data-testid="bash-flagged-command"
              className={cn(
                "rounded-md border px-2.5 py-1.5 text-[12.5px]",
                isDeny
                  ? "border-destructive/30 bg-destructive/10"
                  : "border-amber-500/25 bg-card/80",
              )}
            >
              <div className="flex flex-wrap items-center gap-2">
                <code className="min-w-0 whitespace-pre-wrap break-words [overflow-wrap:anywhere] font-mono text-[12px] font-medium text-foreground">
                  {cmd.text}
                </code>
                <span
                  className={cn(
                    "ml-auto shrink-0 rounded px-1.5 py-0.5 text-[11px] font-medium",
                    isDeny
                      ? "bg-destructive/15 text-destructive"
                      : "bg-amber-500/20 text-amber-900 dark:text-amber-100",
                  )}
                >
                  {isDeny
                    ? t("approval.bash.decisionDeny")
                    : t("approval.bash.decisionAsk")}
                </span>
              </div>
              <p className="mt-1 text-[12px] leading-snug text-secondary-foreground">
                {localizeJustification(cmd, lang, t)}
              </p>
            </li>
          );
        })}
      </ul>
    </div>
  );
}
