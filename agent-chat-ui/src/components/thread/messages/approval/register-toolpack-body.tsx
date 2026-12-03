import { useT } from "@/i18n";
import { useToolAvailabilityT } from "@/i18n/tool-availability";
import { ToolpackRegistration } from "@/lib/params-review-interrupt";

/** Body for `action: "register_toolpack"` — what would become a global tool.
 *  Built from structured fields only, so no backend wording reaches the card. */
export function RegisterToolpackBody({ info }: { info: ToolpackRegistration }) {
  const t = useT();
  // D116 的两句新文案还住在轨道分片里（主词典归集成负责人串行改）。
  const ta = useToolAvailabilityT();
  const sep = t("common.listSeparator");
  const inputs = info.inputs
    .map((i) => (i.extensions.length > 0 ? `${i.role} (${i.extensions.join(" ")})` : i.role))
    .join(sep);
  const outputs = info.outputs.join(sep);

  return (
    <div className="flex flex-col gap-2" data-testid="register-toolpack-body">
      <dl className="grid grid-cols-[auto_1fr] gap-x-5 gap-y-1.5 text-[13.5px] text-secondary-foreground">
        <dt className="text-fg-subtle">{t("common.name")}</dt>
        <dd className="font-mono text-[12.5px]">{info.name}</dd>
        <dt className="text-fg-subtle">{t("approval.toolpack.label")}</dt>
        <dd>{info.label || "—"}</dd>
        <dt className="text-fg-subtle">{t("common.version")}</dt>
        <dd>{info.version || "—"}</dd>
        <dt className="text-fg-subtle">{t("common.inputs")}</dt>
        <dd className="break-all">{inputs || "—"}</dd>
        <dt className="text-fg-subtle">{t("common.outputs")}</dt>
        <dd className="font-mono text-[12.5px] break-all">{outputs || "—"}</dd>
        <dt className="text-fg-subtle">{t("common.params")}</dt>
        <dd>{t("pack.paramsCount", { n: info.params_count })}</dd>
        <dt className="text-fg-subtle">{t("pack.field.example")}</dt>
        <dd>{info.has_example ? t("pack.example.has") : t("pack.example.none")}</dd>
        <dt className="text-fg-subtle">{t("pack.field.envCheck")}</dt>
        {/* Three states, not two. "找不到程序" is wrong for a pack whose
            dependencies could not be confirmed (D116): the program is not
            missing, the check cannot see it. Saying the wrong one sends the
            person looking for an installation problem that is not there. */}
        <dd className={info.available ? undefined : "text-amber-700"}>
          {info.available
            ? t("pack.env.runnable")
            : info.availability_verified === false
              ? ta("approval.toolpack.envUnverified")
              : t("approval.toolpack.envMissing")}
          {info.availability_verified === false ? (
            <div className="mt-1 text-[12.5px] leading-snug text-[#8a5a1f]">
              {info.availability_reasons?.length
                ? `${info.availability_reasons.join("；")} `
                : ""}
              {ta("approval.toolpack.envUnverifiedNote")}
            </div>
          ) : null}
        </dd>
        <dt className="text-fg-subtle">{t("approval.toolpack.scope")}</dt>
        <dd className="font-medium text-foreground">
          {info.scope === "session"
            ? t("approval.toolpack.scopeSession")
            : t("approval.toolpack.scopeAll")}
        </dd>
        <dt className="text-fg-subtle">{t("approval.toolpack.folder")}</dt>
        <dd className="font-mono text-[12.5px] break-all">{info.path}</dd>
      </dl>
      <p className="text-[13px] leading-snug text-fg-subtle">
        {info.has_example
          ? t("approval.toolpack.exampleFirst")
          : t("approval.toolpack.noExampleRun")}{" "}
        {t("approval.toolpack.draftRemoved")}
      </p>
    </div>
  );
}
