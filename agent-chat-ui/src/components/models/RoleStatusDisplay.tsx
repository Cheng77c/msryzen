"use client";
import { useModelsT } from "@/i18n/models";
import type { CheckStep } from "@/lib/models";

export type RoleSaveNotice = { kind: "ok" } | { kind: "envUnset"; envVar: string };

type SaveNoticeLineProps = {
  notice?: RoleSaveNotice | null;
  statusMsg: string;
};

export function SaveNoticeLine({ notice, statusMsg }: SaveNoticeLineProps) {
  const t = useModelsT();
  if (statusMsg) {
    return (
      <span role="status" className="text-xs text-muted-foreground">
        {statusMsg}
      </span>
    );
  }
  if (!notice) return null;
  if (notice.kind === "envUnset") {
    return (
      <p
        role="status"
        data-testid="role-save-env-notice"
        className="w-full rounded-lg border border-brand/30 bg-brand/5 px-3 py-2 text-xs text-foreground"
      >
        {t("savedEnvVarUnset", { name: notice.envVar })}
      </p>
    );
  }
  return (
    <span role="status" className="text-xs text-muted-foreground">
      {t("savedOk")}
    </span>
  );
}

type CheckStepLineProps = {
  label: string;
  value: CheckStep;
};

export function CheckStepLine({ label, value }: CheckStepLineProps) {
  const t = useModelsT();
  if (value.skipped) return <li>{`${label}：${t("checkSkipped")}`}</li>;
  if (value.ok) return <li>{`${label}：${t("checkOk")} · ${value.latency_ms} ms`}</li>;
  const errText =
    value.code === "MODEL_ENV_VAR_UNSET" && value.env_var
      ? t("envVarInvisible", { name: value.env_var })
      : value.error || "";
  return <li>{`${label}：${t("checkFail")} · ${errText}`}</li>;
}
