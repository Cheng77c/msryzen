"use client";
import { useState } from "react";
import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import { PasswordInput } from "@/components/ui/password-input";
import { useModelsT } from "@/i18n/models";
import {
  capsToSummary,
  checkRoleConfig,
  defaultCapabilitiesFor,
  defaultReasoningFor,
  draftFromRecord,
  draftToPayload,
  isLocalUrl,
  ModelsApiError,
  type Candidate,
  type CheckResult,
  type Effort,
  type ModelConfigState,
  type Preset,
  type Protocol,
  type RoleDraft,
  type RoleName,
  type RolePayload,
  type RoleRecord,
} from "@/lib/models";
import { CapabilityBadges } from "./CapabilityBadges";
import { CapsDialog } from "./CapsDialog";
import { ConfirmDialog } from "./ConfirmDialog";
import { ModelCandidates } from "./ModelCandidates";
import { ProviderIcon } from "./ProviderIcon";
import {
  CheckStepLine,
  SaveNoticeLine,
  type RoleSaveNotice,
} from "./RoleStatusDisplay";

export type { RoleSaveNotice };

const formatModelApiError = (err: unknown, t: ReturnType<typeof useModelsT>): string => {
  if (!(err instanceof ModelsApiError)) return t("failed");
  const envErr = err.errors.find((item) => item.code === "MODEL_ENV_VAR_UNSET" && item.env_var);
  if (envErr?.env_var) return t("envVarInvisible", { name: envErr.env_var });
  return err.detail || t("failed");
};

const DEFAULT_IDLE_S: Record<Protocol, number> = { anthropic: 240, openai_compat: 383, gemini: 600 };

const ROLE_META: Record<RoleName, { title: "roleMain" | "roleAux" | "roleVision"; desc: "roleMainDesc" | "roleAuxDesc" | "roleVisionDesc" }> = {
  main: { title: "roleMain", desc: "roleMainDesc" },
  aux: { title: "roleAux", desc: "roleAuxDesc" },
  vision: { title: "roleVision", desc: "roleVisionDesc" },
};

function KeyField({
  role,
  draft,
  busy,
  onChange,
}: {
  role: RoleName;
  draft: RoleDraft;
  busy: boolean;
  onChange: (patch: Partial<RoleDraft>) => void;
}) {
  const t = useModelsT();
  const masked = draft.maskedKey;
  const savedLast4 = masked && masked.kind === "secret" && masked.set ? `••••${masked.last4}` : "";

  return (
    <div className="space-y-2">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <label className="text-sm font-medium" htmlFor={`key-mode-${role}`}>
          {t("keySource")}
        </label>
        <select
          id={`key-mode-${role}`}
          aria-label={`${role} ${t("keySource")}`}
          className="rounded border px-2 py-1 text-sm"
          disabled={busy}
          value={draft.keyMode}
          onChange={(e) => {
            const keyMode = e.target.value as RoleDraft["keyMode"];
            onChange({ keyMode, editingKey: keyMode === "secret" && !savedLast4, apiKeyValue: "" });
          }}
        >
          <option value="secret">{t("keyModeSecret")}</option>
          <option value="env">{t("keyModeEnv")}</option>
          <option value="none">{t("keyModeNone")}</option>
        </select>
      </div>
      {draft.keyMode === "secret" && !draft.editingKey && savedLast4 && (
        <div className="flex items-center gap-2 text-sm">
          <span data-testid={`key-state-${role}`}>{savedLast4}</span>
          <Button
            size="sm"
            variant="outline"
            disabled={busy}
            onClick={() => onChange({ editingKey: true, apiKeyValue: "" })}
          >
            {t("changeKey")}
          </Button>
        </div>
      )}
      {draft.keyMode === "secret" && (draft.editingKey || !savedLast4) && (
        <PasswordInput
          aria-label={`${role} ${t("apiKey")}`}
          showLabel={t("showKey")}
          hideLabel={t("hideKey")}
          autoComplete="new-password"
          disabled={busy}
          value={draft.apiKeyValue}
          onChange={(e) => onChange({ apiKeyValue: e.target.value })}
        />
      )}
      {draft.keyMode === "env" && (
        <Input
          aria-label={`${role} ${t("envVarName")}`}
          disabled={busy}
          value={draft.envVarName}
          onChange={(e) => onChange({ envVarName: e.target.value })}
        />
      )}
      {draft.keyMode === "none" && <p className="text-xs text-muted-foreground">{t("keyNotNeeded")}</p>}
    </div>
  );
}

function AdvancedSection({
  role,
  draft,
  busy,
  onChange,
}: {
  role: RoleName;
  draft: RoleDraft;
  busy: boolean;
  onChange: (patch: Partial<RoleDraft>) => void;
}) {
  const t = useModelsT();
  const [open, setOpen] = useState(false);
  const supportsEffort =
    draft.protocol === "anthropic" ||
    (draft.protocol === "openai_compat" && draft.capabilities.reasoning === "effort");

  return (
    <div className="space-y-2 border-t pt-2">
      <button
        type="button"
        className="text-xs font-medium text-muted-foreground hover:text-foreground"
        onClick={() => setOpen((v) => !v)}
      >
        {t("advanced")}
      </button>
      {open && (
        <div className="grid grid-cols-1 gap-2 sm:grid-cols-3">
          <label className="text-xs">
            <span className="mb-1 block text-muted-foreground">{t("timeoutConnect")}</span>
            <Input
              aria-label={`${role} ${t("timeoutConnect")}`}
              type="number"
              min={1}
              max={60}
              disabled={busy}
              value={draft.timeout.connect}
              onChange={(e) => onChange({ timeout: { ...draft.timeout, connect: Number(e.target.value) } })}
            />
          </label>
          <label className="text-xs">
            <span className="mb-1 block text-muted-foreground">{t("timeoutIdle")}</span>
            <Input
              aria-label={`${role} ${t("timeoutIdle")}`}
              type="number"
              min={10}
              max={600}
              disabled={busy}
              value={draft.timeout.idle}
              onChange={(e) => onChange({ timeout: { ...draft.timeout, idle: Number(e.target.value) } })}
            />
          </label>
          <label className="text-xs">
            <span className="mb-1 block text-muted-foreground">{t("timeoutTotal")}</span>
            <Input
              aria-label={`${role} ${t("timeoutTotal")}`}
              type="number"
              min={60}
              max={3600}
              disabled={busy}
              value={draft.timeout.total}
              onChange={(e) => onChange({ timeout: { ...draft.timeout, total: Number(e.target.value) } })}
            />
          </label>
          {supportsEffort && (
            <label className="text-xs">
              <span className="mb-1 block text-muted-foreground">{t("reasoningEffort")}</span>
              <select
                aria-label={`${role} ${t("reasoningEffort")}`}
                disabled={busy}
                className="w-full rounded border px-2 py-1.5 text-sm"
                value={draft.reasoning.effort ?? "medium"}
                onChange={(e) =>
                  onChange({ reasoning: { ...draft.reasoning, effort: e.target.value as Effort } })
                }
              >
                <option value="low">{t("effortLow")}</option>
                <option value="medium">{t("effortMedium")}</option>
                <option value="high">{t("effortHigh")}</option>
                <option value="xhigh">{t("effortXHigh")}</option>
                <option value="max">{t("effortMax")}</option>
              </select>
            </label>
          )}
        </div>
      )}
    </div>
  );
}

function EndpointFields({
  role,
  draft,
  presets,
  preset,
  busy,
  onPreset,
  onProtocol,
  onPatch,
  onOpenCandidates,
}: {
  role: RoleName;
  draft: RoleDraft;
  presets: Preset[];
  preset: Preset | undefined;
  busy: boolean;
  onPreset: (id: string) => void;
  onProtocol: (p: Protocol) => void;
  onPatch: (next: Partial<RoleDraft>) => void;
  onOpenCandidates: () => void;
}) {
  const t = useModelsT();
  return (
    <>
      <div className="grid grid-cols-1 gap-3 sm:grid-cols-2">
        <label className="text-sm">
          <span className="mb-1 block font-medium">{t("preset")}</span>
          <select
            aria-label={`${role} ${t("preset")}`}
            disabled={busy}
            className="w-full rounded border px-2 py-1.5 text-sm"
            value={draft.presetId}
            onChange={(e) => onPreset(e.target.value)}
          >
            <option value="">{t("customPreset")}</option>
            {presets.map((p) => (
              <option key={p.id} value={p.id}>
                {p.name}
              </option>
            ))}
          </select>
        </label>
        <label className="text-sm">
          <span className="mb-1 block font-medium">{t("protocolLabel")}</span>
          <select
            aria-label={`${role} ${t("protocolLabel")}`}
            disabled={busy}
            className="w-full rounded border px-2 py-1.5 text-sm"
            value={draft.protocol}
            onChange={(e) => onProtocol(e.target.value as Protocol)}
          >
            <option value="anthropic">{t("protocolAnthropic")}</option>
            <option value="openai_compat">{t("protocolOpenaiCompat")}</option>
            <option value="gemini">{t("protocolGemini")}</option>
          </select>
        </label>
      </div>
      <div className="space-y-1">
        <label className="text-sm font-medium" htmlFor={`base-url-${role}`}>
          {t("baseUrl")}
        </label>
        <div className="flex items-center gap-2">
          <Input
            id={`base-url-${role}`}
            aria-label={`${role} ${t("baseUrl")}`}
            type="url"
            disabled={busy}
            placeholder={t("urlExample")}
            value={draft.baseUrl}
            onChange={(e) => onPatch({ baseUrl: e.target.value })}
          />
          {preset?.base_url && (
            <Button
              size="sm"
              variant="outline"
              disabled={busy || draft.baseUrl === preset.base_url}
              onClick={() => onPatch({ baseUrl: preset.base_url })}
            >
              {t("restoreDefault")}
            </Button>
          )}
        </div>
      </div>
      <div className="space-y-1">
        <div className="flex items-center justify-between gap-2">
          <label className="text-sm font-medium" htmlFor={`model-id-${role}`}>
            {t("modelId")}
          </label>
          <Button size="sm" variant="outline" disabled={busy} onClick={onOpenCandidates}>
            {t("fetchModels")}
          </Button>
        </div>
        <Input
          id={`model-id-${role}`}
          aria-label={`${role} ${t("modelId")}`}
          list={`catalog-models-${role}`}
          disabled={busy}
          value={draft.model}
          onChange={(e) => onPatch({ model: e.target.value })}
        />
        {preset?.models.length ? (
          <datalist id={`catalog-models-${role}`}>
            {preset.models.map((m) => (
              <option key={m.id} value={m.id} />
            ))}
          </datalist>
        ) : null}
      </div>
    </>
  );
}

type ProviderPanelProps = {
  role: RoleName;
  record: RoleRecord | undefined;
  presets: Preset[];
  revision: number;
  onSave: (role: RoleName, payload: RolePayload) => Promise<ModelConfigState | void>;
  onDeleteVision?: () => Promise<void>;
  saveNotice?: RoleSaveNotice | null;
  onClearNotice?: () => void;
};

/** Single-role model card following preset -> model -> key -> caps -> advanced -> check -> save. */
export function ProviderPanel({
  role,
  record,
  presets,
  revision,
  onSave,
  onDeleteVision,
  saveNotice,
  onClearNotice,
}: ProviderPanelProps) {
  const t = useModelsT();
  const [draft, setDraft] = useState<RoleDraft>(() => draftFromRecord(role, record, presets));
  const [busy, setBusy] = useState(false);
  const [checking, setChecking] = useState(false);
  const [check, setCheck] = useState<CheckResult | null>(null);
  const [candidatesOpen, setCandidatesOpen] = useState(false);
  const [capsOpen, setCapsOpen] = useState(false);
  const [statusMsg, setStatusMsg] = useState("");
  const [pendingConfirm, setPendingConfirm] = useState<{ messages: string[]; run: () => Promise<void> } | null>(null);

  const preset = presets.find((p) => p.id === draft.presetId);
  const meta = ROLE_META[role];
  const patch = (next: Partial<RoleDraft>) => {
    setStatusMsg("");
    onClearNotice?.();
    setDraft((prev) => ({ ...prev, ...next }));
  };

  const applyPreset = (presetId: string) => {
    const picked = presets.find((p) => p.id === presetId);
    if (!picked) {
      patch({ presetId: "" });
      return;
    }
    const firstModel = picked.models[0];
    const caps = defaultCapabilitiesFor(picked.protocol, picked.provider, firstModel);
    if (role === "vision") caps.vision = true;
    patch({
      presetId: picked.id,
      protocol: picked.protocol,
      provider: picked.provider,
      baseUrl: picked.base_url,
      model: firstModel?.id ?? draft.model,
      timeout: { ...picked.timeout },
      capabilities: caps,
      reasoning: defaultReasoningFor(picked.protocol, caps.reasoning, role),
      keyMode: picked.needs_key ? "secret" : "none",
    });
  };

  const applyProtocol = (protocol: Protocol) => {
    const caps = defaultCapabilitiesFor(protocol, draft.provider);
    if (role === "vision") caps.vision = true;
    patch({
      presetId: "",
      protocol,
      capabilities: caps,
      reasoning: defaultReasoningFor(protocol, caps.reasoning, role),
      timeout: { connect: 10, idle: DEFAULT_IDLE_S[protocol], total: 900 },
    });
  };

  const applyCandidate = (candidate: Candidate) => {
    const caps = { ...draft.capabilities };
    if (candidate.tool_call !== null) {
      caps.tool_calling = candidate.tool_call;
      if (!candidate.tool_call) caps.parallel_tool_calls = false;
    }
    if (candidate.vision !== null) caps.vision = candidate.vision;
    if (candidate.context_window) caps.context_window = candidate.context_window;
    patch({ model: candidate.id, capabilities: caps });
    setCandidatesOpen(false);
  };

  const executeSave = async () => {
    setBusy(true);
    setStatusMsg("");
    try {
      const next = await onSave(role, draftToPayload(draft));
      const updated = next?.roles?.[role];
      setDraft((prev) => ({ ...prev, apiKeyValue: "", editingKey: false, maskedKey: updated?.api_key ?? prev.maskedKey }));
      setStatusMsg(t("savedOk"));
    } catch (err) {
      const isConflict = err instanceof ModelsApiError && err.status === 409;
      setStatusMsg(isConflict ? t("staleConflict") : formatModelApiError(err, t));
    } finally {
      setBusy(false);
    }
  };

  const handleSave = () => {
    const warnings: string[] = [];
    const trimmedUrl = draft.baseUrl.trim();
    const hasSavedSecret = Boolean(record?.api_key.kind === "secret" && record.api_key.set);
    if (record && trimmedUrl !== record.base_url && hasSavedSecret) warnings.push(t("urlKeyWarn"));
    if (trimmedUrl.startsWith("http://") && !isLocalUrl(trimmedUrl)) warnings.push(t("httpWarn"));
    if (warnings.length) {
      setPendingConfirm({ messages: warnings, run: executeSave });
      return;
    }
    void executeSave();
  };

  const handleCheck = async () => {
    setChecking(true);
    setCheck(null);
    setStatusMsg("");
    try {
      setCheck(await checkRoleConfig(draftToPayload(draft)));
    } catch (err) {
      setStatusMsg(formatModelApiError(err, t));
    } finally {
      setChecking(false);
    }
  };

  const incomplete = !draft.model.trim() || !draft.baseUrl.trim();
  const checkBtnText = checking ? `${t("checking")} ${role}` : `${t("checkConnection")} ${role}`;

  return (
    <article data-testid={`role-card-${role}`} data-revision={revision} className="space-y-3 rounded-xl border bg-background p-4">
      <div className="flex flex-wrap items-start justify-between gap-2">
        <div className="flex items-center gap-2">
          <ProviderIcon icon={preset?.icon ?? ""} />
          <div>
            <h3 className="text-sm font-semibold">{t(meta.title)}</h3>
            <p className="text-xs text-muted-foreground">{t(meta.desc)}</p>
          </div>
        </div>
        {!record && <span className="rounded border px-2 py-0.5 text-xs text-muted-foreground">{t("roleUnconfigured")}</span>}
        {role === "vision" && record && onDeleteVision && (
          <Button
            size="sm"
            variant="destructive"
            disabled={busy}
            onClick={() =>
              setPendingConfirm({
                messages: [t("confirmRemoveVision")],
                run: async () => {
                  setBusy(true);
                  try {
                    await onDeleteVision();
                  } finally {
                    setBusy(false);
                  }
                },
              })
            }
          >
            {t("removeVision")}
          </Button>
        )}
      </div>

      <EndpointFields
        role={role}
        draft={draft}
        presets={presets}
        preset={preset}
        busy={busy}
        onPreset={applyPreset}
        onProtocol={applyProtocol}
        onPatch={patch}
        onOpenCandidates={() => setCandidatesOpen(true)}
      />
      <KeyField role={role} draft={draft} busy={busy} onChange={patch} />

      <div className="flex flex-wrap items-center justify-between gap-2 pt-1">
        <CapabilityBadges caps={capsToSummary(draft.capabilities)} />
        <Button size="sm" variant="outline" disabled={busy} onClick={() => setCapsOpen(true)}>
          {`${t("editCaps")} ${role}`}
        </Button>
      </div>

      <AdvancedSection role={role} draft={draft} busy={busy} onChange={patch} />

      <div className="flex flex-wrap items-center gap-2 pt-1">
        <Button size="sm" variant="outline" disabled={busy || checking || incomplete} onClick={() => void handleCheck()}>
          {checkBtnText}
        </Button>
        <Button size="sm" disabled={busy || incomplete} onClick={handleSave}>
          {`${t("save")} ${role}`}
        </Button>
        <SaveNoticeLine notice={saveNotice} statusMsg={statusMsg} />
      </div>

      {check && (
        <ul role="status" className="text-sm">
          <CheckStepLine label={t("checkConn")} value={check.connection} />
          <CheckStepLine label={t("checkTools")} value={check.tool_call} />
        </ul>
      )}
      {candidatesOpen && (
        <ModelCandidates
          protocol={draft.protocol}
          presetId={draft.presetId}
          preset={preset}
          baseUrl={draft.baseUrl}
          apiKey={draftToPayload(draft).api_key}
          apiKeyValue={draft.apiKeyValue || undefined}
          onSelect={applyCandidate}
          onClose={() => setCandidatesOpen(false)}
        />
      )}
      {capsOpen && (
        <CapsDialog
          modelLabel={draft.model}
          protocol={draft.protocol}
          capabilities={draft.capabilities}
          onSave={(capabilities) => {
            setCapsOpen(false);
            patch({ capabilities, reasoning: defaultReasoningFor(draft.protocol, capabilities.reasoning, role) });
          }}
          onClose={() => setCapsOpen(false)}
        />
      )}
      {pendingConfirm && (
        <ConfirmDialog
          messages={pendingConfirm.messages}
          onCancel={() => setPendingConfirm(null)}
          onConfirm={() => {
            const run = pendingConfirm.run;
            setPendingConfirm(null);
            void run();
          }}
        />
      )}
    </article>
  );
}
