"use client";
import { useState } from "react";
import { Button } from "@/components/ui/button";
import {
  Dialog,
  DialogContent,
  DialogDescription,
  DialogTitle,
} from "@/components/ui/dialog";
import { Input } from "@/components/ui/input";
import { useModelsT } from "@/i18n/models";
import type {
  ModelCapabilities,
  PromptCacheMode,
  Protocol,
  ReasoningMode,
} from "@/lib/models";

function BoolSelect({
  label,
  value,
  disabled = false,
  onChange,
}: {
  label: string;
  value: boolean;
  disabled?: boolean;
  onChange: (next: boolean) => void;
}) {
  const t = useModelsT();
  return (
    <label className="flex items-center justify-between gap-3 text-sm">
      {label}
      <select
        aria-label={label}
        disabled={disabled}
        className="rounded border p-1.5"
        value={value ? "1" : "0"}
        onChange={(e) => onChange(e.target.value === "1")}
      >
        <option value="1">{t("capYes")}</option>
        <option value="0">{t("capNo")}</option>
      </select>
    </label>
  );
}

function ProtocolCapFields({
  isAnthropic,
  draft,
  onPatch,
}: {
  isAnthropic: boolean;
  draft: ModelCapabilities;
  onPatch: (patch: Partial<ModelCapabilities>) => void;
}) {
  const t = useModelsT();
  return (
    <>
      {isAnthropic && (
        <>
          <BoolSelect
            label={t("strictTools")}
            value={draft.strict_tools}
            onChange={(v) => onPatch({ strict_tools: v })}
          />
          <BoolSelect
            label={t("inputExamples")}
            value={draft.input_examples}
            onChange={(v) => onPatch({ input_examples: v })}
          />
          <BoolSelect
            label={t("deferLoading")}
            value={draft.defer_loading}
            onChange={(v) => onPatch({ defer_loading: v })}
          />
        </>
      )}
      <label className="flex items-center justify-between gap-3 text-sm">
        {t("reasoningMode")}
        <select
          aria-label={t("reasoningMode")}
          disabled={isAnthropic}
          className="rounded border p-1.5"
          value={draft.reasoning}
          onChange={(e) => {
            const mode = e.target.value as ReasoningMode;
            onPatch({
              reasoning: mode,
              reasoning_field: mode === "field" ? draft.reasoning_field || "reasoning_content" : null,
            });
          }}
        >
          {isAnthropic ? (
            <option value="adaptive">{t("reasoningAdaptive")}</option>
          ) : (
            <>
              <option value="none">{t("reasoningNone")}</option>
              <option value="effort">{t("reasoningEffort")}</option>
              <option value="field">{t("reasoningField")}</option>
            </>
          )}
        </select>
      </label>
      <label className="flex items-center justify-between gap-3 text-sm">
        {t("promptCache")}
        <select
          aria-label={t("promptCache")}
          className="rounded border p-1.5"
          value={draft.prompt_cache}
          onChange={(e) => onPatch({ prompt_cache: e.target.value as PromptCacheMode })}
        >
          {isAnthropic && <option value="explicit">{t("cacheExplicit")}</option>}
          <option value="implicit">{t("cacheImplicit")}</option>
          <option value="none">{t("cacheNone")}</option>
        </select>
      </label>
    </>
  );
}

/** Edit declared model capabilities with protocol constraints enforced cleanly. */
export function CapsDialog({
  modelLabel,
  protocol,
  capabilities,
  onSave,
  onClose,
}: {
  modelLabel: string;
  protocol: Protocol;
  capabilities: ModelCapabilities;
  onSave: (capabilities: ModelCapabilities) => void;
  onClose: () => void;
}) {
  const t = useModelsT();
  const [draft, setDraft] = useState<ModelCapabilities>(capabilities);
  const patch = (next: Partial<ModelCapabilities>) => setDraft((prev) => ({ ...prev, ...next }));

  return (
    <Dialog open onOpenChange={(open) => !open && onClose()}>
      <DialogContent className="h-fit w-[min(28rem,94vw)] gap-3 p-5">
        <DialogTitle>{t("editCaps")}</DialogTitle>
        <DialogDescription className="font-mono">{modelLabel || "—"}</DialogDescription>
        <BoolSelect
          label={t("capTool")}
          value={draft.tool_calling}
          onChange={(v) => patch({ tool_calling: v, parallel_tool_calls: v ? draft.parallel_tool_calls : false })}
        />
        <BoolSelect
          label={t("parallelToolCalls")}
          value={draft.parallel_tool_calls}
          disabled={!draft.tool_calling}
          onChange={(v) => patch({ parallel_tool_calls: v })}
        />
        <BoolSelect
          label={t("capVision")}
          value={draft.vision}
          onChange={(v) => patch({ vision: v })}
        />
        <ProtocolCapFields isAnthropic={protocol === "anthropic"} draft={draft} onPatch={patch} />
        <label className="flex items-center justify-between gap-3 text-sm">
          {t("contextWindow")}
          <Input
            aria-label={t("contextWindow")}
            className="w-36"
            type="number"
            min={1}
            step={1}
            value={draft.context_window}
            onChange={(e) => patch({ context_window: Math.max(1, Number(e.target.value) || 1) })}
          />
        </label>
        <label className="flex items-center justify-between gap-3 text-sm">
          {t("maxOutputTokens")}
          <Input
            aria-label={t("maxOutputTokens")}
            className="w-36"
            type="number"
            min={1}
            step={1}
            value={draft.max_output_tokens}
            onChange={(e) => patch({ max_output_tokens: Math.max(1, Number(e.target.value) || 1) })}
          />
        </label>
        <div className="flex justify-end gap-2">
          <Button variant="outline" onClick={onClose}>
            {t("cancel")}
          </Button>
          <Button onClick={() => onSave(draft)}>{t("save")}</Button>
        </div>
      </DialogContent>
    </Dialog>
  );
}
