"use client";

import { useEffect, useState } from "react";
import { createPortal } from "react-dom";
import { toast } from "sonner";
import { FolderOpen, X } from "lucide-react";
import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import { Label } from "@/components/ui/label";
import { FileTreeBrowser } from "../file-tree-browser";
import { listPrograms, startSweep } from "@/lib/sweep-api";
import type { ProgramMetadata, StartSweepBody, SweepMode as SweepApiMode } from "@/lib/sweep-types";
import { resolveTopDownDeconvTool, resolveTopDownSearchTool } from "@/lib/tool-registry/roles";
import type { RegistrySnapshot } from "@/lib/tool-registry/registry";
import { useToolRegistry } from "@/lib/tool-registry/useToolRegistry";
import { useT, type TranslationKey, type Translator } from "@/i18n";
import { useAutosearchT } from "@/i18n/autosearch";
import { StartProgramSection } from "./StartProgramSection";

/**
 * Optimization-mode registry. Each mode declares which stage it sweeps and
 * which file inputs it needs (mapped onto the existing StartSweepBody fields).
 *
 * EXTENSIBILITY: to add a future tool, append a SweepModeSpec entry
 * here + add backend support — the form renders it generically with no JSX
 * changes. A mode needing a brand-new request field (beyond dataset/mzml/feature)
 * would also need a StartSweepBody addition.
 */
type FileKey = "msalign" | "mzml" | "feature";
type FieldMap = "dataset_path" | "mzml_path" | "feature_path";

interface ModeFile {
  key: FileKey;
  labelKey: TranslationKey;
  required: boolean;
  mapsTo: FieldMap;
  hintKey?: TranslationKey;
}
interface SweepModeSpec {
  id: "search" | "deconv" | "joint";
  /** What the backend tunes (StartSweepBody.mode); null lets the backend infer. */
  apiMode: SweepApiMode | null;
  labelKey: TranslationKey;
  noteKey: TranslationKey;
  files: ModeFile[];
}

const EXT: Record<FileKey, string[]> = {
  msalign: [".msalign"],
  mzml: [".mzML", ".mzml"],
  feature: [".feature"],
};

const FEATURE_FILE: ModeFile = {
  key: "feature",
  labelKey: "sweep.file.feature",
  required: false,
  mapsTo: "feature_path",
  hintKey: "sweep.file.featureHint",
};

// Deconvolution and joint sweeps deconvolute the mzML themselves — their
// baseline is the default deconvolution run — so they take no msalign: one
// from an unknown deconvolution configuration would not be comparable with
// the loop's own deconvolutions.
const MZML_FILE: ModeFile = {
  key: "mzml", labelKey: "sweep.file.mzml", required: true, mapsTo: "mzml_path",
  hintKey: "sweep.file.mzmlHint",
};

function buildSweepModes(
  searchToolId: string | null,
  deconvToolId: string | null,
): SweepModeSpec[] {
  return [
    {
      id: "search",
      apiMode: searchToolId,
      labelKey: "sweep.mode.search",
      noteKey: "sweep.mode.searchNote",
      files: [
        { key: "msalign", labelKey: "sweep.file.dataset", required: true, mapsTo: "dataset_path" },
        FEATURE_FILE,
      ],
    },
    {
      id: "deconv",
      apiMode: deconvToolId,
      labelKey: "sweep.mode.deconv",
      noteKey: "sweep.mode.deconvNote",
      files: [MZML_FILE],
    },
    {
      id: "joint",
      apiMode: "joint",
      labelKey: "sweep.mode.joint",
      noteKey: "sweep.mode.jointNote",
      files: [MZML_FILE],
    },
  ];
}

type BrowserTarget = FileKey | "fasta" | "variant" | null;

const VARIANT_EXTS = [".vcf", ".tsv", ".csv", ".txt"];

function acceptExtsFor(target: Exclude<BrowserTarget, null>): string[] {
  if (target === "fasta") return [".fasta", ".fa"];
  if (target === "variant") return VARIANT_EXTS;
  return EXT[target];
}

function guessFeaturePath(msalign: string): string {
  if (msalign.endsWith(".msalign")) return msalign.slice(0, -8) + ".feature";
  const dot = msalign.lastIndexOf(".");
  return dot > 0 ? msalign.slice(0, dot) + ".feature" : msalign + ".feature";
}

interface SweepDraft {
  mode: SweepModeSpec;
  files: Record<FileKey, string>;
  fastaPath: string;
  selectedProgram: ProgramMetadata | null;
  objective: string;
  variantTablePath: string;
  parsedGoal: number | null;
  maxCpuHours: number;
  maxWallClockHours: number;
  maxDiskGb: number;
  maxCycles: string;
  confirmationRuns: string;
  holdout: boolean;
  threadId: string | null | undefined;
}

function buildStartSweepBody(d: SweepDraft): StartSweepBody {
  const goalVal = d.parsedGoal !== null && Number.isFinite(d.parsedGoal) ? d.parsedGoal : null;
  const body: StartSweepBody = {
    mode: d.mode.apiMode,
    validation: d.holdout ? "holdout" : "none",
    dataset_path: "",
    fasta_path: d.fastaPath.trim(),
    feature_path: null,
    mzml_path: null,
    goal_value: goalVal,
    max_cpu_hours: d.maxCpuHours,
    max_wall_clock_hours: d.maxWallClockHours,
    max_disk_gb: d.maxDiskGb,
    max_cycles: d.maxCycles ? Number(d.maxCycles) : null,
    confirmation_runs: d.confirmationRuns ? Number(d.confirmationRuns) : 1,
    thread_id: d.threadId ?? null,
  };
  if (d.selectedProgram) {
    body.program = d.selectedProgram.name;
    body.harness = "v2";
    body.objective = d.objective || d.selectedProgram.supported_objectives[0] || null;
    const supportsVariant = d.selectedProgram.supported_actions.includes("build_variant_fasta");
    const trimmedVariant = d.variantTablePath.trim();
    if (supportsVariant && trimmedVariant) body.variant_table_path = trimmedVariant;
  }
  for (const f of d.mode.files) {
    const v = d.files[f.key]?.trim() || "";
    if (f.mapsTo === "dataset_path") body.dataset_path = v;
    else if (f.mapsTo === "mzml_path") body.mzml_path = v || null;
    else if (f.mapsTo === "feature_path") body.feature_path = v || null;
  }
  return body;
}

type AdvancedOptionsProps = {
  maxCycles: string;
  maxDiskGb: number;
  holdout: boolean;
  confirmationRuns: string;
  onMaxCycles: (v: string) => void;
  onMaxDiskGb: (v: number) => void;
  onHoldout: (v: boolean) => void;
  onConfirmationRuns: (v: string) => void;
};

function AdvancedOptions(props: AdvancedOptionsProps) {
  const t = useT();
  const as = useAutosearchT();
  return (
    <details className="group rounded border border-line-strong bg-card p-2 text-xs">
      <summary className="cursor-pointer text-fg-muted">{t("sweep.advanced")}</summary>
      <div className="mt-2 flex flex-col gap-2">
        <div className="grid grid-cols-2 gap-2">
          <div className="flex flex-col gap-1">
            <Label className="text-xs">{as("as.maxCycles")}</Label>
            <Input
              type="number"
              min={1}
              placeholder={as("as.unlimited")}
              value={props.maxCycles}
              onChange={(e) => props.onMaxCycles(e.target.value)}
            />
          </div>
          <div className="flex flex-col gap-1">
            <Label className="text-xs">{t("sweep.disk")}</Label>
            <Input
              type="number"
              min={1}
              value={props.maxDiskGb}
              onChange={(e) => props.onMaxDiskGb(Number(e.target.value))}
            />
          </div>
        </div>
        <label className="flex items-start gap-2">
          <input
            type="checkbox"
            className="mt-0.5"
            checked={props.holdout}
            onChange={(e) => props.onHoldout(e.target.checked)}
          />
          <span className="flex flex-col gap-0.5">
            <span className="text-xs text-foreground">{t("sweep.holdout")}</span>
            <span className="text-[10px] text-fg-muted">{t("sweep.holdoutHint")}</span>
          </span>
        </label>
        <div className="flex flex-col gap-1">
          <Label className="text-xs">{t("sweep.confirmationRuns")}</Label>
          <Input
            type="number"
            min={1}
            placeholder="1"
            value={props.confirmationRuns}
            onChange={(e) => props.onConfirmationRuns(e.target.value)}
          />
          <div className="text-[10px] text-fg-muted">{t("sweep.confirmationRunsHint")}</div>
        </div>
      </div>
    </details>
  );
}

type StartSweepFormProps = {
  onClose: () => void;
  onStarted: (runId: string) => void;
  /** Current thread's workspace — the file browser opens here by default. */
  workspacePath?: string | null;
  /** Current thread — scopes the run to this thread's workspace. */
  threadId?: string | null;
};

function resolveSweepModes(
  snap: Pick<RegistrySnapshot, "tools">,
  t: Translator,
): { modes: SweepModeSpec[]; roleParams: { search: string; deconv: string } } {
  const searchTool = resolveTopDownSearchTool(snap);
  const deconvTool = resolveTopDownDeconvTool(snap);
  return {
    modes: buildSweepModes(searchTool?.id ?? null, deconvTool?.id ?? null),
    roleParams: {
      search: searchTool?.label ?? t("sweep.role.search"),
      deconv: deconvTool?.label ?? t("sweep.role.deconv"),
    },
  };
}

/** Fail closed in deconv mode when `/api/tools` has not resolved a builtin deconv id:
 *  submitting `mode: null` with `mzml_path` would silently fall back to `joint` on the backend. */
const isModeBlocked = (mode: SweepModeSpec): boolean => mode.id === "deconv" && !mode.apiMode;

export function StartSweepForm({ onClose, onStarted, workspacePath, threadId }: StartSweepFormProps) {
  const t = useT();
  const as = useAutosearchT();
  const registry = useToolRegistry(threadId);
  const { modes: sweepModes, roleParams } = resolveSweepModes(registry, t);
  const [modeId, setModeId] = useState<SweepModeSpec["id"]>("search");
  const mode = sweepModes.find((m) => m.id === modeId) ?? sweepModes[0];
  const modeBlocked = isModeBlocked(mode);

  const [files, setFiles] = useState<Record<FileKey, string>>({
    msalign: "",
    mzml: "",
    feature: "",
  });
  const [featureTouched, setFeatureTouched] = useState(false);
  const [fastaPath, setFastaPath] = useState("");
  const [programs, setPrograms] = useState<ProgramMetadata[]>([]);
  const [programName, setProgramName] = useState<string>("");
  const [objective, setObjective] = useState<string>("");
  const [variantTablePath, setVariantTablePath] = useState("");
  const [goalValue, setGoalValue] = useState<string>("");
  const [maxCpuHours, setMaxCpuHours] = useState<number>(24);
  const [maxWallClockHours, setMaxWallClockHours] = useState<number>(24);
  const [maxDiskGb, setMaxDiskGb] = useState<number>(50);
  const [maxCycles, setMaxCycles] = useState<string>("");
  const [confirmationRuns, setConfirmationRuns] = useState<string>("");
  const [holdout, setHoldout] = useState(true);
  const [browser, setBrowser] = useState<BrowserTarget>(null);
  const [submitting, setSubmitting] = useState(false);

  useEffect(() => {
    let active = true;
    listPrograms()
      .then((list) => {
        if (!active || list.length === 0) return;
        setPrograms(list);
        setProgramName(list[0].name);
        setObjective(list[0].supported_objectives[0] ?? "balanced");
      })
      .catch(() => {
        /* Legacy backends without /programs keep the classic form behavior. */
      });
    return () => {
      active = false;
    };
  }, []);

  const selectedProgram = programs.find((p) => p.name === programName) ?? null;

  const handleSelectProgram = (nextName: string) => {
    setProgramName(nextName);
    const nextProg = programs.find((p) => p.name === nextName);
    if (!nextProg) return;
    const supported = nextProg.supported_objectives;
    if (supported.length > 0) {
      setObjective(supported[0]);
    }
  };

  const setFile = (key: FileKey, v: string) => {
    setFiles((prev) => {
      const next = { ...prev, [key]: v };
      if (key === "msalign" && !featureTouched && v) {
        next.feature = guessFeaturePath(v);
      }
      return next;
    });
  };

  const handleSubmit = async (ev: React.FormEvent) => {
    ev.preventDefault();
    if (modeBlocked) {
      toast.error(t("sweep.modeUnavailable"));
      return;
    }
    const parsedGoal = goalValue.trim() ? Number(goalValue) : null;
    const goalMissing = !selectedProgram && (parsedGoal === null || !Number.isFinite(parsedGoal) || parsedGoal <= 0);
    const missing = mode.files.filter((f) => f.required && !files[f.key]?.trim());
    if (missing.length || !fastaPath.trim() || goalMissing) {
      const reqFiles = mode.files
        .filter((f) => f.required)
        .map((f) => t(f.labelKey))
        .join(t("common.listSeparator"));
      toast.error(
        selectedProgram
          ? as("as.form.requiredV2Fields", { files: reqFiles })
          : t("sweep.requiredFields", { files: reqFiles }),
      );
      return;
    }
    const body = buildStartSweepBody({
      mode,
      files,
      fastaPath,
      selectedProgram,
      objective,
      variantTablePath,
      parsedGoal,
      maxCpuHours,
      maxWallClockHours,
      maxDiskGb,
      maxCycles,
      confirmationRuns,
      holdout,
      threadId,
    });

    setSubmitting(true);
    try {
      const res = await startSweep(body);
      toast.success(as("as.started", { id: res.run_id }));
      onStarted(res.run_id);
    } catch (e) {
      toast.error(as("as.startFailed", { message: (e as Error).message }));
    } finally {
      setSubmitting(false);
    }
  };

  const modal = (
    <div className="fixed inset-0 z-50 flex items-center justify-center bg-black/40 p-4">
      <div className="flex max-h-[90vh] w-full max-w-md flex-col gap-3 overflow-y-auto rounded-lg bg-card p-4 shadow-lg">
        <div className="flex items-center justify-between">
          <h3 className="text-sm font-semibold text-foreground">{as("as.startTitle")}</h3>
          <button
            type="button"
            onClick={onClose}
            className="rounded p-1 hover:bg-muted"
            aria-label={as("as.close")}
          >
            <X className="size-4 text-fg-muted" />
          </button>
        </div>

        {/* Optimization mode */}
        <div className="flex flex-col gap-1.5">
          <Label className="text-xs">{t("sweep.optimizationScope")}</Label>
          <div className="flex gap-1 rounded-lg bg-muted p-1">
            {sweepModes.map((m) => (
              <button
                key={m.id}
                type="button"
                onClick={() => setModeId(m.id)}
                className={`flex-1 rounded-md px-2 py-1.5 text-xs font-medium transition ${
                  m.id === modeId
                    ? "bg-card font-medium text-foreground shadow-sm"
                    : "text-fg-muted hover:text-foreground"
                }`}
              >
                {t(m.labelKey, roleParams)}
              </button>
            ))}
          </div>
          <div className="text-[10px] leading-snug text-fg-muted">{t(mode.noteKey, roleParams)}</div>
        </div>

        <form onSubmit={handleSubmit} className="flex flex-col gap-3">
          <StartProgramSection
            programs={programs}
            selectedProgram={selectedProgram}
            selectedObjective={objective}
            variantTablePath={variantTablePath}
            onSelectProgram={handleSelectProgram}
            onSelectObjective={setObjective}
            onVariantTableChange={setVariantTablePath}
            onBrowseVariantTable={() => setBrowser("variant")}
          />

          {/* Mode-specific file inputs */}
          {mode.files.map((f) => (
            <PathField
              key={f.key}
              label={t(f.labelKey)}
              value={files[f.key]}
              onChange={(v) => {
                if (f.key === "feature") setFeatureTouched(true);
                setFile(f.key, v);
              }}
              onBrowse={() => setBrowser(f.key)}
              hint={f.hintKey ? t(f.hintKey, roleParams) : undefined}
            />
          ))}

          <PathField
            label="FASTA"
            value={fastaPath}
            onChange={setFastaPath}
            onBrowse={() => setBrowser("fasta")}
          />

          <div className="flex flex-col gap-1">
            <Label className="text-xs">
              {selectedProgram ? as("as.form.goalOptional") : t("sweep.goalPfm")}
            </Label>
            <Input
              data-testid="goal-value-input"
              type="number"
              min={1}
              value={goalValue}
              onChange={(e) => setGoalValue(e.target.value)}
              required={!selectedProgram}
            />
          </div>

          <div className="grid grid-cols-2 gap-2">
            <div className="flex flex-col gap-1">
              <Label className="text-xs">{t("sweep.cpuBudget")}</Label>
              <Input
                type="number"
                min={0.1}
                step={0.1}
                value={maxCpuHours}
                onChange={(e) => setMaxCpuHours(Number(e.target.value))}
              />
            </div>
            <div className="flex flex-col gap-1">
              <Label className="text-xs">{t("sweep.wallClockBudget")}</Label>
              <Input
                type="number"
                min={0.1}
                step={0.1}
                value={maxWallClockHours}
                onChange={(e) => setMaxWallClockHours(Number(e.target.value))}
              />
            </div>
          </div>

          <AdvancedOptions
            maxCycles={maxCycles}
            maxDiskGb={maxDiskGb}
            holdout={holdout}
            confirmationRuns={confirmationRuns}
            onMaxCycles={setMaxCycles}
            onMaxDiskGb={setMaxDiskGb}
            onHoldout={setHoldout}
            onConfirmationRuns={setConfirmationRuns}
          />

          <div className="mt-1 flex justify-end gap-2">
            <Button
              type="button"
              variant="ghost"
              onClick={onClose}
              disabled={submitting}
            >
              {t("common.cancel")}
            </Button>
            <Button type="submit" disabled={submitting || modeBlocked}>
              {submitting ? t("sweep.starting") : t("sweep.start")}
            </Button>
          </div>
        </form>
      </div>

      {browser !== null && (
        <FileTreeBrowser
          mode="file"
          initialPath={workspacePath ?? null}
          acceptExts={acceptExtsFor(browser)}
          onSelect={(p) => {
            if (browser === "fasta") setFastaPath(p);
            else if (browser === "variant") setVariantTablePath(p);
            else {
              if (browser === "feature") setFeatureTouched(true);
              setFile(browser, p);
            }
            setBrowser(null);
          }}
          onCancel={() => setBrowser(null)}
        />
      )}
    </div>
  );

  if (typeof document === "undefined") return null;
  return createPortal(modal, document.body);
}

function PathField({
  label,
  value,
  onChange,
  onBrowse,
  hint,
}: {
  label: string;
  value: string;
  onChange: (v: string) => void;
  onBrowse: () => void;
  hint?: string;
}) {
  const as = useAutosearchT();
  return (
    <div className="flex flex-col gap-1">
      <Label className="text-xs">{label}</Label>
      <div className="flex gap-1">
        <Input
          aria-label={label}
          value={value}
          onChange={(e) => onChange(e.target.value)}
          placeholder={as("as.pathPlaceholder")}
          className="flex-1 font-mono text-xs"
        />
        <Button
          type="button"
          variant="outline"
          size="sm"
          className="shrink-0 gap-1 px-2"
          onClick={onBrowse}
        >
          <FolderOpen className="size-3" />
          {as("as.browse")}
        </Button>
      </div>
      {hint && <div className="text-[10px] text-fg-muted">{hint}</div>}
    </div>
  );
}
