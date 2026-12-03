"use client";

import { useState } from "react";
import { createPortal } from "react-dom";
import { toast } from "sonner";
import { FolderOpen, X } from "lucide-react";
import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import { Label } from "@/components/ui/label";
import { FileTreeBrowser } from "../file-tree-browser";
import { startSweep } from "@/lib/sweep-api";
import type { StartSweepBody } from "@/lib/sweep-types";
import { useT, type TranslationKey } from "@/i18n";
import { useAutosearchT } from "@/i18n/autosearch";

/**
 * Optimization-mode registry. Each mode declares which tools it sweeps and
 * which file inputs it needs (mapped onto the existing StartSweepBody fields).
 *
 * EXTENSIBILITY ("留口子"): to add a future tool (e.g. MSPathFinder/ProMex),
 * append a SweepMode entry here + add backend support — the form renders it
 * generically with no JSX changes. A mode needing a brand-new request field
 * (beyond dataset/mzml/feature) would also need a StartSweepBody addition.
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
interface SweepMode {
  id: string;
  /** What the backend tunes (StartSweepBody.mode). */
  apiMode: "toppic" | "topfd" | "joint";
  labelKey: TranslationKey;
  tools: string[];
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

// TopFD and joint sweeps deconvolute the mzML themselves — their baseline is the
// default TopFD run — so they take no msalign: one from an unknown TopFD
// configuration would not be comparable with the loop's own deconvolutions.
const MZML_FILE: ModeFile = {
  key: "mzml", labelKey: "sweep.file.mzml", required: true, mapsTo: "mzml_path",
  hintKey: "sweep.file.mzmlHint",
};

const SWEEP_MODES: SweepMode[] = [
  {
    id: "toppic",
    apiMode: "toppic",
    labelKey: "sweep.mode.toppic",
    tools: ["toppic"],
    noteKey: "sweep.mode.toppicNote",
    files: [
      { key: "msalign", labelKey: "sweep.file.dataset", required: true, mapsTo: "dataset_path" },
      FEATURE_FILE,
    ],
  },
  {
    id: "topfd",
    apiMode: "topfd",
    labelKey: "sweep.mode.topfd",
    tools: ["topfd"],
    noteKey: "sweep.mode.topfdNote",
    files: [MZML_FILE],
  },
  {
    id: "topfd_toppic",
    apiMode: "joint",
    labelKey: "sweep.mode.joint",
    tools: ["topfd", "toppic"],
    noteKey: "sweep.mode.jointNote",
    files: [MZML_FILE],
  },
];

type BrowserTarget = FileKey | "fasta" | null;

function guessFeaturePath(msalign: string): string {
  if (msalign.endsWith(".msalign")) return msalign.slice(0, -8) + ".feature";
  const dot = msalign.lastIndexOf(".");
  return dot > 0 ? msalign.slice(0, dot) + ".feature" : msalign + ".feature";
}

export function StartSweepForm({
  onClose,
  onStarted,
  workspacePath,
  threadId,
}: {
  onClose: () => void;
  onStarted: (runId: string) => void;
  /** Current thread's workspace — the file browser opens here by default. */
  workspacePath?: string | null;
  /** Current thread — scopes the run to this thread's workspace. */
  threadId?: string | null;
}) {
  const t = useT();
  const as = useAutosearchT();
  const [modeId, setModeId] = useState(SWEEP_MODES[0].id);
  const mode = SWEEP_MODES.find((m) => m.id === modeId) ?? SWEEP_MODES[0];

  const [files, setFiles] = useState<Record<FileKey, string>>({
    msalign: "",
    mzml: "",
    feature: "",
  });
  const [featureTouched, setFeatureTouched] = useState(false);
  const [fastaPath, setFastaPath] = useState("");
  const [goalValue, setGoalValue] = useState<number>(0);
  const [maxCpuHours, setMaxCpuHours] = useState<number>(24);
  const [maxWallClockHours, setMaxWallClockHours] = useState<number>(24);
  const [maxDiskGb, setMaxDiskGb] = useState<number>(50);
  const [maxCycles, setMaxCycles] = useState<string>("");
  const [confirmationRuns, setConfirmationRuns] = useState<string>("");
  const [holdout, setHoldout] = useState(true);
  const [browser, setBrowser] = useState<BrowserTarget>(null);
  const [submitting, setSubmitting] = useState(false);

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
    const missing = mode.files.filter((f) => f.required && !files[f.key]?.trim());
    if (missing.length || !fastaPath || !goalValue) {
      toast.error(
        t("sweep.requiredFields", {
          files: mode.files
            .filter((f) => f.required)
            .map((f) => t(f.labelKey))
            .join(t("common.listSeparator")),
        }),
      );
      return;
    }
    const body: StartSweepBody = {
      mode: mode.apiMode,
      validation: holdout ? "holdout" : "none",
      dataset_path: "",
      fasta_path: fastaPath,
      feature_path: null,
      mzml_path: null,
      goal_value: goalValue,
      max_cpu_hours: maxCpuHours,
      max_wall_clock_hours: maxWallClockHours,
      max_disk_gb: maxDiskGb,
      max_cycles: maxCycles ? Number(maxCycles) : null,
      confirmation_runs: confirmationRuns ? Number(confirmationRuns) : 1,
      thread_id: threadId ?? null,
    };
    for (const f of mode.files) {
      const v = files[f.key]?.trim() || "";
      if (f.mapsTo === "dataset_path") body.dataset_path = v;
      else if (f.mapsTo === "mzml_path") body.mzml_path = v || null;
      else if (f.mapsTo === "feature_path") body.feature_path = v || null;
    }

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
      <div className="flex w-full max-w-md flex-col gap-3 rounded-lg bg-card p-4 shadow-lg">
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
            {SWEEP_MODES.map((m) => (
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
                {t(m.labelKey)}
              </button>
            ))}
          </div>
          <div className="text-[10px] leading-snug text-fg-muted">{t(mode.noteKey)}</div>
        </div>

        <form onSubmit={handleSubmit} className="flex flex-col gap-3">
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
              hint={f.hintKey ? t(f.hintKey) : undefined}
            />
          ))}

          <PathField
            label="FASTA"
            value={fastaPath}
            onChange={setFastaPath}
            onBrowse={() => setBrowser("fasta")}
          />

          <div className="flex flex-col gap-1">
            <Label className="text-xs">{t("sweep.goalPfm")}</Label>
            <Input
              type="number"
              min={1}
              value={goalValue || ""}
              onChange={(e) => setGoalValue(Number(e.target.value))}
              required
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
                    value={maxCycles}
                    onChange={(e) => setMaxCycles(e.target.value)}
                  />
                </div>
                <div className="flex flex-col gap-1">
                  <Label className="text-xs">{t("sweep.disk")}</Label>
                  <Input
                    type="number"
                    min={1}
                    value={maxDiskGb}
                    onChange={(e) => setMaxDiskGb(Number(e.target.value))}
                  />
                </div>
              </div>
              <label className="flex items-start gap-2">
                <input
                  type="checkbox"
                  className="mt-0.5"
                  checked={holdout}
                  onChange={(e) => setHoldout(e.target.checked)}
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
                  value={confirmationRuns}
                  onChange={(e) => setConfirmationRuns(e.target.value)}
                />
                <div className="text-[10px] text-fg-muted">
                  {t("sweep.confirmationRunsHint")}
                </div>
              </div>
            </div>
          </details>

          <div className="mt-1 flex justify-end gap-2">
            <Button
              type="button"
              variant="ghost"
              onClick={onClose}
              disabled={submitting}
            >
              {t("common.cancel")}
            </Button>
            <Button type="submit" disabled={submitting}>
              {submitting ? t("sweep.starting") : t("sweep.start")}
            </Button>
          </div>
        </form>
      </div>

      {browser !== null && (
        <FileTreeBrowser
          mode="file"
          initialPath={workspacePath ?? null}
          acceptExts={browser === "fasta" ? [".fasta", ".fa"] : EXT[browser]}
          onSelect={(p) => {
            if (browser === "fasta") setFastaPath(p);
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
