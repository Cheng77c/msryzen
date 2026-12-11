"use client";

import { FolderOpen } from "lucide-react";
import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import { Label } from "@/components/ui/label";
import { useAutosearchT } from "@/i18n/autosearch";
import type { ProgramMetadata } from "@/lib/sweep-types";
import { objectiveLabel } from "./run/harness-helpers";

type StartProgramSectionProps = {
  programs: ProgramMetadata[];
  selectedProgram: ProgramMetadata | null;
  selectedObjective: string;
  variantTablePath: string;
  onSelectProgram: (name: string) => void;
  onSelectObjective: (objective: string) => void;
  onVariantTableChange: (path: string) => void;
  onBrowseVariantTable: () => void;
};

export function StartProgramSection(props: StartProgramSectionProps) {
  const {
    programs,
    selectedProgram,
    selectedObjective,
    variantTablePath,
    onSelectProgram,
    onSelectObjective,
    onVariantTableChange,
    onBrowseVariantTable,
  } = props;
  const as = useAutosearchT();

  if (programs.length === 0 || !selectedProgram) return null;

  const supportsVariantFasta = selectedProgram.supported_actions.includes("build_variant_fasta");

  return (
    <div className="flex flex-col gap-2.5 rounded-lg border border-line bg-surface-2 p-2.5">
      <div className="flex flex-col gap-1">
        <Label htmlFor="sweep-program-select" className="text-xs">
          {as("as.form.program")}
        </Label>
        <select
          id="sweep-program-select"
          data-testid="program-select"
          value={selectedProgram.name}
          onChange={(e) => onSelectProgram(e.target.value)}
          className="h-9 w-full rounded-md border border-input bg-card px-2.5 text-xs text-foreground outline-none focus-visible:ring-2 focus-visible:ring-ring"
        >
          {programs.map((prog) => (
            <option key={prog.name} value={prog.name}>
              {prog.title}
            </option>
          ))}
        </select>
        {selectedProgram.description && (
          <p className="text-[11px] leading-snug text-fg-muted">{selectedProgram.description}</p>
        )}
        {selectedProgram.phase_names.length > 0 && (
          <div className="mt-0.5 flex flex-wrap items-center gap-1" data-testid="program-phases">
            <span className="text-[10px] font-medium text-fg-subtle">{as("as.form.phases")}:</span>
            {selectedProgram.phase_names.map((phase) => (
              <span
                key={phase}
                className="rounded-full bg-muted px-2 py-0.5 font-mono text-[10px] text-fg-muted"
              >
                {phase}
              </span>
            ))}
          </div>
        )}
      </div>

      {selectedProgram.supported_objectives.length > 0 && (
        <div className="flex flex-col gap-1">
          <Label htmlFor="sweep-objective-select" className="text-xs">
            {as("as.form.objective")}
          </Label>
          <select
            id="sweep-objective-select"
            data-testid="objective-select"
            value={selectedObjective}
            onChange={(e) => onSelectObjective(e.target.value)}
            className="h-9 w-full rounded-md border border-input bg-card px-2.5 text-xs text-foreground outline-none focus-visible:ring-2 focus-visible:ring-ring"
          >
            {selectedProgram.supported_objectives.map((obj) => (
              <option key={obj} value={obj}>
                {objectiveLabel(obj, as)}
              </option>
            ))}
          </select>
        </div>
      )}

      {supportsVariantFasta && (
        <div className="flex flex-col gap-1" data-testid="variant-table-field">
          <Label htmlFor="sweep-variant-table" className="text-xs">
            {as("as.form.variantTable")}
          </Label>
          <div className="flex gap-1">
            <Input
              id="sweep-variant-table"
              value={variantTablePath}
              onChange={(e) => onVariantTableChange(e.target.value)}
              placeholder={as("as.pathPlaceholder")}
              className="flex-1 font-mono text-xs"
            />
            <Button
              type="button"
              variant="outline"
              size="sm"
              className="shrink-0 gap-1 px-2"
              onClick={onBrowseVariantTable}
            >
              <FolderOpen className="size-3" />
              {as("as.browse")}
            </Button>
          </div>
          <div className="text-[10px] text-fg-muted">{as("as.form.variantTableHint")}</div>
        </div>
      )}
    </div>
  );
}
