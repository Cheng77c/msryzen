// An exclusion of failed samples that the graph's exclusion list does not hold yet (P3-D2). It stays
// here after the decision strip is gone, because the strip is what the way to do it used to hang on.
"use client";

import React, { useState } from "react";
import { toast } from "sonner";

import { useDecisionT } from "@/i18n/workbench-decision";
import {
  decisionLanded,
  runGraphExclusion,
  type ExcludeDeps,
  type ExclusionRemedyInfo,
} from "@/lib/run-decision";

export function ExclusionRemedy({
  info,
  deps,
  onDone,
}: {
  info: ExclusionRemedyInfo;
  deps: ExcludeDeps;
  onDone: () => void;
}) {
  const t = useDecisionT();
  const [busy, setBusy] = useState(false);
  const run = async () => {
    if (busy) return;
    setBusy(true);
    try {
      if (info.uncertain) {
        const u = info.uncertain;
        if (!(await decisionLanded(u.group, u.pass, u.action, 2, 500, 8000))) {
          toast.warning(t("wbDec.remedy.notYet"));
          return;
        }
      }
      const r = await runGraphExclusion(deps, info.samples, info.run);
      if (r === "busy") return;
      if (r === "ok") {
        toast.success(t("wbDec.graphDone"));
        onDone();
      } else if (r === "noSamples") {
        toast.warning(t("wbDec.graphNoSamples"));
        onDone();
      } else if (r === "changed") {
        toast.warning(t("wbDec.graphChanged"));
        onDone();
      } else toast.warning(t("wbDec.graphFailed"));
    } finally {
      setBusy(false);
    }
  };
  return (
    <div className="wb-decision" role="status" data-testid="wb-decision-remedy">
      <p className="wb-decision__note">
        {t(info.uncertain ? "wbDec.remedy.unsure" : "wbDec.remedy.text", { samples: info.samples.join("、") })}
      </p>
      <div className="wb-decision__acts">
        <button type="button" className="wb-decision__btn" data-testid="wb-decision-remedy-go" disabled={busy} onClick={() => void run()}>
          {t("wbDec.remedy.btn")}
        </button>
        <button type="button" className="wb-decision__btn" data-testid="wb-decision-remedy-dismiss" disabled={busy} onClick={onDone}>
          {t("wbDec.remedy.dismiss")}
        </button>
      </div>
    </div>
  );
}
