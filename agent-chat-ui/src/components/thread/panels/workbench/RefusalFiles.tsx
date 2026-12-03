// A run refused because of its input files says which files, and which passed
// (R1-PROD PD-2: `bad_files` / `ok_files`). Shown as a strip under the graph's
// header like the other notices, until it is dismissed or the next run starts.
"use client";

import React from "react";

import { interpolate, useLang, type Lang } from "@/i18n";
import { workbenchPaletteEn, workbenchPaletteZh, type WorkbenchPaletteT } from "@/i18n/workbench-palette";
import { refusalT } from "@/i18n/workbench-refusal";
import type { BadFile } from "@/lib/dag-run";
import { baseName, describeBadFile } from "@/lib/submit-refusal";

export function RefusalFiles({
  bad,
  ok,
  resubmit,
  onDismiss,
  lang: forced,
}: {
  bad: readonly BadFile[];
  ok: readonly string[];
  /** The backend's verdict: what is left still runs once the failed files are removed. */
  resubmit: boolean;
  onDismiss: () => void;
  /** The language to speak; the app's own when omitted. */
  lang?: Lang;
}) {
  const ctx = useLang();
  const lang = forced ?? ctx.lang;
  const t = refusalT(lang);
  const table = lang === "en" ? workbenchPaletteEn : workbenchPaletteZh;
  const wp: WorkbenchPaletteT = (key, params) => interpolate(table[key], params);
  return (
    <div role="alert" className="wb-refusal" data-testid="wb-refusal-files">
      <div className="wb-refusal__head">
        <strong>{t("wbRefuse.title", { count: bad.length })}</strong>
        <button type="button" className="wb-ghost" data-testid="wb-refusal-dismiss" onClick={onDismiss}>
          {t("wbRefuse.dismiss")}
        </button>
      </div>
      <ul className="wb-refusal__list">
        {bad.map((b, i) => (
          <li key={b.path} data-testid={`wb-refusal-bad-${i}`} title={b.path}>
            <span className="wb-refusal__name">{baseName(b.path)}</span>
            {" — "}
            {describeBadFile(b.reason, b.path, wp, t("wbRefuse.sep"))}
          </li>
        ))}
      </ul>
      {ok.length > 0 && (
        <details data-testid="wb-refusal-ok">
          <summary>{t("wbRefuse.okTitle", { count: ok.length })}</summary>
          <ul className="wb-refusal__list">
            {ok.map((p) => (
              <li key={p} title={p}>{baseName(p)}</li>
            ))}
          </ul>
        </details>
      )}
      <p className="wb-refusal__note">{t(resubmit ? "wbRefuse.resubmit" : "wbRefuse.fixFirst")}</p>
    </div>
  );
}
