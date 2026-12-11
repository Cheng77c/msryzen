// The project's sample manifests (P3-D1): import a samples.tsv or a 4-column manifest,
// read the versions, confirm what the assistant proposed, export, and choose which
// version the open graph runs and which of its samples are switched off.
// Confirming is a button here and nowhere else: the assistant has no way to do it.
"use client";

import React, { useCallback, useEffect, useRef, useState } from "react";

import { useSamplesT, type SamplesT } from "@/i18n/samples";
import {
  decideVersion,
  enabledRows,
  exportVersion,
  getVersion,
  importManifest,
  listManifests,
  toBase64,
  toggleExcluded,
  type ExportFormat,
  type ImportPreview,
  type ManifestSummary,
  type ManifestVersion,
  type SampleRow,
  type TabSamples,
} from "@/lib/sample-manifests";

type Props = {
  /** The workspace (project) folder of the conversation, or null when none is chosen. */
  project: string | null;
  threadId: string | null;
  /** The reference the open graph holds, if any. */
  activeRef: TabSamples | null;
  onUse: (next: TabSamples | null) => void;
  onClose: () => void;
};

const COLUMNS: Array<[keyof SampleRow, Parameters<SamplesT>[0]]> = [
  ["sample_key", "samples.col.key"],
  ["file", "samples.col.file"],
  ["experiment", "samples.col.experiment"],
  ["condition", "samples.col.condition"],
  ["bio_rep", "samples.col.bioRep"],
  ["tech_rep", "samples.col.techRep"],
  ["fraction", "samples.col.fraction"],
  ["plex", "samples.col.plex"],
  ["data_type", "samples.col.dataType"],
];

const baseOf = (path: string) => path.split(/[\\/]+/).filter(Boolean).pop() ?? path;

/** The switched-off samples a graph takes along to another version of the same manifest: the ones
 *  the new version still has (a sample new to it is on, one it no longer has drops out). Another
 *  manifest's sample keys mean nothing here, so nothing is carried to it. */
function carriedExclusions(active: TabSamples | null, manifestId: string, rows: readonly SampleRow[]): string[] {
  if (!active || active.manifest_id !== manifestId) return [];
  const keys = new Set(rows.map((r) => r.sample_key));
  return active.excluded.filter((k) => keys.has(k));
}

export function SamplesDialog({ project, threadId, activeRef, onUse, onClose }: Props) {
  const t = useSamplesT();
  const [manifests, setManifests] = useState<ManifestSummary[] | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [selectedId, setSelectedId] = useState<string | null>(activeRef?.manifest_id ?? null);
  const [versions, setVersions] = useState<ManifestVersion[]>([]);
  const [selectedVersion, setSelectedVersion] = useState<number | null>(activeRef?.version ?? null);
  const [message, setMessage] = useState<string | null>(null);
  // Each load carries the generation it was asked in; an answer for an older one is dropped.
  // `listGen` is for the manifest list, `gen` for the versions of one manifest, and `choice`
  // counts the user's own picks: a refresh asked before a pick must not move the selection after it.
  const gen = useRef(0);
  const listGen = useRef(0);
  const choice = useRef(0);
  const alive = useRef(true);
  useEffect(() => () => { alive.current = false; }, []);

  const loadVersions = useCallback(async (summary: ManifestSummary | undefined, want: number | null) => {
    const g = ++gen.current;
    if (!summary || !summary.latest) {
      setVersions([]);
      return;
    }
    const nums = Array.from({ length: summary.latest.version }, (_, i) => i + 1);
    const got = await Promise.all(nums.map((v) => getVersion(summary.manifest_id, v)));
    if (!alive.current || g !== gen.current) return;
    const failed = got.find((r) => !r.ok);
    if (failed && !failed.ok) {
      setError(failed.message);
      return;
    }
    const list = got.flatMap((r) => (r.ok ? [r.data] : []));
    setVersions(list);
    setSelectedVersion((cur) => {
      const pick = want ?? cur;
      return pick !== null && list.some((v) => v.version === pick) ? pick : summary.latest!.version;
    });
  }, []);

  const refresh = useCallback(async (select?: { id: string; version?: number }, askedAt?: number) => {
    if (!project) return;
    const g = ++listGen.current;
    // a pick the user made after the action that asked for this refresh was sent wins over it
    const picked = askedAt ?? choice.current;
    setError(null);
    const r = await listManifests(project);
    if (!alive.current || g !== listGen.current) return;
    if (!r.ok) {
      setError(r.message);
      setManifests([]);
      return;
    }
    const items = r.data.manifests;
    setManifests(items);
    if (picked !== choice.current) return;
    const id = select?.id ?? (items.some((m) => m.manifest_id === selectedId) ? selectedId : items[0]?.manifest_id ?? null);
    setSelectedId(id);
    await loadVersions(items.find((m) => m.manifest_id === id), select?.version ?? null);
  }, [project, selectedId, loadVersions]);

  useEffect(() => {
    void refresh();
    // once per open: later refreshes are asked for by an action
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [project]);

  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (e.key === "Escape") onClose();
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [onClose]);

  const selected = manifests?.find((m) => m.manifest_id === selectedId) ?? null;
  const version = versions.find((v) => v.version === selectedVersion) ?? null;
  const used = !!version && activeRef?.manifest_id === version.manifest_id && activeRef.version === version.version;
  const rows = version?.rows ?? [];

  const choose = (m: ManifestSummary) => {
    choice.current++;
    setSelectedId(m.manifest_id);
    setSelectedVersion(null);
    setMessage(null);
    void loadVersions(m, m.latest_confirmed_version ?? m.latest?.version ?? null);
  };

  const decide = async (to: "confirm" | "discard") => {
    if (!version) return;
    const r = await decideVersion(version.manifest_id, version.version, to, threadId);
    if (!alive.current) return;
    if (!r.ok) {
      setMessage(t("samples.actionFailed", { error: r.message }));
      return;
    }
    setMessage(t(to === "confirm" ? "samples.confirmed" : "samples.discarded", { version: version.version }));
    await refresh({ id: version.manifest_id, version: version.version });
  };

  const save = async (format: ExportFormat) => {
    if (!version) return;
    const r = await exportVersion(version.manifest_id, version.version, format);
    if (!alive.current) return;
    if (!r.ok) {
      setMessage(t("samples.export.failed", { error: r.message }));
      return;
    }
    const url = URL.createObjectURL(new Blob([r.data], { type: "text/plain;charset=utf-8" }));
    const a = document.createElement("a");
    a.href = url;
    a.download = format === "fragpipe" ? "fragpipe-files.fp-manifest" : "samples.tsv";
    document.body.appendChild(a);
    a.click();
    a.remove();
    setTimeout(() => URL.revokeObjectURL(url), 1000);
  };

  return (
    <div className="wb-samples__scrim" onMouseDown={(e) => { if (e.target === e.currentTarget) onClose(); }}>
      <div role="dialog" aria-modal="true" aria-label={t("samples.title")} className="wb-samples" data-testid="wb-samples">
        <div className="wb-samples__head">
          <strong>{t("samples.title")}</strong>
          <button type="button" className="wb-ghost" data-testid="wb-samples-close" onClick={onClose}>
            {t("samples.close")}
          </button>
        </div>
        {!project ? (
          <p className="wb-samples__note" data-testid="wb-samples-noproject">{t("samples.noProject")}</p>
        ) : (
          <div className="wb-samples__body">
            {error && (
              <div role="alert" className="wb-samples__error" data-testid="wb-samples-error">
                {t("samples.loadFailed", { error })}{" "}
                <button type="button" className="wb-ghost" onClick={() => void refresh()}>{t("samples.retry")}</button>
              </div>
            )}
            {message && <div role="status" className="wb-samples__msg" data-testid="wb-samples-msg">{message}</div>}
            {manifests === null && !error ? (
              <p className="wb-samples__note">{t("samples.loading")}</p>
            ) : (
              <>
                <section aria-label={t("samples.manifests")}>
                  {manifests && manifests.length === 0 && !error && (
                    <p className="wb-samples__note" data-testid="wb-samples-none">{t("samples.none")}</p>
                  )}
                  <div className="wb-samples__chips">
                    {(manifests ?? []).map((m) => (
                      <button
                        key={m.manifest_id}
                        type="button"
                        aria-pressed={m.manifest_id === selectedId}
                        data-testid={`wb-samples-manifest-${m.name}`}
                        className={"wb-samples__chip" + (m.manifest_id === selectedId ? " wb-samples__chip--on" : "")}
                        onClick={() => choose(m)}
                      >
                        {m.name}
                        {m.latest && (
                          <span className="wb-samples__sub">
                            {t("samples.latest", { version: m.latest.version, count: m.latest.n_rows ?? 0 })}
                          </span>
                        )}
                      </button>
                    ))}
                  </div>
                </section>

                {selected && (
                  <section aria-label={t("samples.versions")}>
                    <div className="wb-samples__chips" role="group" aria-label={t("samples.versions")}>
                      {versions.map((v) => (
                        <button
                          key={v.version}
                          type="button"
                          aria-pressed={v.version === selectedVersion}
                          data-testid={`wb-samples-version-${v.version}`}
                          data-status={v.status}
                          className={"wb-samples__chip" + (v.version === selectedVersion ? " wb-samples__chip--on" : "")}
                          onClick={() => { choice.current++; setSelectedVersion(v.version); setMessage(null); }}
                        >
                          {t("samples.version", { version: v.version })}
                          <span className="wb-samples__sub">
                            {t(`samples.status.${v.status}`)} · {t(`samples.origin.${v.origin}`)}
                          </span>
                        </button>
                      ))}
                    </div>
                  </section>
                )}

                {version && (
                  <section className="wb-samples__version" data-testid="wb-samples-detail">
                    {version.corrupt ? (
                      <p className="wb-samples__error">{t("samples.corrupt")}</p>
                    ) : (
                      <>
                        {version.status === "proposed" && (
                          <p className="wb-samples__note wb-samples__note--warn" data-testid="wb-samples-proposed">
                            {t("samples.proposedNote")}
                          </p>
                        )}
                        <div className="wb-samples__actions">
                          {version.status === "proposed" && (
                            <>
                              <button type="button" className="wb-ghost wb-samples__primary" data-testid="wb-samples-confirm" onClick={() => void decide("confirm")}>
                                {t("samples.confirm")}
                              </button>
                              <button type="button" className="wb-ghost" data-testid="wb-samples-discard" onClick={() => void decide("discard")}>
                                {t("samples.discard")}
                              </button>
                            </>
                          )}
                          {version.status !== "discarded" && !used && (
                            <button type="button" className="wb-ghost" data-testid="wb-samples-use"
                              onClick={() => onUse({ manifest_id: version.manifest_id, version: version.version, excluded: carriedExclusions(activeRef, version.manifest_id, rows) })}>
                              {t("samples.use")}
                            </button>
                          )}
                          {used && (
                            <button type="button" className="wb-ghost" data-testid="wb-samples-unuse" onClick={() => onUse(null)}>
                              {t("samples.unuse")}
                            </button>
                          )}
                          <button type="button" className="wb-ghost" data-testid="wb-samples-export-tsv" onClick={() => void save("samples.tsv")}>
                            {t("samples.export.tsv")}
                          </button>
                          <button type="button" className="wb-ghost" data-testid="wb-samples-export-fragpipe" onClick={() => void save("fragpipe")}>
                            {t("samples.export.fragpipe")}
                          </button>
                        </div>
                        <p className="wb-samples__note" data-testid="wb-samples-usednote">
                          {used ? t("samples.usedNote") : t("samples.unusedNote")}
                        </p>
                        <p className="wb-samples__note">{t("samples.export.droppedHint")}</p>
                        {used && activeRef && (
                          <p className="wb-samples__note" data-testid="wb-samples-count">
                            {t("samples.enabledCount", { on: enabledRows(rows, activeRef.excluded).length, total: rows.length })}
                          </p>
                        )}
                        <div className="wb-samples__tablewrap">
                          <table className="wb-samples__table">
                            <thead>
                              <tr>
                                {used && <th scope="col">{t("samples.col.include")}</th>}
                                {COLUMNS.map(([k, label]) => <th key={k} scope="col">{t(label)}</th>)}
                              </tr>
                            </thead>
                            <tbody>
                              {rows.map((r) => {
                                const off = used && !!activeRef && activeRef.excluded.includes(r.sample_key);
                                return (
                                  <tr key={r.sample_key} data-testid={`wb-samples-row-${r.sample_key}`} data-excluded={off ? "1" : "0"}>
                                    {used && activeRef && (
                                      <td>
                                        <input
                                          type="checkbox"
                                          checked={!off}
                                          aria-label={`${t("samples.col.include")} ${r.sample_key}`}
                                          data-testid={`wb-samples-include-${r.sample_key}`}
                                          onChange={() => onUse(toggleExcluded(activeRef, rows, r.sample_key))}
                                        />
                                      </td>
                                    )}
                                    {COLUMNS.map(([k]) => (
                                      <td key={k} title={k === "file" ? String(r[k] ?? "") : undefined}>
                                        {k === "file" ? baseOf(String(r[k] ?? "")) : (r[k] ?? "")}
                                      </td>
                                    ))}
                                  </tr>
                                );
                              })}
                            </tbody>
                          </table>
                        </div>
                      </>
                    )}
                  </section>
                )}

                <ImportPanel
                  project={project}
                  threadId={threadId}
                  selected={selected}
                  baseVersion={selected?.latest?.version ?? null}
                  pickMark={() => choice.current}
                  onDone={(id, v, name, askedAt) => {
                    setMessage(t("samples.import.done", { name, version: v }));
                    void refresh({ id, version: v }, askedAt);
                  }}
                />
              </>
            )}
          </div>
        )}
      </div>
    </div>
  );
}

function ImportPanel({
  project, threadId, selected, baseVersion, pickMark, onDone,
}: {
  project: string;
  threadId: string | null;
  selected: ManifestSummary | null;
  baseVersion: number | null;
  /** How many picks the user has made so far; read when a commit is sent. */
  pickMark: () => number;
  onDone: (manifestId: string, version: number, name: string, askedAt: number) => void;
}) {
  const t = useSamplesT();
  const [text, setText] = useState("");
  const [bytes, setBytes] = useState<Uint8Array | null>(null);
  const [fileName, setFileName] = useState("");
  const [target, setTarget] = useState<"new" | "next">("new");
  const [name, setName] = useState("");
  const [preview, setPreview] = useState<ImportPreview | null>(null);
  const [problem, setProblem] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);
  // An answer belongs to the content and target it was asked for; an edit since then drops it.
  const seq = useRef(0);
  const alive = useRef(true);
  useEffect(() => () => { alive.current = false; }, []);

  const invalidate = () => { seq.current++; setPreview(null); setProblem(null); };

  const run = async (commit: boolean) => {
    const content = bytes ? { content_b64: toBase64(bytes) } : text.trim() ? { text } : null;
    if (!content) { setProblem(t("samples.import.empty")); return; }
    const next = target === "next" && selected && baseVersion !== null;
    if (commit && !next && !name.trim()) { setProblem(t("samples.import.nameRequired")); return; }
    const my = ++seq.current;
    const askedAt = pickMark();
    setBusy(true);
    setProblem(null);
    const r = await importManifest({
      project, ...content, commit, thread_id: threadId,
      ...(next ? { manifest_id: selected.manifest_id, base_version: baseVersion } : { name: name.trim() }),
    });
    if (!alive.current || my !== seq.current) return;
    setBusy(false);
    if (!r.ok) {
      setPreview(r.errors.length > 0 ? { format: "", rows: [], errors: r.errors, valid: false, content_hash: null } : null);
      setProblem(r.errors.length > 0 ? null : r.message);
      return;
    }
    setPreview(r.data);
    if (commit && r.data.manifest_id && typeof r.data.version === "number") {
      onDone(r.data.manifest_id, r.data.version, next ? selected.name : name.trim(), askedAt);
      setText(""); setBytes(null); setFileName(""); setPreview(null);
    }
  };

  const pickFile = async (file: File | undefined) => {
    invalidate();
    if (!file) { setBytes(null); setFileName(""); return; }
    const buf = new Uint8Array(await file.arrayBuffer());
    if (!alive.current) return;
    setBytes(buf);
    setFileName(file.name);
  };

  return (
    <section className="wb-samples__import" aria-label={t("samples.import")} data-testid="wb-samples-import">
      <strong>{t("samples.import")}</strong>
      <p className="wb-samples__note">{t("samples.import.hint")}</p>
      <label className="wb-samples__field">
        <span>{t("samples.import.file")}</span>
        <input type="file" data-testid="wb-samples-file" onChange={(e) => void pickFile(e.target.files?.[0])} />
        {fileName && <em>{fileName}</em>}
      </label>
      <label className="wb-samples__field">
        <span>{t("samples.import.text")}</span>
        <textarea
          rows={4}
          value={text}
          data-testid="wb-samples-text"
          onChange={(e) => { setText(e.target.value); setBytes(null); setFileName(""); invalidate(); }}
        />
      </label>
      <div className="wb-samples__field" role="group" aria-label={t("samples.import.target")}>
        <span>{t("samples.import.target")}</span>
        <label>
          <input type="radio" name="wb-samples-target" checked={target === "new"} onChange={() => { setTarget("new"); invalidate(); }} />
          {t("samples.import.newManifest")}
        </label>
        {selected && baseVersion !== null && (
          <label>
            <input type="radio" name="wb-samples-target" data-testid="wb-samples-target-next" checked={target === "next"} onChange={() => { setTarget("next"); invalidate(); }} />
            {t("samples.import.nextVersion", { name: selected.name })}
          </label>
        )}
      </div>
      {target === "new" && (
        <label className="wb-samples__field">
          <span>{t("samples.import.name")}</span>
          <input type="text" value={name} data-testid="wb-samples-name" onChange={(e) => { setName(e.target.value); setProblem(null); }} />
        </label>
      )}
      <div className="wb-samples__actions">
        <button type="button" className="wb-ghost" disabled={busy} data-testid="wb-samples-preview" onClick={() => void run(false)}>
          {t("samples.import.preview")}
        </button>
        <button type="button" className="wb-ghost wb-samples__primary" disabled={busy || !preview?.valid} data-testid="wb-samples-commit" onClick={() => void run(true)}>
          {t("samples.import.commit")}
        </button>
      </div>
      {problem && <div role="alert" className="wb-samples__error" data-testid="wb-samples-import-problem">{problem}</div>}
      {preview && (
        <div data-testid="wb-samples-preview-result">
          {preview.format && (
            <p className="wb-samples__note">
              {t("samples.import.previewTitle", {
                format: t(`samples.format.${preview.format === "fragpipe" ? "fragpipe" : "samples.tsv"}`),
                count: preview.rows.length,
              })}
            </p>
          )}
          {preview.valid ? (
            <p className="wb-samples__note" data-testid="wb-samples-valid">{t("samples.import.valid")}</p>
          ) : (
            <>
              <p className="wb-samples__error">{t("samples.import.problems", { count: preview.errors.length })}</p>
              <ul className="wb-refusal__list" data-testid="wb-samples-problems">
                {preview.errors.map((e, i) => (
                  <li key={i} data-code={e.code}>
                    {/* the row is a file line; a message that already names its line is not prefixed again */}
                    {e.row !== null && e.row !== undefined && !/第 \d+ 行|Row \d+/.test(e.message) ? t("samples.import.row", { row: e.row }) : ""}
                    {e.message}
                  </li>
                ))}
              </ul>
            </>
          )}
        </div>
      )}
    </section>
  );
}
