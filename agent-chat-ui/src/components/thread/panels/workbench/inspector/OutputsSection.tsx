// OutputsSection — the products this step's run claimed (design §12.1), each
// shown through the viewer its artifact type registers (§11).
//
// A claimed product can be a directory (philosopher's workspace, a Bruker
// .d). Which one it is comes from the backend: `/list-dir` lists a directory
// and refuses a regular file, so asking it settles the question — the name
// cannot, since plenty of directories carry an extension and plenty of files
// carry none.
"use client";

import React, { useEffect, useState } from "react";
import { FileText, Folder } from "lucide-react";

import { useT } from "@/i18n";
import { useNodeDetailT } from "@/i18n/node-detail";
import { registryCache, type RegistryTool } from "@/lib/tool-registry/registry";
import { fetchNodeArtifacts, type NodeArtifacts } from "@/lib/node-output";
import { browseThreadId } from "../../../shell/tabs/lib/list-dir";
import { AdaptInViewer, OpenInViewer } from "../viewers/OpenInViewer";
import { pickViewer, viewerFor } from "../viewers/registry";

/** Fallback only: used while `/node-artifacts` is unavailable (an older backend,
 *  an error). Normally the button follows the `viewers` each product declares;
 *  these types mirror `viewer-td` declarations in `packs/_formats/types.yaml`. */
const VIEWER_TD_ARTIFACT_TYPES = new Set(["mzml", "prsm_tsv", "proteoform_tsv"]);
const VIEWER_TD_FILE_RE = /(?:\.mzml|(?:^|[_\-.])(?:prsm|proteoform)[^/]*\.tsv)$/i;

function hasViewerTdFallbackOutput(
  outputFiles: readonly string[],
  tool: RegistryTool | undefined,
  toolName: string | null,
): boolean {
  const resolved = tool ?? (toolName ? registryCache.byName[toolName] : undefined);
  if (resolved?.declared_outputs?.length) {
    return resolved.declared_outputs.some((out) => VIEWER_TD_ARTIFACT_TYPES.has(out.type));
  }
  return outputFiles.some((file) => {
    const base = file.split("/").pop() ?? file;
    return VIEWER_TD_FILE_RE.test(base);
  });
}

type DirEntry = { name: string; is_dir: boolean; size?: number };
/** null = not asked yet; the probe decides which of the two bodies renders. */
type Probe = null | { kind: "file" } | { kind: "dir"; entries: DirEntry[] };

const escapeRe = (s: string) => s.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");

/** A manifest output pattern (`*.tsv`, `interact-*.pep.xml`) against a name. */
function globMatches(pattern: string, name: string): boolean {
  const rx = new RegExp(
    "^" + pattern.split("*").map(escapeRe).join(".*") + "$",
    "i",
  );
  return rx.test(name);
}

/** The artifact type of one product: the declared output whose pattern it
 *  matches. Null when the tool declares none — then the default viewer. */
export function typeOfOutput(
  path: string,
  tool: RegistryTool | undefined,
): string | null {
  const name = path.split("/").pop() || path;
  for (const o of tool?.declared_outputs ?? []) {
    if (globMatches(o.pattern, name)) return o.type;
  }
  return null;
}

export function OutputsSection({
  nodeId,
  outputFiles,
  tool,
  toolName,
  running = false,
}: {
  nodeId: string | null;
  outputFiles: string[];
  /** The run is still going: no products yet is expected, not a finding. */
  running?: boolean;
  /** The registry entry for this step's tool — its `declared_outputs` name
   *  each product's type. */
  tool: RegistryTool | undefined;
  /** The step's tool id. Separate from `tool` because an unregistered tool has
   *  no registry entry but still has a name. */
  toolName: string | null;
}) {
  const t = useT();
  const nd = useNodeDetailT();
  const [selected, setSelected] = useState<string | null>(null);
  const [recipeId, setRecipeId] = useState("");
  const [probe, setProbe] = useState<Probe>(null);
  // undefined = not asked yet, null = unavailable, else the backend's answer.
  const [arts, setArts] = useState<NodeArtifacts | null | undefined>(undefined);
  // Bumped by "retry" after a failed declaration request.
  const [artsAttempt, setArtsAttempt] = useState(0);
  // Keyed by the products themselves, not their count: same count, other files,
  // is another question.
  const productsKey = outputFiles.join("\n");
  const nProducts = outputFiles.length;

  useEffect(() => {
    setSelected(null);
    setRecipeId("");
    setProbe(null);
  }, [nodeId]);

  useEffect(() => {
    setRecipeId("");
  }, [productsKey, running]);

  // One request per (node, products, attempt); the answer of a superseded request
  // is dropped, and the fetch carries its own total time limit.
  useEffect(() => {
    setArts(undefined);
    if (!nodeId || nProducts === 0) return;
    const ctl = new AbortController();
    void fetchNodeArtifacts(nodeId, { signal: ctl.signal })
      .then((a) => {
        if (!ctl.signal.aborted) setArts(a.ok ? a.data : null);
      })
      .catch(() => {
        /* superseded */
      });
    return () => ctl.abort();
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [nodeId, productsKey, artsAttempt, running]);

  useEffect(() => {
    if (!selected) {
      setProbe(null);
      return;
    }
    let cancelled = false;
    void (async () => {
      try {
        const r = await fetch("/api/list-dir", {
          method: "POST",
          headers: { "content-type": "application/json" },
          body: JSON.stringify({ path: selected, thread_id: browseThreadId() }),
        });
        if (cancelled) return;
        if (!r.ok) {
          setProbe({ kind: "file" }); // not a directory — show it as a file
          return;
        }
        const body = (await r.json()) as { entries?: DirEntry[] };
        if (!cancelled) setProbe({ kind: "dir", entries: body.entries ?? [] });
      } catch {
        if (!cancelled) setProbe({ kind: "file" }); // offline — try the viewer
      }
    })();
    return () => {
      cancelled = true;
    };
  }, [selected]);

  if (!nodeId || outputFiles.length === 0) {
    return (
      <section className="nd-sec" data-testid="outputs-section">
        <h4 className="nd-sec__title">{nd("nd.results.files")}</h4>
        <div className="nd-empty" data-testid="outputs-empty">
          {!nodeId
            ? t("workbench.outputs.notRunYet")
            : running
              ? nd("nd.results.running")
              : t("workbench.outputs.noneThisRun")}
        </div>
      </section>
    );
  }

  // The viewer for a product: the first one it declares that is available and
  // registered; with no declaration to go on, by its type as before. The 结果
  // section already shows this run's facts above the products, so no viewer
  // repeats them here (`showFacts={false}`).
  const declared = arts?.artifacts.find((a) => a.path === selected)?.viewers;
  const picked = pickViewer(declared);
  const Viewer = picked?.component ?? viewerFor(typeOfOutput(selected ?? "", tool));
  // The button follows the declarations. Where the selected product's own viewer
  // already carries it, the header does not repeat it.
  const canOpen = arts
    ? arts.artifacts.some((a) => a.viewers.some((v) => v.id === "viewer-td" && v.available)) ||
      (!running && Boolean(arts.recipe_available))
    : arts === null && hasViewerTdFallbackOutput(outputFiles, tool, toolName);
  const recipes = !running && !canOpen ? (arts?.recipe_candidates ?? []) : [];
  const selectedRecipe = recipes.some((recipe) => recipe.recipe_id === recipeId) ? recipeId : "";
  const canAdapt = !canOpen && recipes.length === 0 && Boolean(arts?.adapt_available);
  const ownButton = picked?.id === "viewer-td" && probe?.kind === "file";

  return (
    <section className="nd-sec" data-testid="outputs-section">
      <div className="nd-sec__head">
        <h4 className="nd-sec__title">
          {nd("nd.results.files")}
          <span className="nd-sec__count">{outputFiles.length}</span>
        </h4>
        {nodeId && canOpen && !ownButton && <OpenInViewer nodeId={nodeId} />}
        {nodeId && recipes.length > 0 && (
          <>
            <select
              data-testid="recipe-select"
              aria-label={t("workbench.outputs.selectRecipe")}
              value={selectedRecipe}
              onChange={(event) => setRecipeId(event.target.value)}
            >
              <option value="">{t("workbench.outputs.selectRecipe")}</option>
              {recipes.map((recipe) => (
                <option key={recipe.recipe_id} value={recipe.recipe_id}>
                  {recipe.name || recipe.recipe_id}{recipe.version ? ` (v${recipe.version})` : ""}
                </option>
              ))}
            </select>
            {selectedRecipe && <OpenInViewer nodeId={nodeId} recipeId={selectedRecipe} />}
          </>
        )}
        {nodeId && canAdapt && <AdaptInViewer nodeId={nodeId} />}
      </div>
      <div className="nd-files">
        {outputFiles.map((f) => {
          const name = f.split("/").pop() || f;
          const dir = f.slice(0, Math.max(0, f.length - name.length - 1));
          const isSel = f === selected;
          const isDir = isSel && probe?.kind === "dir";
          const type = typeOfOutput(f, tool);
          const ext = name.includes(".") ? name.split(".").pop()!.toUpperCase() : null;
          return (
            <button
              key={f}
              type="button"
              data-testid={`output-item-${f}`}
              aria-current={isSel ? "true" : undefined}
              className={"nd-fileRow" + (isSel ? " nd-fileRow--sel" : "")}
              title={f}
              onClick={() => setSelected(isSel ? null : f)}
            >
              {isDir ? (
                <Folder size={14} strokeWidth={1.6} aria-hidden />
              ) : (
                <FileText size={14} strokeWidth={1.6} aria-hidden />
              )}
              <span className="nd-fileRow__name">{name}</span>
              <span className="nd-fileRow__type">
                {isDir ? nd("nd.results.dir") : type ?? ext ?? ""}
              </span>
              {dir && (
                <span className="nd-fileRow__dir">{nd("nd.results.inDir", { dir })}</span>
              )}
            </button>
          );
        })}
      </div>

      {arts === null && (
        <div className="nd-empty" data-testid="outputs-decl-failed">
          {t("workbench.outputs.declFailed")}{" "}
          <button
            type="button"
            className="nd-btn nd-btn--sm"
            data-testid="outputs-decl-retry"
            onClick={() => setArtsAttempt((n) => n + 1)}
          >
            {t("workbench.preview.retry")}
          </button>
        </div>
      )}

      {probe?.kind === "dir" && (
        <div className="nd-dir" data-testid="output-entries">
          {probe.entries.length === 0 ? (
            <div className="nd-empty">{t("workbench.outputs.emptyDir")}</div>
          ) : (
            probe.entries.map((e) => (
              <div
                key={e.name}
                className="nd-dir__row"
                data-testid={`output-entry-${e.name}`}
              >
                {e.is_dir ? (
                  <Folder size={13} strokeWidth={1.6} aria-hidden />
                ) : (
                  <FileText size={13} strokeWidth={1.6} aria-hidden />
                )}
                <span>{e.name}</span>
              </div>
            ))
          )}
        </div>
      )}

      {probe?.kind === "file" && selected && (
        <div className="nd-preview">
          <Viewer nodeId={nodeId} outputFiles={[selected]} showFacts={false} />
        </div>
      )}
    </section>
  );
}
