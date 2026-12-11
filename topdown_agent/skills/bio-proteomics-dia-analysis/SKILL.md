---
name: bio-proteomics-dia-analysis
description: Analyzes data-independent acquisition (DIA) proteomics by scoring reconstructed fragment-chromatogram peak groups against a decoy null with tool:diann (library-free directDIA, library-based, or deep-learning predicted-library routes), Spectronaut, OpenSWATH, and EncyclopeDIA. Frames the deliverable around q-value LEVEL (precursor/peptide/protein-group) and CONTEXT (run vs experiment-wide/global) rather than a bare "1% FDR", and around the duty-cycle-vs-selectivity acquisition tradeoff (window design, staggered demultiplexing, diaPASEF, narrow-window Astral). Use when identifying and quantifying proteins from DIA mass spectrometry runs and filtering tool:diann report (`report.tsv` or `report.parquet`) / matrix output. Building the spectral library itself is spectral-libraries; normalization and protein roll-up is quantification; statistical testing of the matrix is differential-abundance.
compatibility: "需要 Python：pandas（标准分析环境已含）。"
metadata:
  pack: bottomup
  index-line: "DIA 蛋白组鉴定与定量：tool:diann/Spectronaut/OpenSWATH、directDIA 与库搜索、q 值层级"
  tool-type: "cli"
  primary-tool: "diann"
---

## Version Compatibility

The product's tool:diann adapter is validated with **1.8.2-beta8**. Read
`find_tools(op='describe', tool=...)` for tool:diann to inspect the program version and
`input_compatibility`; a program marked available still needs input validation.
Format observations are hints and never block execution. Version-matched native
`.speclib` and text libraries with arbitrary filenames remain eligible. A filename
change does not convert contents. Suggest conversion only when Parquet metadata
was read successfully and the installed engine version declares no native support;
otherwise describe compatibility as unverified and let the engine attempt the input.

For a confirmed flat Parquet table requiring conversion, invoke the background `convert_library` tool rather than running Python scripts directly in bash:

```python
convert_library(source_path="source.parquet", output_path="results/new-library.tsv")
# If metadata lacks RT units and sampled RTs confirm >1% negatives, supply:
# convert_library(source_path="source.parquet", output_path="results/new-library.tsv",
#                 rt_unit="irt", rt_basis="Sampled RTs <0 ...%; physical time excluded; no source unit metadata.")
```

Choose `rt_unit` only from `'minutes'`, `'seconds'`, or `'irt'`; conversion preserves numeric RT values without rescaling. When `convert_library` runs in background, end the turn and wait for the completion wake notice instead of polling in tight loops.

**Judging the retention-time scale.** The unit is a claim about the producer's column,
so check it against the receipt's `rt_sample` (count, min, 1/5/50/95/99% quantiles, max,
`negative_fraction`) before trusting it. Minutes and seconds are physical times and are
never negative; a column with more than 1% negative sampled values is on an index or
normalised scale, and the converter refuses a minutes or seconds claim and identifies `irt`.
Because conversion preserves RT values without rescaling, when source schema/field metadata
lacks unit annotations and sampled RTs exceed the 1% negative threshold, declare `rt_unit='irt'`
and cite the sampled negative statistics (alongside any producer documentation or calibration
record if present) in `rt_basis`, then note the absent source unit metadata in downstream reports.
For minor negative outliers (at most 1%), inspect the outliers and source notes first. Among
non-negative columns, compare the range with the gradient length: minutes stay within it,
seconds reach about sixty times it. Producer documentation or schema metadata outranks any
range reading; cite the evidence used in `rt_basis`, and never guess `seconds` vs `minutes`
from positive values alone. The new TSV and `.tsv.source.json` receipt retain source/output
digests, every scalar column, modifications, decoy annotations, transition/precursor counts,
and a row mapping. `convert_library(action="verify", ...)` compares each output field with
its source. Preserve both files. Run a minimal read with the installed engine before a full
search and record its version and log; `engine_read_verified=false` in the receipt means
that step is still outstanding. Conversion checks cannot establish identification or FDR.

Nested columns, ambiguous headers, unknown fragment encodings/nonzero Flags,
missing required fields, or nonnegative columns with completely unidentifiable units need
an explicit compatible export. Report that concrete limitation. Do not install or download
an engine/reader;
if a compatible engine is necessary, leave that decision to the user. Existing
text-transition, version-matched `.speclib`, and library-free routes remain
subject to their normal checks. tool:diann's
[versioned text-library documentation](https://github.com/vdemichev/DiaNN/blob/1.8.1/README.md#spectral-library-formats)
describes required fields; the
[current format documentation](https://github.com/vdemichev/DiaNN#spectral-library-formats)
must not be used to infer an older adapter's capabilities.

Engine examples cover tool:diann 1.8.x (`report.tsv`) and 1.9+/2.0 (`report.parquet`), with pandas 2.2+ and pyarrow 15+

Before using code patterns, verify installed versions match. If versions differ:
- Python: `pip show <package>` then `help(module.function)` to check signatures
- CLI: `<tool> --version` then `<tool> --help` to confirm flags

If code throws ImportError, AttributeError, or TypeError, introspect the installed
package and adapt the example to match the actual API rather than retrying.

# DIA Analysis -- Scoring Reconstructed Peak Groups Against a Decoy Null, Filtered at the Right q-Value Context

**"Identify and quantify proteins from my DIA runs"** -> Reconstruct, per candidate peptide, a set of co-eluting fragment extracted-ion chromatograms (XICs) and score whether that peak group is real against a decoy null -- because every wide-isolation-window MS2 is chimeric, so the problem is deconvolution and peak-group scoring, not spectrum matching.
- CLI: tool:diann (`--fasta-search`) for library-free (directDIA) discovery and quantification (call `load_skill("tool:diann")` for CLI examples)
- CLI: tool:diann (`--lib predicted.speclib`) for the deep-learning predicted-library route (the modern default)
- CLI: tool:diann (`--lib experimental.tsv`) for an experimental or chromatogram library
- CLI: `OpenSwathWorkflow` + `pyprophet` when explicit run/experiment/global FDR contexts must be auditable

Scope: this skill OWNS running the DIA search engine and FILTERING its output at the correct q-value level and context. Building the library (experimental, chromatogram, predicted) -> spectral-libraries. Normalization, MaxLFQ roll-up, and matrix summarization -> quantification. Statistical testing of the protein matrix -> differential-abundance. Loading raw vendor/mzML data -> data-import. OUT OF SCOPE: DDA spectrum-to-peptide matching (peptide-identification); pathway enrichment of the hit list; acquiring the data (the analyst inherits the window design from the core facility).

## The Single Most Important Modern Insight -- The q-Value Context Is a Study-Design Choice, Not a Default

1. **DIA quantification is peak-group SCORING against a decoy null, not spectrum matching.** Gillet 2012 inverted DDA: instead of asking "what peptide is this spectrum", DIA asks, per library peptide, "does a co-eluting peak group of this peptide's expected fragments exist in the chimeric MS2 stream". Decoys are shuffled or reversed peptide queries scored identically; the q-value is the expected fraction of accepted IDs that are decoy-like false peak groups. The count of "proteins found" is therefore a function of the decoy-calibrated threshold, never a quality metric in itself.

2. **"1% FDR" is meaningless without naming the LEVEL and the CONTEXT -- state both.** LEVEL = precursor vs peptide vs protein-group (filtering precursors at 1% does NOT give proteins at 1%; control both). CONTEXT = run-specific vs experiment-wide vs global (Rosenberger 2017). Naively filtering N runs at per-run 1% inflates the experiment-wide error: 1% per run accumulates false positives across the union, severe at hundreds-to-thousands of runs. For a cross-run matrix, filter on the GLOBAL protein-group q-value, not the per-run one. The column chosen (`Q.Value` vs `Global.PG.Q.Value`) is the decision.

3. **The predicted-library route is now the default recommendation.** Library-based search is sensitive but capped by an ill-matched library (wrong organism/tissue/mods silently limits coverage with no error). Library-free directDIA finds sample-specific content but its larger implicit search space can INFLATE IDs if FDR is not controlled across the two-pass process -- worst on wide-window chimeric data. The compromise the field converged on: predict an in-silico library for the whole FASTA digest (tool:diann built-in predictor, or Prosit/AlphaPeptDeep) and search against THAT, getting directDIA's "no wet-lab library" with library-based's bounded, better-calibrated search.

## Tool Taxonomy

| Tool / method | Citation | Mechanism / role | When |
|---------------|----------|------------------|------|
| tool:diann | Demichev 2020 | Deep-NN peak-group scoring + interference correction + QuantUMS quant; library-free, predicted, or library-based | Default for high-throughput, large cohorts, diaPASEF, Astral; free, scriptable |
| Spectronaut | Biognosys (commercial) | directDIA+ pipeline with in-app DL prediction; mature GUI/QC | Regulated/clinical work, polished QC, mixed vendors, when licensed |
| OpenSWATH + PyProphet | Rost 2014; Rosenberger 2017 | Classic peptide-centric extraction + semi-supervised scoring with explicit run/experiment/global q-contexts | When auditable FDR-context control is required; library-based ONLY, needs iRT/RT alignment |
| EncyclopeDIA / Walnut | Searle 2018 | Chromatogram-library search (.dlib/.elib) + GPF; Walnut = library-free mode | Building project-specific chromatogram-library depth on Orbitrap |
| FragPipe (MSFragger-DIA / DIA-Umpire) | -- | Spectrum-centric via pseudo-spectra + Philosopher FDR; tool:ionquant explicit MBR-FDR | Unified DDA+DIA shop in the MSFragger ecosystem |
| Skyline | MacCoss lab | Targeted/visual peak inspection and demultiplexing; not a discovery engine | Manual peak curation, PRM, library curation -- the microscope, not the engine |
| AlphaDIA | Mann lab | Open transformer-based end-to-end Python; AlphaPeptDeep predictions | Cutting-edge open research, Astral, Python-native pipelines |
| Library build | (route OUT) | Experimental/chromatogram/predicted library construction | -> spectral-libraries |
| Stats on the matrix | (route OUT) | Normalization, roll-up, moderated testing | -> quantification, differential-abundance |

Tool leadership moves fast (Astral, AlphaDIA, tool:diann releases). Confirm the current recommended engine and version for the specific instrument before committing rather than hard-coding "tool:diann is best".

## Decision Tree by Scenario

| Scenario | Recommended | Why |
|----------|-------------|-----|
| Discovery cohort, no wet-lab library | tool:diann predicted route (`--fasta-search --gen-spec-lib`, see `load_skill("tool:diann")`) then search against it | Bounded, better-calibrated search vs raw directDIA; the modern default |
| Quick single-run discovery, Astral 2-Th data | tool:diann library-free (directDIA) | Near-non-chimeric MS2 makes directDIA trustworthy |
| Have a deep experimental/chromatogram library | tool:diann library-based route (`--lib library.tsv`, no `--fasta-search`) | Targeted extraction is most sensitive when the library matches |
| Need auditable run/experiment/global FDR for a regulated submission | OpenSWATH + PyProphet | Explicit q-value contexts per Rosenberger 2017 |
| Building chromatogram-library depth for one project on Orbitrap | EncyclopeDIA (GPF) -> .elib -> tool:diann | Empirical RT and real fragmentation in the project's own LC |
| Large cohort (hundreds-thousands of runs) | tool:diann `--reanalyse`, filter on `Global.PG.Q.Value` | Two-pass global FDR controls cross-run error accumulation |
| Staggered/overlapping acquisition | Demultiplex at conversion FIRST, then any engine | Skipping demux silently keeps wide-window interference |
| PTM / peptidoform-resolved work | tool:diann `--peptidoforms` + matched variable mods | Peptidoform-resolved target-decoy scoring |

Default when uncertain: tool:diann with the predicted-library route (`--fasta-search --gen-spec-lib --reanalyse`), letting `--mass-acc 0` auto-optimize, then filter `Q.Value <= 0.01 & PG.Q.Value <= 0.01` per run and `Global.PG.Q.Value <= 0.01` for cross-run matrices.

## tool:diann Output and Correct Filtering

Main report format depends on the installed engine/adapter version: inspect `find_tools(op='describe', ...)` for tool:diann (`declared_outputs`) and the workflow node output directory before reading. tool:diann 1.8.x (the bundled adapter) writes the main report as TSV (`report.tsv`), whereas 1.9+/2.0 write Apache Parquet (`report.parquet`). Matrices stay TSV. Never hard-code `report.parquet` on 1.8.x or assume `report.tsv` on 1.9+. Filter on q-value columns BEFORE pivoting to a matrix.

```
report.tsv              # main report on tool:diann 1.8.x (check declared_outputs / output dir)
report.parquet          # main report on tool:diann 1.9+ / 2.0
report.stats.tsv        # per-run statistics
report.pg_matrix.tsv    # protein-group wide matrix
report.pr_matrix.tsv    # precursor wide matrix (verify exact dotting vs installed version)
report.gg_matrix.tsv    # gene-group wide matrix
report-lib.tsv          # generated library (if --gen-spec-lib)
```

```python
from pathlib import Path
import pandas as pd, numpy as np

out_dir = Path('diann_out')
report = (
    pd.read_parquet(out_dir / 'report.parquet')
    if (out_dir / 'report.parquet').is_file()
    else pd.read_csv(out_dir / 'report.tsv', sep='\t', low_memory=False)
)

# Per-run filter: both LEVELS. Add Global.PG.Q.Value for the cross-run matrix.
filt = report[(report['Q.Value'] <= 0.01) &
              (report['PG.Q.Value'] <= 0.01) &
              (report['Global.PG.Q.Value'] <= 0.01)]  # 0.01 = standard 1% FDR

# Pivot to a protein matrix from the filtered long report.
pg = filt.pivot_table(index='Protein.Group', columns='Run', values='PG.MaxLFQ', aggfunc='first')
pg = np.log2(pg.replace(0, np.nan))  # tool:diann writes 0 for not-quantified; log2(0) = -Inf
```

The `*_matrix.tsv` files apply an EXTRA 5% run-specific protein FDR (tool:diann default, `--matrix-spec-q`), so the matrix protein count can be lower than the report count. A report-vs-matrix mismatch is EXPECTED, not a bug -- do not panic and do not compare the two counts as if they should match.

### Main-report columns and filter scope (checked against the local tool:diann 1.8.x binary)

- The binary ships no `--help` text, so only what it prints is relied on here: the report header lists `Q.Value`, `PG.Q.Value`, `Global.Q.Value`, `Global.PG.Q.Value`, `Lib.Q.Value`, `Lib.PG.Q.Value`, and the score columns `Evidence`, `CScore`, `Decoy.Evidence`, `Decoy.CScore`; the option table has `--decoy-report`, `--protein-qvalue`, `--matrix-qvalue`, and the run prints "Output will be filtered at <q> precursor & protein-level FDR". Anything not stated here was not verified; read the run log and the command line.
- `Decoy.Evidence` and `Decoy.CScore` are continuous scores, not a decoy flag. Never drop rows with `Decoy.Evidence == 0` or treat a non-zero value as "is a decoy". Whether decoy rows are present at all depends on the run's `--decoy-report` setting; check the command, do not infer it from these columns.
- 1% FDR filtering uses the q-value columns per level: precursor `Q.Value` and protein group `PG.Q.Value`; for cross-run tables add `Global.Q.Value` / `Global.PG.Q.Value`. `Lib.Q.Value` / `Lib.PG.Q.Value` are present only when the library was generated from this batch's data; use them only if this report has them, and take the columns and command of this run as the authority. State which columns and thresholds were applied.
- Reconcile per-run counts with `<report prefix>.stats.tsv` (`Precursors.Identified`, `Proteins.Identified`): count rows of the filtered main report per run and compare. If the numbers differ, check the filter columns and thresholds first (and whether protein counts are protein groups), before attributing it to the data.

## Per-Method Failure Modes

### Library-free (directDIA)
**Trigger:** `--fasta-search` on wide-window (25-Th SWATH) data without two-pass global FDR.
**Mechanism:** building the library from the same data then quantifying it reuses the data twice; the large implicit search space inflates IDs when decoys are not controlled across both passes.
**Symptom:** implausibly high protein counts, poor reproducibility across replicates.
**Fix:** keep `--reanalyse` (two-pass global FDR) ON and filter on `Global.PG.Q.Value`; prefer the predicted-library route on chimeric data.

### Library-based
**Trigger:** library organism/tissue/modifications/gradient do not match the sample.
**Mechanism:** targeted extraction can only find what is in the library; a mismatched library caps coverage with no error.
**Symptom:** low ID counts, conserved-peptide bias (e.g. a human library on a mouse sample finds only conserved peptides).
**Fix:** match the library to the biology (mods especially); regenerate via spectral-libraries or switch to the predicted route.

### Cross-run cohort FDR
**Trigger:** filtering N runs at per-run `Q.Value <= 0.01` and unioning.
**Mechanism:** 1% per run accumulates across the union -> experiment-wide error far above 1%.
**Symptom:** inflated total protein list; irreproducible "hits" in differential testing.
**Fix:** filter on `Global.PG.Q.Value <= 0.01` (and optionally `Lib.PG.Q.Value <= 0.01`) for the matrix.

### Match-between-runs (MBR)
**Trigger:** treating MBR-transferred quant values as equally confident as directly identified ones.
**Mechanism:** transferring an ID by RT/m/z/CCS matching can be a false transfer, especially for low-abundance precursors; MBR has its OWN FDR.
**Symptom:** spurious low-abundance quant filling missing values that should stay missing.
**Fix:** rely on tool:diann's global/empirical-library q-values (tool:ionquant uses an explicit MBR-FDR model); do not disable `--reanalyse` then trust per-run counts.

### Staggered acquisition
**Trigger:** running staggered/overlapping data through any engine without demultiplexing.
**Mechanism:** the engine sees the wide physical window, keeping all the interference the staggering was meant to remove.
**Symptom:** noisy directDIA, poor selectivity on data that should be clean.
**Fix:** demultiplex at conversion via tool:msconvert (call `load_skill("tool:msconvert")` for demultiplexing filter flags) before search.

## Quantitative Thresholds

| Threshold | Source | Rationale |
|-----------|--------|-----------|
| Precursor q-value `<= 0.01` | tool:diann default (`--qvalue 0.01`) | Standard 1% per-precursor FDR (run context). |
| `Global.PG.Q.Value <= 0.01` | Rosenberger 2017 | Experiment-wide protein-group FDR for cross-run matrices; run-specific PG q-value is NOT enough for a cohort. |
| Matrix run-specific PG filter `0.05` | tool:diann default (`--matrix-spec-q`) | Extra 5% run-specific protein FDR applied only when building matrices -> report vs matrix count differs (expected). |
| `Lib.(PG.)Q.Value <= 0.01` | Demichev recommendation | For very large cohorts, also filter the global library-pass q-values to keep experiment-wide FDR honest. |
| Points per peak `>= 6` across FWHM | community rule of thumb | Below this, quant precision and peak detection degrade; drives window/cycle design. |
| Mass accuracy auto (`--mass-acc 0`) | tool:diann | Wrong tolerance silently kills IDs; let tool:diann auto-calibrate rather than hard-coding ppm from another instrument. |
| Missed cleavages `1` | -- | Trypsin standard; raising it expands the search space and the multiple-testing burden. |

## Common Errors

| Error / symptom | Cause | Solution |
|-----------------|-------|----------|
| `FileNotFoundError` on tool:diann main report | Assumed `report.tsv` on 1.9+/2.0 or `report.parquet` on 1.8.x | Inspect `declared_outputs` / actual output directory (`report.tsv` vs `report.parquet`) before loading |
| Matrix protein count < report count, looks like data loss | Matrices apply an extra 5% run-specific PG filter | Expected; do not compare the two counts as if equal |
| `-Inf` after log2 of the matrix | tool:diann writes 0 for not-quantified | Convert `0 -> NaN` BEFORE log2/normalization |
| Cohort "hits" do not reproduce | Filtered per-run `Q.Value` only, not global | Filter `Global.PG.Q.Value <= 0.01` for the matrix |
| tool:easypqp `convert` format-flag errors | No `convert --format` interface for tool:diann; `convert`/`library`/`insilico-library` are the real subcommands | Use tool:easypqp `library` subcommand (with `--psmtsv`/`--rt_reference`; call `load_skill("tool:easypqp")`) or let FragPipe emit a tool:diann format library |
| `KeyError: 'report.pr.matrix.tsv'` | Matrix filename dotting varies by version (`pr_matrix` vs `pr.matrix`) | `ls` the output dir after a run and match the installed version's exact names |
| directDIA looks noisy on overlapping-window data | Staggered data not demultiplexed | Demultiplex at conversion before search |

## Reference files

Detailed material moved out of this file; read a file only when its topic comes up.

- `references/acquisition-window-design.md` -- read this when the acquisition scheme matters: fixed vs variable vs staggered windows (demultiplexing), diaPASEF, narrow-window Astral, and the duty-cycle vs selectivity / points-per-peak tradeoff.
- `references/dia-commands.md` -- read this when choosing predicted-library vs library-based routes for tool:diann or building a library from FragPipe search results with tool:easypqp (call `load_skill("tool:diann")` / `load_skill("tool:easypqp")` for raw CLI examples).
- `references/citations.md` -- read this when you need the full citation for a paper named in this skill (Gillet 2012, Rosenberger 2017, Demichev 2020, ...).

## Related Skills

- spectral-libraries - Build experimental, chromatogram, or predicted libraries to search against
- quantification - Normalization, MaxLFQ roll-up, and matrix summarization after filtering
- differential-abundance - Moderated statistical testing of the protein matrix
- proteomics-qc - Per-run ID counts, missing-value rates, and acquisition QC
- data-import - Convert and load raw vendor/mzML data before the search
- peptide-identification - DDA spectrum-to-peptide matching (the non-DIA counterpart)
- workflows/proteomics-pipeline - End-to-end DIA-to-differential-abundance orchestration
