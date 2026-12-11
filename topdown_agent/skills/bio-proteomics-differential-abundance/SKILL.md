---
name: bio-proteomics-differential-abundance
description: Tests for differentially abundant proteins between conditions with limma/DEqMS empirical-Bayes moderation, proDA/msqrob2/MSstats missingness modeling, and Python Welch+BH alternatives. Frames missing values as left-censored MNAR (model, do not impute), makes variance moderation the load-bearing step at n=3-5, and prefers feature/peptide-level testing. Use when identifying proteins with significant abundance changes between experimental groups. Summarization and normalization mechanics are proteomics/quantification; volcano and MA plots are drawn with scientific-visualization; enrichment of the hit list is an over-representation test against a local annotation file (see Functional enrichment).
compatibility: "需要 Python：pandas、numpy、scipy、statsmodels；R：limma、statmod（标准分析环境已含）。R 包 DEqMS、ashr、proDA 不在标准环境中，需开启沙箱网络和共享包目录后安装，否则改用 limma。"
metadata:
  pack: bottomup
  card-type: vendored
  scripts.differential_abundance.py.result-params: "--matrix, --case-cols, --ctrl-cols, --min-obs"
  scripts.limma_analysis.R.result-params: "--matrix, --case-cols, --ctrl-cols, --min-obs"
  index-line: "蛋白组矩阵的组间差异检验：limma/DEqMS/MSstats/msqrob2，缺失值建模与方差调节（通用检验用 statistical-analysis）"
  tool-type: "mixed"
  primary-tool: "limma"
---

## Version Compatibility

Reference examples tested with: limma 3.58+, DEqMS 1.20+, proDA 1.20+, ashr 2.2+, pandas 2.2+, scipy 1.12+, statsmodels 0.14+

Before using code patterns, verify installed versions match. If versions differ:
- Python: `pip show <package>` then `help(module.function)` to check signatures
- R: `packageVersion('<pkg>')` then `?function_name` to verify parameters

If code throws ImportError, AttributeError, or TypeError, introspect the installed
package and adapt the example to match the actual API rather than retrying.

# Differential Protein Abundance -- Moderated Testing on a Log-Intensity Matrix with Honest Missingness

**"Find differentially abundant proteins between my conditions"** -> Moderated statistical testing on a normalized log-intensity matrix, carrying missingness in the likelihood instead of filling it in -- because the missing values are low BECAUSE the protein is low, and imputing them manufactures false positives.
- R: `limma::eBayes(fit, trend=TRUE, robust=TRUE)` for empirical-Bayes moderated t-tests (the protein-level workhorse)
- R: `DEqMS::spectraCounteBayes()` when PSM/peptide counts are available (preferred over limma-trend when quant depth varies)
- R: `proDA::test_diff()` / `msqrob2` / `MSstats` when missing values are extensive (model the dropout, no imputation)
- Python: `scipy.stats.ttest_ind(equal_var=False)` + `statsmodels` BH (large n only; no moderation)

Scope: this skill owns the statistical TEST -- design/contrast construction, variance moderation, missingness handling, multiple-testing correction, minimum-fold-change testing, and fold-change shrinkage. Peptide-to-protein summarization and normalization mechanics -> proteomics/quantification. Volcano/MA plots -> scientific-visualization. Enrichment of the hit list -> Functional enrichment below. OUT OF SCOPE: how MaxLFQ/TMP/IRS produce the matrix (quantification); how to draw a volcano (data-visualization).

## Standard Two-Group Comparison -- Use the Bundled Scripts

For a standard two-group comparison (two groups, no covariates, protein-level intensity matrix), run `scripts/limma_analysis.R` by default (variance moderation is essential at `n<=10` per group) with `--matrix`, `--case-cols`, `--ctrl-cols`, and `--min-obs` (see `## Matrix command lines` for options and error codes); do not write a custom filtering or testing script. Use `scripts/differential_abundance.py` only when `n>10` per group or R/`limma` is unavailable, and state in your reply which script was used and why.

```bash
# Replace <skill-dir> with this skill's directory path listed below; quote column names with spaces:
Rscript <skill-dir>/scripts/limma_analysis.R --matrix intensities.tsv --case-cols "T1,T2,T3" --ctrl-cols "C1,C2,C3" --min-obs 2
```

Write a custom test only when the bundled scripts cannot represent the design: more than two groups, covariates (e.g., batch), paired/repeated-measures designs, peptide/feature-level modeling, or reproducing a published study's stated pipeline and criteria (see `## Reproducing a Published Study`). Whenever you write a custom test, explain in your reply why the bundled scripts were not used.

## The Single Most Important Modern Insight -- Model the Missingness, Moderate the Variance, Test at the Feature Level

1. **Missing values in label-free MS are left-censored MNAR -- missing BECAUSE the intensity is low -- and imputing them (especially Perseus/tool:maxquant downshift) manufactures SYSTEMATIC false positives.** Downshift draws each missing value from a narrow Gaussian (mean = mu - 1.8*sigma, SD = 0.3*sigma). For an on/off protein (seen in all of group A, missing in all of B) the t-statistic numerator is inflated by construction (mean_B fixed ~1.8 sigma below observed, deterministic) and the denominator is artificially deflated (all imputed B values from one 0.3-sigma Gaussian -> collapsed within-group SD) -> enormous t -> tiny p. Because every on/off protein is treated identically, the false positives are systematic: the volcano-plot "anchor/wing" artifact (rigid near-vertical streaks of pinned points far out on both x-axis sides). The honest statement is "undetected in group B", not "20x lower, p=1e-6". The correct approach is to MODEL the dropout in the likelihood -- proDA (probabilistic dropout), msqrob2, MSstats-AFT -- NOT fill it (Lazar 2016; Ahlmann-Eltze & Anders 2019).
2. **At the n=3-5 replicates proteomics actually uses, per-protein variance has only 2-4 residual df and is unusable raw -- variance moderation is the load-bearing element, not optional.** limma borrows a prior d0 across all proteins so a 4-replicate design tests on ~10 df instead of 6; `trend=TRUE` makes the prior a function of mean intensity (effectively mandatory for label-free, where a single global prior mis-calibrates FDR across the abundance range); `robust=TRUE` Winsorizes outlier variances (Phipson 2016). DEqMS makes the prior a function of PSM/peptide count and generally outperforms limma-trend when quantification depth varies across proteins (Zhu 2020).
3. **Feature/peptide-level modeling beats summarize-then-test.** Summarizing first (one number per protein per run) discards the within-protein between-peptide variance and the correct degrees of freedom: 12 consistent peptides deserve a smaller SE than 12 disagreeing ones, but after summarization both look equally certain, and a protein with 30 observations looks as informative as one with 3. msqrob2/MSstats keep every peptide as a degree of freedom; this is why the same data gives different answers (Goeminne 2016; Sticker 2020; Choi 2014).

## Per-Protein Estimability -- No Observation on One Side Means No Estimate

A protein needs at least one observation in each of the two compared groups. With none on one side, mark it `non-estimable` (report it as present in one group only) and leave its log2FC and p-value empty. Do not obtain a value from a minimum-norm solution, a pseudo-inverse or any other solver that returns an answer for a rank-deficient design: the number is an artefact of the solver, not of the data. Results that a paper's own workflow obtains by imputation may be kept, but label them separately as imputed results.

Self-check before delivery:
- every row called significant has at least one observation in both groups (count observations per group per protein and print the minimum over the significant rows);
- when |log2FC| is unusually large, check the per-group observation counts first.

## Fold-Change Thresholds Are Two-Sided

A criterion such as "p < 0.01 and fold change above 1.4" selects **both** directions: up-regulated (ratio > 1.4) and down-regulated (ratio < 1/1.4), i.e. `abs(log2FC) > log2(1.4)`. Filtering `ratio > 1.4` alone silently drops every decrease -- in a maturation study that removes half the markers (e.g. the fetal isoforms that fall). Before interpreting a hit list, check that it contains both directions and report the up/down counts; a list that is entirely one direction is a red flag to re-check the filter, not a biological finding.

## Reproducing a Published Study -- Match Its Stated Criteria First

When the task is to reproduce or compare against a published result, the primary comparison uses **the paper's own stated pipeline and thresholds** (search/quantification software and settings, normalization, missing-value handling, the test, the p-value or q-value cutoff, the fold-change cutoff, whether multiple-testing correction was applied). Counts of "significant" proteins are only comparable under the same criteria -- e.g. a paper calling proteins significant at an uncorrected Welch p < 0.01 and >1.4-fold will report several times more hits than a moderated test with BH q < 0.05. Report the paper-matched result as the reproduction, and the stricter modern pipeline alongside it as a sensitivity analysis, each labelled; never mix the two in one comparison. If the paper's criteria are not stated, say so and use the closest conventional choice.

The unit of replication is part of those criteria. Papers often do not say whether n counts biological units (cultures, animals, patients) or injections; with technical replicates in the design, compute both. Treating injections as independent inflates significance (pseudo-replication) and can multiply the number of hits several-fold, so the injection-level test is the one to compare with such a paper's counts, labelled as paper-matched, while the biological-unit test is the defensible one and should carry the biological interpretation.

## Decision Tree by Scenario

| Scenario | Recommended | Why |
|----------|-------------|-----|
| Small n (3-5/group), protein-level summary matrix | limma `eBayes(trend=TRUE, robust=TRUE)` | EB borrows variance across proteins; the trend calibrates FDR across abundance |
| PSM/peptide counts available (TMT or label-free DDA) | DEqMS `spectraCounteBayes` | prior keyed on quant depth removes single-PSM false positives limma admits |
| Label-free with many MNAR missing values, on/off proteins | proDA `test_diff` | models the censored dropout; never imputes; correct verdict for "undetected in one group" |
| Outlier-peptide risk, unbalanced peptide coverage | msqrob2 (peptide-level robust ridge) | keeps feature df; Huber downweights bad peptides; best FDR in spike-in benchmarks |
| Technical replicates, nested/repeated-measures, labeled (SRM/PRM/DIA) | MSstats (feature-level mixed model) | random effects capture run/subject structure summarize-then-test discards |
| Batch present | batch as a covariate in the design (`~ batch + condition`) | `removeBatchEffect` is visualization-only; never feed its output to `lmFit` |
| Minimum biologically meaningful fold change | `treat()` + `topTreat()` (or SAM s0) | tests |log2FC|>c against the moderated null; a post-hoc FC+significance double filter inflates FDR |
| Large n (>10/group), Python-only | Welch t-test + BH | variance estimates reliable; no moderation needed at large n |

Default when uncertain: protein-level summary matrix at n=3-5 -> limma `eBayes(trend=TRUE, robust=TRUE)`; if PSM/peptide counts exist, escalate to DEqMS; if missingness is extensive and intensity-dependent, escalate to proDA.

## Matrix command lines

Both scripts take a CSV or TSV of raw intensities, with protein IDs in the first column and one column per sample.
Zero and missing entries count as unobserved. Supply comma-separated sample column names for each group.

```bash
Rscript scripts/limma_analysis.R --matrix intensities.tsv --case-cols T1,T2,T3 --ctrl-cols C1,C2,C3
python scripts/differential_abundance.py --matrix intensities.tsv --case-cols T1,T2,T3 --ctrl-cols C1,C2,C3
```

`--min-obs` defaults to two observations per group and protein. The JSON gives tested and significant counts
and the results TSV path. The default output directory is `/tmp/bio-proteomics-differential-abundance/`.
Use `--out-dir` to choose another directory within `/tmp` or relative to the workspace.

For `COLUMN_NOT_FOUND`, check the sample column names. For `TOO_FEW_OBSERVATIONS`, check coverage in each group.
For `PADJ_INVALID`, check estimability and BH correction across the full set of tested proteins.

## limma Workflow (R)

**Goal:** Identify differentially abundant proteins using moderated statistics that borrow information across all proteins.

**Approach:** Build the design (batch as a covariate when present), fit the linear model and contrast, apply EB moderation with the intensity trend and robust fitting, then extract BH-corrected results. Never feed `removeBatchEffect` output to `lmFit`.

See [limma Workflow](references/deqms-proda-workflows.md#limma-workflow).

### Minimum-fold-change testing

**Goal:** Call proteins whose effect exceeds a biologically meaningful threshold, not merely differ from zero.

**Approach:** Use `treat()` against the moderated null and read `topTreat()`. NEVER `topTable(lfc=...)` nor a post-hoc volcano double filter (`abs(logFC) > 1 & adj.P.Val < 0.05`); conditioning on both the FC and the p-value selects for high-variance nulls (a collider effect) and inflates realized FDR above 50% (Ebrahimpoor & Goeman 2021).

See [Minimum-fold-change testing](references/deqms-proda-workflows.md#minimum-fold-change-testing).

## Per-Method Failure Modes

### Downshift / any imputation feeding a variance-based test
**Trigger:** Perseus/tool:maxquant downshift (or MinDet/MinProb/QRILC) fills NAs, then limma/t-test runs on the filled matrix.
**Mechanism:** Imputed values come from one narrow Gaussian -> fabricated low within-group variance + deterministic mean offset -> inflated t.
**Symptom:** Volcano "anchor/wing" -- rigid near-vertical streaks of pinned on/off proteins at high significance; realized FDR far above nominal.
**Fix:** Model the missingness instead (proDA / msqrob2 / MSstats-AFT); report on/off proteins as "undetected in group X".

### kNN imputation on left-censored data
**Trigger:** kNN/mean imputation applied to label-free data with MNAR dropout.
**Mechanism:** Mean-reverting -- pulls a truly-low (missing because low) value UP toward the mean.
**Symptom:** Real down-regulation is compressed; down hits weakened or lost.
**Fix:** Only valid under MCAR/MAR; for MNAR model the dropout. Under uncertainty Lazar 2016 shows the milder MCAR error beats MNAR-imputers slamming random highs to the floor.

### removeBatchEffect before testing
**Trigger:** `removeBatchEffect()` output fed to `lmFit`.
**Mechanism:** Subtracts the fitted batch component with no uncertainty propagation -> understated residual variance, inflated EB df; if batch is confounded with biology it deletes real signal.
**Symptom:** Anticonservative p-values; lost true effects when cases/controls split by batch.
**Fix:** Include batch as a covariate in the SAME model (`~ batch + condition`); use `removeBatchEffect` only for PCA/visualization.

### eBayes(trend=FALSE) on intensity data
**Trigger:** Plain `eBayes` (trend off) on a log-intensity matrix.
**Mechanism:** A single global prior over-shrinks high-abundance and under-shrinks low-abundance proteins.
**Symptom:** Mis-calibrated FDR across the abundance range.
**Fix:** `eBayes(trend = TRUE, robust = TRUE)`; escalate to DEqMS when quant depth varies.

### Wrong DEqMS count column
**Trigger:** Razor+unique counts vs MS2-level PSMs, or total-across-batches vs minimum-across-batches.
**Mechanism:** The variance-vs-count prior is fit on the wrong precision proxy.
**Symptom:** Mis-ranked proteins; the count moderation helps the wrong ones.
**Fix:** PSM count for TMT, peptide count for label-free; minimum count across batches for multi-batch TMT.

### proDA on MCAR missingness
**Trigger:** proDA applied where dropout is random (e.g. a TMT channel lost at random), not detection-limited.
**Mechanism:** The left-censored dropout model is mis-specified.
**Symptom:** Biased estimates; the model fits a dropout curve that does not exist.
**Fix:** proDA needs intensity-dependent missingness; for MCAR use limma/DEqMS on the observed values.

### FC + significance double filter
**Trigger:** `abs(logFC) > 1 & adj.P.Val < 0.05` applied after the test.
**Mechanism:** |logFC| is large for a true effect OR a large SE; filtering on both the FC and the p (both depend on SE) selects high-variance nulls (collider effect).
**Symptom:** Realized FDR above 50% at nominal 5% (Ebrahimpoor & Goeman 2021).
**Fix:** `treat()`+`topTreat()` or SAM s0, which sit inside the statistic before selection.

## Quantitative Thresholds

| Threshold | Source | Rationale |
|-----------|--------|-----------|
| n=3-5 replicates -> 2-4 residual df | -- | raw per-protein variance unusable; moderation is mandatory, not optional |
| limma adds prior d0 (~4) df | Ritchie 2015 | a 4-replicate design tests on ~10 df vs 6; the borrowed df is the benefit |
| downshift mean = mu - 1.8*sigma, SD = 0.3*sigma | Perseus default | 1.8 places imputed mass ~3.6th percentile; 0.3 gives only 30% of real spread -> manufactured false positives |
| `trend=TRUE` effectively mandatory for label-free | Ritchie 2015 | a single global prior mis-calibrates FDR across abundance |
| min-FC floor log2(1.2) (1.2-fold) via treat() | -- | example floor; common alternatives 1.5-fold (~0.58) or 2-fold (1.0); set by biology, tested against the moderated null |
| BH adjusted p < 0.05 | Benjamini-Hochberg | controls FDR over the WHOLE rejection set, not subsets carved out afterward |
| DEqMS multi-batch TMT: minimum count across batches | Zhu 2020 | the bottleneck batch sets the realized precision |
| realized FDR > 50% from FC+significance double filter | Ebrahimpoor & Goeman 2021 | top-100 at n=12 exceeded 50% FDR at nominal 5% |

## Common Errors

| Error / symptom | Cause | Solution |
|-----------------|-------|----------|
| `results$FDR` is NULL | limma `topTable`/`topTreat` have no `$FDR` column | use `adj.P.Val` (BH-adjusted p) |
| `topTreat` row has no `B` | `topTreat` omits `B` (a `topTable` column) | read `logFC, AveExpr, t, P.Value, adj.P.Val` |
| FDR mis-calibrated across abundance | `eBayes` with `trend=FALSE` on intensity data | `eBayes(fit, trend = TRUE, robust = TRUE)` |
| min-FC test inflates FDR | `topTable(lfc=...)` or post-hoc volcano double filter | `treat(fit, lfc=log2(1.2))` then `topTreat()` |
| anticonservative p after batch correction | `removeBatchEffect` output fed to `lmFit` | put batch in the design: `~ batch + condition` |
| DEqMS columns missing | forgot `fit$count` or read limma columns | set `fit$count`, run `spectraCounteBayes`, read `sca.adj.pval` from `outputResult` |
| Student's t instead of Welch | `scipy.stats.ttest_ind` defaults `equal_var=True` | pass `equal_var=False` |
| p-values look like Holm-Sidak | `statsmodels` `multipletests` defaults to `'hs'` | pass `method='fdr_bh'` |
| volcano "anchor/wing" streaks | downshift/imputation feeding the test | model dropout (proDA/msqrob2/MSstats-AFT); report on/off proteins as undetected |

## Reference files

Detailed material moved out of this file; read a file only when its topic comes up.

- `references/tool-taxonomy.md` -- read this when comparing test frameworks in detail (limma, DEqMS, proDA, msqrob2, MSstats, Welch + BH, ashr): mechanism and when each applies.
- `references/deqms-proda-workflows.md` -- read this for the limma design and contrast, minimum-fold-change testing, DEqMS count-aware moderation, or proDA for extensive MNAR missingness.
- `references/python-and-fold-change-reporting.md` -- read this when R is unavailable and n is large (Welch t-test + BH in Python), or when deciding between raw and ashr-shrunken fold changes for a downstream consumer.
- `references/citations.md` -- read this when you need the full citation for a paper named in this skill (Ritchie 2015, Zhu 2020, Ebrahimpoor & Goeman 2021, ...).

## Functional enrichment

Enrichment of a hit list (GO terms, pathways) is an over-representation test, run offline: the sandbox has no network, so online services (Enrichr, g:Profiler, DAVID) are not reachable. Use the annotation the workspace provides (e.g. a UniProt export with GO / Reactome columns) and say which file and release it is.

- Background is every protein quantified in this experiment, not the whole proteome: testing against the genome inflates every term the instrument detects well.
- Before testing, prefilter only by background term size (for example, exclude terms with more than ~500 background members). Do not prefilter by the observed number of hits.
- Test all testable terms with a one-sided hypergeometric (Fisher) test of hits vs background, then BH-correct across that entire family, including terms with few or no hits. Keep these full-family q values; filtering terms with fewer than ~3 hits is a display choice only, applied after BH.
- Report per term: hits, term size in the background, fold enrichment, p and q. Redundant GO terms (parent and child both significant) are expected; group or name the most specific ones rather than listing all.

## Related Skills

- quantification - peptide-to-protein summarization, normalization, and IRS that produce the matrix this skill tests
- proteomics-qc - quality control and batch-effect assessment before testing
- protein-inference - razor/shared-peptide ambiguity that drives which protein group gets the quantity
- ptm-analysis - site-level differential testing for modified peptides
- differential-expression/de-results - analogous empirical-Bayes interpretation for RNA-seq DE
- scientific-visualization - volcano and MA plots of the result table
- machine-learning/biomarker-discovery - building predictive panels from differential proteins
- workflows/proteomics-pipeline - end-to-end pipeline that calls this skill as the testing stage
