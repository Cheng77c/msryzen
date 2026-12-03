---
name: bio-proteomics-data-import
description: Loads mass-spectrometry data into Python/R and strips the search engine's bookkeeping before any number is trusted -- removes decoys (REV__/Reverse), contaminants (CON__/Potential contaminant), Only-identified-by-site groups, and resolves semicolon razor/leading protein-ID ambiguity in MaxQuant proteinGroups.txt, DIA-NN report.tsv (1.8.x) / report.parquet (1.9+/2.0), and mzML/mzXML. Distinguishes Intensity (raw) vs LFQ intensity (MaxLFQ) vs iBAQ, treats a MaxQuant zero as missing (NaN, not log2(-inf)), and inherits the acquisition mode's missingness contract (DDA MNAR vs DIA MCAR). Use when starting an analysis from raw spectra or a search engine output. Downstream normalization and stats are differential-abundance; reporter-ion/MaxLFQ quant is quantification; protein grouping is protein-inference.
compatibility: "需要 Python：pandas、numpy、pyopenms（标准分析环境已含）。"
metadata:
  pack: bottomup
  index-line: "质谱数据载入与清洗：MaxQuant/DIA-NN/mzML 读取、去 decoy 与污染物、强度类型与缺失值约定"
  tool-type: "mixed"
  primary-tool: "pyOpenMS"
---

## Version Compatibility

Tested on pyOpenMS 3.1+, pandas 2.2+, numpy 1.26+, MSnbase 2.28+. Check installed signatures (`pip show` / `help()`, R `?fn`) if versions differ.

# Mass Spectrometry Data Import -- Inheriting the Acquisition Contract and Stripping the Bookkeeping

**"Load my mass spec data into Python"** -> Parse spectra or a search-engine table AND immediately enforce two contracts -- which quant column carries real biology, and which rows are search-engine bookkeeping that must be deleted -- because the same proteinGroups.txt yields different conclusions depending on the column read and the rows kept.
- Python: `pyopenms.MzMLFile().load(path, exp)` for raw spectra; `pandas.read_csv(sep='\t')` for MaxQuant and DIA-NN 1.8.x `report.tsv`; `pandas.read_parquet` for DIA-NN 1.9+/2.0 `report.parquet`
- R: `Spectra::Spectra()` / `QFeatures::readQFeatures()` for raw and quantified data (MSnbase still works but is in maintenance mode)

Scope: this skill owns reading spectra/search outputs into memory, deleting decoy/contaminant/site-only rows, picking the correct quant column, and characterizing missingness. Format conversion (RAW -> mzML) -> peptide-identification. MaxLFQ/TMT reporter quant computation -> quantification. Protein-group parsimony -> protein-inference. Normalization and imputation -> differential-abundance and expression-matrix/normalization. OUT OF SCOPE: statistical testing, batch correction, and the actual imputation step (this skill only diagnoses the missingness so the right imputer is chosen later).

## The Single Most Important Modern Insight -- Import Is Where Two Contracts Are Read and Enforced

1. **A "data import" is never just file parsing -- it is the moment the acquisition mode's quantitative contract and its missingness structure are inherited.** DDA selects the top-N most intense precursors per cycle, and which precursors get picked is partly stochastic and abundance-biased, so the same low-abundance peptide is sampled in run A and missed in run B; this manufactures structured, left-censored MNAR missingness. DIA fragments every precursor in every window every cycle, so its (fewer) missing values are closer to MCAR. The catastrophic error this prevents: imputing a DDA matrix with a mean/KNN method that assumes MCAR, which biases low-abundance proteins upward and manufactures false hits. The mode is born at acquisition and inherited at import; the missingness diagnosis made here dictates which imputation is even legitimate downstream.

2. **The search engine's bookkeeping must be stripped before any number is trusted.** A proteinGroups.txt carries decoy rows (`Reverse == '+'`, `REV__` prefix in the ID) from the target-decoy FDR machinery, contaminant rows (`Potential contaminant == '+'`, `CON__` prefix), and Only-identified-by-site rows (the protein has no unmodified-peptide evidence, only a modified site). Keeping any of these leaks non-biological signal into the intensity matrix and inflates IDs. The catastrophic error: reporting differential abundance on a matrix where decoy or keratin rows survived.

3. **The same proteinGroups.txt yields different biology from different columns, and a zero is not a measurement.** `Intensity` is raw summed precursor signal (not normalized, not comparable across samples for ratios). `LFQ intensity` is MaxLFQ-normalized and is the column for between-sample comparison. `iBAQ` is intensity divided by the number of observable tryptic peptides -- a within-sample molar proxy, not a between-sample quant. MaxQuant writes 0 for "not quantified", so log2(0) = -inf; replace 0 -> NaN before any transform. The catastrophic error: log2-transforming raw `Intensity` (or iBAQ) and reading the ratios as biology.

## Tool Taxonomy

| Tool / method | Citation | Mechanism / role | When |
|---|---|---|---|
| pyOpenMS `MzMLFile().load` | Chambers 2012 (ProteoWizard lineage) | Loads mzML/mzXML into an MSExperiment in memory; iterate spectra by MS level | Programmatic access to raw peaks, precursor m/z, isolation windows |
| pandas `read_csv`/`read_parquet` | -- | Tabular ingest of MaxQuant TSV and DIA-NN `report.tsv` / `report.parquet` | All search-engine output tables |
| DIA-NN report | Demichev 2020 | Long-format precursor table; `report.tsv` (1.8.x) or `report.parquet` (default in 1.9+/2.0; confirm actual filename first) | DIA quant; pivot on `PG.MaxLFQ` after q-filtering |
| MaxQuant `txt/` outputs | Cox 2014 (MaxLFQ) | `proteinGroups.txt` (group level), `evidence.txt` (per-PSM) | DDA label-free / TMT search results |
| Spectra + QFeatures (R) | -- | Current Bioconductor raw + quantified-feature containers; `readQFeatures`, `aggregateFeatures` | R pipelines; preferred over MSnbase going forward |
| MSnbase `readMSData` (R) | -- | On-disk raw reading; maintenance mode (route OUT to Spectra/QFeatures) | Legacy R code only |
| ThermoRawFileParser / msconvert | Hulstaert 2020 / Chambers 2012 | RAW -> mzML conversion (route OUT) | File conversion is peptide-identification |

## Decision Tree by Scenario

| Scenario | Recommended | Why |
|---|---|---|
| MaxQuant DDA label-free, between-sample comparison | Read `LFQ intensity` columns from proteinGroups.txt | MaxLFQ-normalized; the only MaxQuant column valid for cross-sample ratios |
| MaxQuant, absolute/molar abundance within one sample | Read `iBAQ` columns | iBAQ is a within-sample molar proxy; do not use across samples |
| Need raw uncorrected signal for a custom normalization | Read `Intensity` columns, normalize yourself | `Intensity` is raw summed precursor area, not comparable as-is |
| DIA-NN output (`report.tsv` / `report.parquet`) | Read the file produced by the installed version (`pd.read_csv(sep='\t')` for 1.8.x `report.tsv`; `pd.read_parquet` for 1.9+/2.0 `report.parquet`), filter q-values, pivot `PG.MaxLFQ` | Inspect the actual output directory or DIA-NN CLI flags first; q-filter before pivot or low-confidence rows leak in |
| Raw spectra, need peaks/precursor/isolation window | pyOpenMS `MzMLFile().load` | Programmatic peak and isolation-window access for QC and co-isolation reasoning |
| R-based pipeline, quantified features | QFeatures `readQFeatures` + `aggregateFeatures` | Current Bioconductor; MSnbase is maintenance-only |
| Data came from DDA, planning imputation | Diagnose missingness as MNAR -> route to left-censored imputation | DDA top-N sampling makes missingness abundance-dependent |
| Data came from DIA, planning imputation | Treat missingness as closer to MCAR | DIA samples every precursor every cycle |

**DDA/DIA discrimination before choosing or changing a search engine:**

- Inspect MS2 isolation window widths (lower + upper offsets), precursor target m/z values across acquisition cycles, and the ratio = number of distinct precursor targets / number of MS2 spectra.
- A high distinct-target ratio (near 1) together with narrow isolation windows supports DDA. A narrow window alone is not evidence of DIA.
- Wide, fixed isolation windows that repeat across cycles support DIA; check the repeated target pattern together with the widths and distinct-target ratio.
- If a metadata-reading tool is available, use it to gather this evidence; otherwise inspect the spectra with pyOpenMS as below. Report the observed widths, ratio and cycling pattern when justifying the mode.
- If uncertain (missing, insufficient or conflicting metadata), keep the template default acquisition mode and engine and state the uncertainty. Never change the engine based on a filename or a subjective guess.

Default when uncertain: read `LFQ intensity` (MaxQuant) or `PG.MaxLFQ` after q-filtering (DIA-NN), strip Reverse/contaminant/site-only rows, set 0 -> NaN, then diagnose missingness before choosing an imputer.

## Loading mzML/mzXML with pyOpenMS

**Goal:** Parse raw spectra into memory for QC, peak access, and isolation-window reasoning.

**Approach:** Load into an MSExperiment (filled in place), iterate by MS level; `get_peaks()` returns a tuple of (mz, intensity) numpy arrays, and `getPrecursors()` returns a list.

```python
from pyopenms import MSExperiment, MzMLFile

exp = MSExperiment()
MzMLFile().load('sample.mzML', exp)  # fills exp in place; returns None

for spectrum in exp:
    if spectrum.getMSLevel() == 1:
        mz, intensity = spectrum.get_peaks()  # tuple of two numpy arrays
    elif spectrum.getMSLevel() == 2:
        precursor = spectrum.getPrecursors()[0]  # getPrecursors returns a list
        precursor_mz = precursor.getMZ()
        window = precursor.getIsolationWindowLowerOffset() + precursor.getIsolationWindowUpperOffset()
```

### Streaming Audit of Large mzML Files (All MS Levels, Binary Arrays & PSI-MS Unit Attributes)

When auditing large mzML files (hundreds of MB+) with streaming XML (`iterparse`, clearing each `<spectrum>` after inspection):
- Prefer the bundled stdlib-only streaming script `scripts/mzml_stream_audit.py` (`python3 .../scripts/mzml_stream_audit.py <files...> [--out-tsv <table_path>]`) instead of ad-hoc DOM loaders; consolidate container integrity and spectrum/binary-decode audit results into one primary input-audit table rather than split tables.
- Count **every MS level present** (`MS:1000511`, both MS1 and MS2 — never filter only MS2 during input audits) and check binary peak arrays (`MS:1000514` m/z, `MS:1000515` intensity, `MS:1000523`/`MS:1000521` float64/float32, `MS:1000574` zlib) decode cleanly without count mismatches or decompression errors.
- Read the retention-time unit from `unitAccession` and `unitName` **attributes on the same `<cvParam accession="MS:1000016">` element** (`UO:0000031` = minute, `UO:0000010` = second) — PSI-MS does NOT emit a separate sibling `<cvParam accession="UO:...">` node.
- If a script reports `unspecified` or unknown CV units, fix the XML attribute lookup and verify the raw `<cvParam>` first; never infer seconds vs minutes or claim a `/60` conversion in reports or plot labels when the observed unit is `unspecified`.

```python
def inspect_mzml_stream(path: str) -> dict:
    import base64, struct, xml.etree.ElementTree as ET, zlib
    ms_counts: dict[str, int] = {}
    rt_units: set[str] = set()
    rts_min: list[float] = []
    decode_errors = 0
    param_groups: dict[str, list[dict[str, str]]] = {}
    numpress = {"MS:1002312", "MS:1002313", "MS:1002314", "MS:1002746", "MS:1002747", "MS:1002748"}

    def _cv_params(node):
        for c in node.iter():
            t = c.tag.rsplit("}", 1)[-1]
            if t == "cvParam":
                yield c.attrib
            elif t == "referenceableParamGroupRef":
                yield from param_groups.get(c.attrib.get("ref", ""), ())

    for _, elem in ET.iterparse(path, events=("end",)):
        tag = elem.tag.rsplit("}", 1)[-1]
        if tag == "referenceableParamGroup":
            gid = elem.attrib.get("id", "")
            if gid:
                param_groups[gid] = [dict(c.attrib) for c in elem if c.tag.rsplit("}", 1)[-1] == "cvParam"]
            elem.clear()
            continue
        if tag == "chromatogram":
            elem.clear()
            continue
        if tag != "spectrum":
            continue
        level = next((p.get("value", "") for p in _cv_params(elem) if p.get("accession") == "MS:1000511"), "unknown")
        ms_counts[level] = ms_counts.get(level, 0) + 1
        for p in _cv_params(elem):
            if p.get("accession") == "MS:1000016":
                u_acc, u_name = p.get("unitAccession", ""), (p.get("unitName") or "").lower()
                unit = "minute" if (u_acc == "UO:0000031" or u_name == "minute") else ("second" if (u_acc == "UO:0000010" or u_name == "second") else "unspecified")
                rt_units.add(unit)
                if unit in ("minute", "second") and "value" in p:
                    v = float(p["value"])
                    rts_min.append(v / 60.0 if unit == "second" else v)
        default_len = int(elem.attrib.get("defaultArrayLength", "0") or 0)
        for arr in elem.iter():
            if arr.tag.rsplit("}", 1)[-1] != "binaryDataArray":
                continue
            accs = {p.get("accession") for p in _cv_params(arr)}
            if not ({"MS:1000514", "MS:1000515"} & accs):
                continue
            b_el = next((x for x in arr if x.tag.rsplit("}", 1)[-1] == "binary"), None)
            if b_el is not None and (b_el.text or "").strip():
                try:
                    raw = base64.b64decode(b_el.text.strip())
                    if "MS:1000574" in accs:
                        raw = zlib.decompress(raw)
                    if not (accs & numpress):
                        fmt_spec = (8, "d") if "MS:1000523" in accs else ((4, "f") if "MS:1000521" in accs else None)
                        expected_len = int(arr.attrib.get("arrayLength") or default_len)
                        if fmt_spec is not None:
                            width, fmt = fmt_spec
                            if len(raw) % width != 0 or (expected_len and len(raw) // width != expected_len):
                                decode_errors += 1
                            elif raw:
                                struct.unpack(f"<{len(raw) // width}{fmt}", raw)
                except Exception:
                    decode_errors += 1
        elem.clear()
    rt_unit = next(iter(rt_units)) if len(rt_units) == 1 else ("mixed" if rt_units else "unspecified")
    valid_rt = rt_unit in ("minute", "second") and bool(rts_min)
    return {"ms_level_counts": ms_counts, "rt_unit": rt_unit, "rt_min_minutes": min(rts_min) if valid_rt else None,
            "rt_max_minutes": max(rts_min) if valid_rt else None, "binary_decode_errors": decode_errors}
```

## Loading and Cleaning MaxQuant proteinGroups.txt

**Goal:** Get a trustworthy log2 intensity matrix with bookkeeping rows removed and missing values represented as NaN.

**Approach:** Strip Reverse/contaminant/site-only rows, resolve the semicolon protein-ID list to a leading ID, pick `LFQ intensity` columns, set 0 -> NaN, then log2-transform.

```python
import pandas as pd
import numpy as np

pg = pd.read_csv('proteinGroups.txt', sep='\t', low_memory=False)  # mixed-type cols

# Flag columns hold '+' or empty string; all three are proteinGroups-only bookkeeping
mask = (pg.get('Reverse', '') != '+') & (pg.get('Potential contaminant', '') != '+') & (pg.get('Only identified by site', '') != '+')
pg = pg[mask].copy()

# Protein IDs / Majority protein IDs / Gene names are SEMICOLON lists; take the first (leading/razor) entry
pg['leading_protein'] = pg['Protein IDs'].str.split(';').str[0]
pg['leading_gene'] = pg['Gene names'].where(pg['Gene names'].notna(), '').str.split(';').str[0]

lfq_cols = [c for c in pg.columns if c.startswith('LFQ intensity ')]  # MaxLFQ-normalized, between-sample comparable
matrix = pg[['leading_protein', 'leading_gene'] + lfq_cols].copy()
matrix[lfq_cols] = matrix[lfq_cols].replace(0, np.nan)  # MaxQuant writes 0 for missing; log2(0) = -inf
matrix[lfq_cols] = np.log2(matrix[lfq_cols])
```

## Loading DIA-NN reports (`report.parquet` / `report.tsv`)

**Goal:** Reshape the long DIA-NN report into a confident protein-by-run matrix.

**Approach:** Load whichever format the DIA-NN version produced (`report.parquet` in 1.9+/2.0, `report.tsv` in 1.8.x or when TSV output was requested), filter precursor- AND protein-group q-values to 1% FDR BEFORE pivoting on `PG.MaxLFQ`.

```python
from pathlib import Path
import pandas as pd

# DIA-NN 1.9+/2.0 default to report.parquet; 1.8.x defaults to report.tsv.
report = pd.read_parquet('report.parquet') if Path('report.parquet').exists() else pd.read_csv('report.tsv', sep='\t')
report = report[(report['Q.Value'] <= 0.01) & (report['PG.Q.Value'] <= 0.01)]  # 1% FDR before quant

matrix = report.pivot_table(index='Protein.Group', columns='Run', values='PG.MaxLFQ', aggfunc='first')
```

## Diagnosing the Missingness Contract

**Goal:** Quantify the missing-value pattern so the legitimate imputation class can be chosen downstream.

**Approach:** Count NaN per protein and per sample; relate the pattern to acquisition mode (DDA -> structured MNAR; DIA -> closer to MCAR). A correlation between missingness and mean abundance is the MNAR signature.

```python
import numpy as np

def assess_missingness(matrix, sample_cols):
    miss_per_protein = matrix[sample_cols].isna().sum(axis=1)
    miss_per_sample = matrix[sample_cols].isna().sum(axis=0)
    total_pct = 100 * matrix[sample_cols].isna().sum().sum() / matrix[sample_cols].size
    mean_abund = matrix[sample_cols].mean(axis=1)  # negative corr with missingness => MNAR / left-censored
    mnar_corr = mean_abund.corr(miss_per_protein)
    return {'per_protein': miss_per_protein, 'per_sample': miss_per_sample, 'total_pct': total_pct, 'abundance_missing_corr': mnar_corr}
```

## Per-Method Failure Modes

### MaxQuant wrong quant column

**Trigger:** Reading `Intensity` (raw) or `iBAQ` when between-sample ratios are intended.
**Mechanism:** `Intensity` is un-normalized summed precursor signal; `iBAQ` is a within-sample molar proxy. Neither is comparable across samples the way `LFQ intensity` is.
**Symptom:** Ratios track total loaded protein / sample depth rather than biology; fold changes shift when one sample's loading changes.
**Fix:** Use `LFQ intensity` for cross-sample comparison; if computing custom normalization use `Intensity` and normalize explicitly (expression-matrix/normalization).

### Zero treated as a measurement

**Trigger:** `np.log2` applied directly to a MaxQuant matrix still containing 0.
**Mechanism:** MaxQuant encodes "not quantified" as 0; log2(0) = -inf, which then propagates into means and tests.
**Symptom:** -inf values, NaN means, proteins silently dropped or skewed.
**Fix:** `replace(0, np.nan)` before any transform; then diagnose missingness.

### Bookkeeping rows survive

**Trigger:** Loading proteinGroups.txt without filtering Reverse / Potential contaminant / Only identified by site.
**Mechanism:** Decoys exist only for FDR estimation; contaminants are keratin/trypsin/BSA, not the sample; site-only groups have no unmodified-peptide quant evidence. `Only identified by site` exists only in proteinGroups.txt.
**Symptom:** Inflated protein counts; a "hit" that is a decoy or keratin.
**Fix:** Filter all three flag columns; cross-check with `REV__`/`CON__` ID prefixes when joining to peptide tables. Caveat: do not delete CON__ rows blindly if a contaminant (e.g. keratin) is the protein of interest.

### Razor / leading protein-ID ambiguity ignored

**Trigger:** Treating `Protein IDs` or `Gene names` as an atomic single value.
**Mechanism:** These are semicolon-delimited lists; the first entry is the leading (razor) protein for the group, and `Gene names` can be blank while protein IDs are present.
**Symptom:** Merges fail, NaN gene labels, ambiguous identity downstream.
**Fix:** Split on `;` and take the first entry; guard `Gene names` with `.notna()`. Group parsimony details -> protein-inference.

### Stale DIA-NN parsing

**Trigger:** Hard-coding `report.tsv` or `report.parquet` regardless of DIA-NN version, or pivoting before q-filtering.
**Mechanism:** DIA-NN 1.8.x defaults to `report.tsv` whereas 1.9+/2.0 default to `report.parquet` (or the path passed to `--out`); pivoting unfiltered rows includes precursors above 1% FDR.
**Symptom:** `FileNotFoundError` on the assumed report filename; or low-confidence quant inflating the matrix.
**Fix:** Check which report file exists (or match the DIA-NN version / `--out` flag: `report.tsv` vs `report.parquet`) and filter `Q.Value <= 0.01 & PG.Q.Value <= 0.01` before pivoting `PG.MaxLFQ`.

### MNAR imputed as MCAR

**Trigger:** Mean/median/KNN imputation on a DDA matrix.
**Mechanism:** DDA missingness is abundance-dependent (left-censored); MCAR imputers fill missing low values with the central tendency, biasing them upward.
**Symptom:** Low-abundance proteins gain false high values; spurious differential hits.
**Fix:** Diagnose the abundance-missingness correlation here; route DDA to left-censored imputation (downshifted-Gaussian / QRILC / MinProb) in differential-abundance; DIA tolerates standard imputers.

## Quantitative Thresholds

| Threshold | Source | Rationale |
|---|---|---|
| DIA-NN import filter `Q.Value <= 0.01` AND `PG.Q.Value <= 0.01` | Demichev 2020; target-decoy convention | Precursor- and protein-group-level 1% FDR enforced before any quant value is used |
| Peptide/protein FDR 1% (q <= 0.01) | Target-decoy convention | Standard ID confidence at both peptide and protein levels |
| MaxQuant zero -> NaN | MaxQuant output convention | 0 encodes "not quantified"; log2(0) = -inf corrupts every transform |
| Min peptides per protein for quant >= 2 | Community quant practice | Single-peptide ("one-hit-wonder") proteins are ID/quant-unreliable |
| Valid-value filter >= 50-70% per group | Modeling choice (document per study) | Caps imputation burden; the exact cutoff is a study decision, not a universal constant |
| Take FIRST semicolon entry as leading protein/gene | MaxQuant proteinGroups convention | The leading/razor protein is the group identifier; trailing entries are shared-peptide members |

## Common Errors

| Error / symptom | Cause | Solution |
|---|---|---|
| `-inf` values after log2 | Zeros not converted to NaN | `df.replace(0, np.nan)` before `np.log2` |
| `FileNotFoundError` on DIA-NN report | Assumed `report.tsv` on 1.9+/2.0 or `report.parquet` on 1.8.x | Inspect actual output directory (`report.tsv` vs `report.parquet`) before loading |
| `KeyError: 'Only identified by site'` | That column exists ONLY in proteinGroups.txt | Use `df.get('Only identified by site', '')` or guard the column lookup |
| Mixed-type / DtypeWarning on MaxQuant load | Wide TSV with mixed column types | `pd.read_csv(..., low_memory=False)` |
| NaN gene labels break a merge | `Gene names` is a semicolon list, sometimes blank | `.where(notna(), '').str.split(';').str[0]` |
| Ratios track loading not biology | Read `Intensity` (raw) instead of `LFQ intensity` | Use `LFQ intensity` for between-sample comparison |
| `get_peaks()` unpacking error | Expecting a 2D array | It returns a tuple `(mz, intensity)` of two numpy arrays |

## References

- Cox J, Hein MY, Luber CA, Paron I, Nagaraj N, Mann M. 2014. Accurate proteome-wide label-free quantification by delayed normalization and maximal peptide ratio extraction, termed MaxLFQ. *Mol Cell Proteomics* 13(9):2513-2526.
- Demichev V, Messner CB, Vernardis SI, Lilley KS, Ralser M. 2020. DIA-NN: neural networks and interference correction enable deep proteome coverage in high throughput. *Nat Methods* 17(1):41-44.
- Chambers MC, Maclean B, Burke R, et al. 2012. A cross-platform toolkit for mass spectrometry and proteomics. *Nat Biotechnol* 30(10):918-920.
- Hulstaert N, Shofstahl J, Sachsenberg T, et al. 2020. ThermoRawFileParser: modular, scalable, and cross-platform RAW file conversion. *J Proteome Res* 19(1):537-542.

## Related Skills

- peptide-identification - search raw spectra and convert vendor RAW to mzML
- quantification - compute MaxLFQ and TMT reporter-ion quantities from imported data
- protein-inference - resolve protein-group parsimony and razor assignment
- differential-abundance - normalize, impute (per the missingness diagnosis), and test
- proteomics-qc - assess run-level identification and quant quality
- dia-analysis - run DIA-NN to produce the report this skill imports
- expression-matrix/normalization - general intensity-matrix normalization patterns
- workflows/proteomics-pipeline - end-to-end pipeline that begins with this import step
