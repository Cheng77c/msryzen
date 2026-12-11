---
name: diann
description: >-
  DIA-NN CLI command examples for predicted-library (directDIA) and library-based DIA proteomics runs, plus batch script reference.
compatibility: "bash; DIA-NN CLI (1.8.x / 1.9+)"
metadata:
  pack: bottomup
  card-type: knowledge
  index-line: "DIA-NN CLI 命令示例：directDIA 预测库、谱库搜索与批处理脚本"
  tool: "diann"
  allow-implicit-invocation: "false"
  last-updated: "2026-12-10"
---

# DIA-NN (`tool:diann`) CLI Command Reference

## 何时使用

### Tool Introspection

Inspect `find_tools(op='describe', tool='diann')` for the installed program version, `input_compatibility`, and `declared_outputs`.

### Common CLI Invocations

- Library-free (directDIA) discovery and quantification: `diann --fasta-search`
- Deep-learning predicted-library route (modern default): `diann --lib predicted.speclib` (or generate then search via `diann --fasta-search --gen-spec-lib`)
- Experimental or chromatogram library: `diann --lib experimental.tsv` / `diann --lib library.tsv` (no `--fasta-search`)

## 调用哪个脚本

### Predicted-Library (directDIA) Route

```bash
# Use --out diann_out/report.tsv on DIA-NN 1.8.x; report.parquet is the 1.9+/2.0 default.
diann \
    --f sample1.mzML --f sample2.mzML --lib "" --fasta uniprot_human.fasta --fasta-search \
    --gen-spec-lib --predictor --out diann_out/report.parquet --out-lib diann_out/report-lib.tsv \
    --qvalue 0.01 --matrices --mass-acc 0 --reanalyse --smart-profiling \
    --cut K*,R* --missed-cleavages 1 --min-pep-len 7 --max-pep-len 30 \
    --unimod4 --var-mods 1 --var-mod UniMod:35,15.994915,M --threads 8
```

Scripted batch invocation (see `scripts/diann_analysis.sh`):

```bash
diann \
    $MZML_ARGS --lib "" --fasta "$FASTA" --fasta-search --gen-spec-lib --predictor \
    --out "$OUTPUT_DIR/$REPORT_FILE" --out-lib "$OUTPUT_DIR/report-lib.tsv" \
    --qvalue $QVALUE --matrices --mass-acc 0 --reanalyse --smart-profiling \
    --cut "K*,R*" --missed-cleavages $MISSED_CLEAVAGES --min-pep-len 7 --max-pep-len 30 \
    --fixed-mod UniMod:4,57.021464,C --var-mods 1 --var-mod UniMod:35,15.994915,M \
    --threads $THREADS
```

### Library-Based Route

```bash
# Use --out diann_out/report.tsv on DIA-NN 1.8.x; report.parquet is the 1.9+/2.0 default.
diann \
    --f sample1.mzML --f sample2.mzML --lib spectral_library.tsv \
    --out diann_out/report.parquet --qvalue 0.01 --matrices \
    --mass-acc 0 --reanalyse --smart-profiling --threads 8
```

## 结果怎么解读

- Read the version-matched main report (`report.tsv` on DIA-NN 1.8.x, `report.parquet` on 1.9+/2.0) and verify `declared_outputs` via `find_tools(op='describe', tool='diann')`.
- Apply precursor and protein-group q-value filtering and matrix reconciliation as documented in `bio-proteomics-dia-analysis`.

## 失败码含义

`scripts/diann_analysis.sh` is a bash batch template running with `set -e` and exits non-zero on DIA-NN CLI or shell errors; check stderr and verify CLI flags and output filenames against the installed DIA-NN version.
