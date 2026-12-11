---
name: easypqp
description: >-
  EasyPQP CLI command examples for building spectral libraries from PSM tables and iRT references.
metadata:
  pack: bottomup
  card-type: knowledge
  index-line: "EasyPQP CLI 命令示例：从 PSM 与 iRT 参考构建谱库"
  tool: "easypqp"
  allow-implicit-invocation: "false"
  last-updated: "2026-12-10"
---

# EasyPQP (`tool:easypqp`) CLI Command Reference

## 何时使用

### Spectral Library Generation

Real subcommands are `library`, `convert`, and `insilico-library` (there is no `easypqp convert --format diann` interface). Use `easypqp library` (with `--psmtsv`/`--rt_reference`) or let FragPipe emit a DIA-NN format library directly:

```bash
# Real easypqp subcommands: library, convert, insilico-library (NOT a convert --format diann).
easypqp library \
    --psmtsv psm.tsv \
    --rt_reference irt.tsv \
    --peptide_fdr_threshold 0.01 \
    --protein_fdr_threshold 0.01 \
    --out library.tsv
# FragPipe's DIA workflow can emit a DIA-NN format library directly -- prefer that when in FragPipe.
```

## 结果怎么解读

Verify `library.tsv` contains target transitions filtered at the requested peptide and protein FDR thresholds and inspect `find_tools(op='describe', tool='easypqp')` for declared outputs.
