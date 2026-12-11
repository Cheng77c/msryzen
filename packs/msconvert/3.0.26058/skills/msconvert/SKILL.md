---
name: msconvert
description: >-
  MSConvert CLI command examples for demultiplexing staggered/overlapping DIA acquisition files during format conversion.
metadata:
  pack: platform
  card-type: knowledge
  index-line: "MSConvert CLI 命令示例：交错 DIA 窗口解复用转换"
  tool: "msconvert"
  allow-implicit-invocation: "false"
  last-updated: "2026-12-10"
---

# MSConvert (`tool:msconvert`) CLI Command Reference

## 何时使用

### Staggered / Overlapping DIA Window Demultiplexing

Staggered/overlapping DIA acquisition data must be demultiplexed at conversion before search:

```bash
msconvert --filter "demultiplex optimization=overlap_only"
```

## 结果怎么解读

Confirm the converted `.mzML` files contain demultiplexed isolation windows before downstream DIA search; inspect `find_tools(op='describe', tool='msconvert')` for supported input extensions and declared outputs.
