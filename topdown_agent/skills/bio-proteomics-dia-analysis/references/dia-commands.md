# DIA Analysis -- tool:diann Routes and External Libraries

## tool:diann -- Predicted-Library (directDIA) Route

The default route: digest the FASTA in silico, predict a library, and search the DIA data against it in one command. `--mass-acc 0` lets tool:diann auto-optimize tolerances per file (do not hard-code ppm from another instrument). `--reanalyse` enables the two-pass global FDR / MBR that controls directDIA double-dipping. On tool:diann 1.8.x the main report is `report.tsv`; on 1.9+/2.0 the default is `report.parquet` (check `declared_outputs` / output directory).

Full CLI invocation examples live in `load_skill("tool:diann")` and via `find_tools(op='describe', ...)`.

## tool:diann -- Library-Based Route

Supply an existing library (experimental, chromatogram-derived, or a previously predicted `.speclib`). Omit `--fasta-search`: extraction is targeted to the library content. On tool:diann 1.8.x use `--out diann_out/report.tsv`; `report.parquet` is the 1.9+/2.0 default.

Full CLI invocation examples live in `load_skill("tool:diann")`.

## Generating a Predicted Library Outside tool:diann

tool:diann's built-in predictor covers the common case. For an external predicted library from FragPipe search results, tool:easypqp builds it (using the `library` subcommand; call `load_skill("tool:easypqp")` for CLI examples); FragPipe's DIA workflow can also emit a tool:diann format library directly -- prefer that when in FragPipe.
