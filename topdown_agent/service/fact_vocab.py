"""Single source of truth for result-fact extractor kinds and config keys.

Zero-dependency leaf module so both ``service/artifact_types.py`` (validation of
type-level defaults) and ``service/facts.py`` (extractor dispatch) share one
vocabulary without circular imports or cold-start bloat.
"""
from __future__ import annotations

#: Output-driven fact extractors registered in ``service/facts.py::_EXTRACTORS``.
OUTPUT_FACT_KINDS: frozenset[str] = frozenset({
    "fasta",
    "features",
    "file_stats",
    "identifications",
    "mzml_spectra",
    "proteoforms",
    "psm",
    "spectra",
    "table_columns",
    "table_rows",
    "table_samples",
    "xml_tag",
})

#: Allowed config keys in a ``facts.<name>`` mapping (meta.yml and packs/_formats/types.yaml).
FACT_FIELDS: frozenset[str] = frozenset({
    "after_column",
    "basis",
    "by_role",
    "columns",
    "count_unquantified",
    "cutoff_from_preamble",
    "cutoff_level",
    "decoy",
    "decoy_values",
    "else_scope",
    "fdr_param",
    "kind",
    "label_column",
    "method",
    "nonzero_column",
    "only_if_param",
    "output_type",
    "parser",
    "pattern",
    "pattern_unless",
    "position",
    "primary_role",
    "protein_column",
    "protein_reports",
    "q_column",
    "q_threshold",
    "scope",
    "suffixes",
    "tag",
    "when_param",
})
