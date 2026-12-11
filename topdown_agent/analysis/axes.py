"""QC axis name constants for top-down proteomics analysis.

Each ``QualityMetric`` carries an ``axis`` field tagging it with one of these
constants. The 8 active axes adapt the bottom-up NIST MSQC / QuaMeter 6-axis
framework (HUPO-PSI mzQC compatible at the conceptual level) and add 3 axes
that are top-down specific. Axis 9 (cross-deconv consistency) is reserved for
v2 — it requires multi-job orchestration that this analysis layer does not
have access to.

References:
    - QuaMeter / NIST MSQC: 6-axis framework (chromatography, ion source,
      dynamic sampling, MS1, MS2, identification)
    - HUPO-PSI mzQC: standardized QC vocabulary (MS:4000xxx)
    - Top-down additions justified by REPORT.md and Tabb 2023:
        * Deconvolution quality (top-down deconvolution specific)
        * Proteoform characterization (modification distribution, sequence
          coverage)
        * Cross-deconv consistency (v2)
"""

# ── Bottom-up axes that map directly to top-down ──────────────────────────────
CHROMATOGRAPHY = "chromatography"
DYNAMIC_SAMPLING = "dynamic_sampling"
MS1_SIGNALS = "ms1_signals"

# ── Bottom-up axes adapted for top-down (different ranges/expectations) ───────
ION_SOURCE = "ion_source"           # TD precursor charge dist spans +6..+60
MS2_SIGNALS = "ms2_signals"          # TD MS2 peak density ~10x BU
IDENTIFICATION = "identification"    # PrSM/proteoform replaces peptide

# ── Top-down specific axes (industry gap) ─────────────────────────────────────
DECONVOLUTION = "deconvolution"
PROTEOFORM_CHARACTERIZATION = "proteoform_characterization"

# ── Reserved for v2; not implemented in this version ──────────────────────────
# CROSS_DECONV_CONSISTENCY = "cross_deconv_consistency"

ALL_AXES: tuple[str, ...] = (
    CHROMATOGRAPHY,
    ION_SOURCE,
    DYNAMIC_SAMPLING,
    MS1_SIGNALS,
    MS2_SIGNALS,
    IDENTIFICATION,
    DECONVOLUTION,
    PROTEOFORM_CHARACTERIZATION,
)
