"""Small, independent modification and sequence fixtures."""

MODIFICATIONS = [
    {"name": "Neutral shift", "mass": 12.5, "residues": "K", "position": "any", "unimod_id": -1},
    {"name": "Terminal shift", "mass": -3.25, "residues": "Q", "position": "N-term", "unimod_id": -1},
]

DICTIONARY = {
    "ptms": [
        {"id": "neutral", "name_en": "Neutral shift", "delta_mass": 12.5,
         "residue_specificity": ["K"]},
        {"id": "terminal", "name_en": "Terminal shift", "delta_mass": -3.25,
         "residue_specificity": ["Q"], "n_term_only": True},
    ],
    "scenarios": {"neutral": {
        "num_shift": 0, "variable_ptm_num": 1,
        "variable_ptm_ids": ["neutral", "terminal"],
        "rationale_cn": "合成修饰集合", "caveats": ["仅用于验证执行契约"],
    }},
}

FASTA = ">neutral_sequence\nQAKLAGKAGAGKAGLAKAGAK\n"
MSALIGN = (
    "BEGIN IONS\nSPECTRUM_ID=0\nSCANS=1\nRETENTION_TIME=1\nACTIVATION=HCD\n"
    "LEVEL=2\nPRECURSOR_WINDOW_BEGIN=999\nPRECURSOR_WINDOW_END=1003\n"
    "PRECURSOR_FEATURE_ID=0\nPRECURSOR_INTENSITY=100\n"
    "PRECURSOR_MZ=1001\nPRECURSOR_CHARGE=2\nPRECURSOR_MASS=2000\n"
    + "".join(f"{100 + i * 50}.0\t100.0\t1\n" for i in range(15))
    + "END IONS\n"
)
