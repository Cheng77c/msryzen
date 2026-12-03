"""Field name constants for each UniProt database.

Pass values from these sets in the ``fields`` parameter of
``search_proteins`` / ``fetch_proteins`` to control which keys appear
in each result record.
"""

# ---------------------------------------------------------------------------
# UniProtKB fields
# ---------------------------------------------------------------------------
UNIPROTKB_FIELDS: frozenset[str] = frozenset(
    [
        # Names & Taxonomy
        "accession",
        "id",
        "gene_names",
        "gene_primary",
        "gene_synonym",
        "gene_oln",
        "gene_orf",
        "organism_name",
        "organism_id",
        "protein_name",
        "xref_proteomes",
        "lineage",
        "lineage_ids",
        "virus_hosts",
        # Sequences
        "sequence",
        "length",
        "mass",
        "fragment",
        "organelle",
        "sequence_version",
        "cc_alternative_products",
        "ft_var_seq",
        "ft_variant",
        "cc_polymorphism",
        "cc_rna_editing",
        "cc_sequence_caution",
        # Function
        "cc_function",
        "cc_catalytic_activity",
        "ec",
        "cc_pathway",
        "cc_cofactor",
        "ft_act_site",
        "ft_binding",
        "ft_dna_bind",
        "ft_site",
        "cc_activity_regulation",
        "absorption",
        "kinetics",
        "ph_dependence",
        "redox_potential",
        "temp_dependence",
        "rhea",
        # Miscellaneous
        "annotation_score",
        "cc_caution",
        "keyword",
        "keywordid",
        "reviewed",
        # Interaction
        "cc_interaction",
        "cc_subunit",
        # Expression
        "cc_developmental_stage",
        "cc_induction",
        "cc_tissue_specificity",
        # Subcellular location
        "cc_subcellular_location",
        "ft_transmem",
        "ft_intramem",
        "ft_topo_dom",
        # PTM / Processing
        "ft_chain",
        "ft_crosslnk",
        "ft_disulfid",
        "ft_carbohyd",
        "ft_lipid",
        "ft_mod_res",
        "ft_peptide",
        "ft_propep",
        "ft_signal",
        "ft_transit",
        "cc_ptm",
        # Structure
        "structure_3d",
        "ft_helix",
        "ft_strand",
        "ft_turn",
        # Dates
        "date_created",
        "date_modified",
        "date_sequence_modified",
        # Pathology
        "cc_disease",
        "cc_allergen",
        "cc_pharmaceutical",
        "cc_toxic_dose",
        # Family & Domains
        "ft_coiled",
        "ft_compbias",
        "ft_domain",
        "ft_motif",
        "ft_region",
        "ft_repeat",
        "ft_zn_fing",
        "cc_domain",
        "cc_similarity",
    ]
)

# ---------------------------------------------------------------------------
# UniParc fields
# ---------------------------------------------------------------------------
UNIPARC_FIELDS: frozenset[str] = frozenset(
    [
        "upi",
        "gene",
        "organism_id",
        "organism",
        "protein",
        "proteome",
        "checksum",
        "length",
        "sequence",
        "accession",
        "first_seen",
        "last_seen",
        "CDD",
        "Gene3D",
        "HAMAP",
        "PANTHER",
        "Pfam",
        "PIRSF",
        "PRINTS",
        "PROSITE",
        "SFLD",
        "SMART",
        "SUPFAM",
        "NCBIfam",
    ]
)

# ---------------------------------------------------------------------------
# UniRef fields
# ---------------------------------------------------------------------------
UNIREF_FIELDS: frozenset[str] = frozenset(
    [
        "id",
        "name",
        "common_taxon",
        "common_taxonid",
        "organism_id",
        "organism",
        "identity",
        "length",
        "sequence",
        "types",
        "members",
        "count",
        "date_modified",
    ]
)

# Convenience mapping: database name → valid fields set
FIELDS_BY_DATABASE: dict[str, frozenset[str]] = {
    "uniprotkb": UNIPROTKB_FIELDS,
    "uniparc": UNIPARC_FIELDS,
    "uniref": UNIREF_FIELDS,
}
