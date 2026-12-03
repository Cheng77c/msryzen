"""UniProt protein database query utilities.

Provides search and fetch functions for UniProtKB, UniParc, and UniRef
databases via the unipressed client library.
"""

from topdown_agent.uniprot.exceptions import UniProtServiceError, UniProtUpstreamError
from topdown_agent.uniprot.fields import (
    FIELDS_BY_DATABASE,
    UNIPARC_FIELDS,
    UNIPROTKB_FIELDS,
    UNIREF_FIELDS,
)
from topdown_agent.uniprot.service import configure_http_pool, fetch_proteins, search_proteins

__all__ = [
    "UniProtServiceError",
    "UniProtUpstreamError",
    "search_proteins",
    "fetch_proteins",
    "configure_http_pool",
    "UNIPROTKB_FIELDS",
    "UNIPARC_FIELDS",
    "UNIREF_FIELDS",
    "FIELDS_BY_DATABASE",
]
