"""Built-in decoupled SearchProgram plugins."""
from __future__ import annotations

from .deep_characterization import DeepCharacterizationProgram
from .param_tuning import DeterministicCoordinatePolicy, ParamTuningProgram
from .ptm_discovery import (
    GenerateModTableActionHandler,
    PtmDiscoveryPolicy,
    PtmDiscoveryProgram,
    PtmEvidenceParser,
)
from .sav_mutation import (
    BuildVariantFastaActionHandler,
    SavDisambiguationJudge,
    SavDisambiguationParser,
    SavJudgeConfig,
    SavMutationPolicy,
    SavMutationProgram,
)
from .truncation_profiling import (
    TruncationAnalysisActionHandler,
    TruncationEvidenceParser,
    TruncationProfilingPolicy,
    TruncationProfilingProgram,
)

__all__ = [
    "BuildVariantFastaActionHandler",
    "DeepCharacterizationProgram",
    "DeterministicCoordinatePolicy",
    "GenerateModTableActionHandler",
    "ParamTuningProgram",
    "PtmDiscoveryPolicy",
    "PtmDiscoveryProgram",
    "PtmEvidenceParser",
    "SavDisambiguationJudge",
    "SavDisambiguationParser",
    "SavJudgeConfig",
    "SavMutationPolicy",
    "SavMutationProgram",
    "TruncationAnalysisActionHandler",
    "TruncationEvidenceParser",
    "TruncationProfilingPolicy",
    "TruncationProfilingProgram",
]
