"""Program registry and fail-closed capability preflight for search programs."""
from __future__ import annotations

from .contracts import PipelineSpec, ProgramMetadata
from .protocols import SearchProgram
from .tool_adapter import CapabilityError, RegistryToolAdapter


class HarnessRegistry:
    """Registers SearchProgram plugins and performs fail-closed preflight checks."""

    def __init__(self) -> None:
        self._programs: dict[str, SearchProgram] = {}

    def register(self, program: SearchProgram, *, replace: bool = False) -> None:
        """Register a SearchProgram by its metadata.name."""
        name = program.metadata.name
        if not name or not name.strip():
            raise ValueError("program metadata.name must be non-empty")
        if name in self._programs and not replace:
            raise ValueError(f"search program {name!r} is already registered")
        self._programs[name] = program

    def get(self, name: str) -> SearchProgram:
        """Look up a registered SearchProgram by name."""
        if name not in self._programs:
            raise KeyError(f"unknown search program {name!r}")
        return self._programs[name]

    def list_programs(self) -> tuple[ProgramMetadata, ...]:
        """Return sorted ProgramMetadata entries for API and UI discovery."""
        return tuple(self._programs[k].metadata for k in sorted(self._programs))

    def preflight_program(self, program: SearchProgram, adapter: RegistryToolAdapter, pipeline: PipelineSpec) -> None:
        """Validate pipeline and verify all capabilities/families declared by *program* are present."""
        adapter.validate_pipeline(pipeline)
        available_caps: set[str] = set()
        available_fams: set[str] = set()
        for step in pipeline.steps:
            spec = adapter.get_spec(adapter.resolve_step_tool(step))
            available_caps.update(getattr(spec, "capabilities", ()))
            available_fams.update(getattr(spec, "family", ()))
        meta = program.metadata
        needed_caps = set(meta.required_capabilities)
        for phase in meta.phases:
            needed_caps.update(phase.required_capabilities)
        missing_caps = needed_caps - available_caps
        missing_fams = set(meta.required_families) - available_fams
        if missing_caps or missing_fams:
            raise CapabilityError(
                f"program {meta.name!r} preflight failed: missing capabilities={sorted(missing_caps)} "
                f"families={sorted(missing_fams)}"
            )
        preflight_hook = getattr(program, "preflight", None)
        if callable(preflight_hook):
            preflight_hook(adapter, pipeline)
        for _phase_spec, sub_prog in getattr(program, "phases", ()):
            sub_hook = getattr(sub_prog, "preflight", None)
            if callable(sub_hook):
                sub_hook(adapter, pipeline)

    def preflight(self, name: str, adapter: RegistryToolAdapter, pipeline: PipelineSpec) -> None:
        """Validate pipeline and verify all capabilities/families declared by *name* are present."""
        self.preflight_program(self.get(name), adapter, pipeline)


def default_registry() -> HarnessRegistry:
    """Create a HarnessRegistry pre-populated with built-in search programs."""
    from .programs.deep_characterization import DeepCharacterizationProgram
    from .programs.param_tuning import ParamTuningProgram
    from .programs.ptm_discovery import PtmDiscoveryProgram
    from .programs.sav_mutation import SavMutationProgram
    from .programs.truncation_profiling import TruncationProfilingProgram

    reg = HarnessRegistry()
    reg.register(ParamTuningProgram())
    reg.register(PtmDiscoveryProgram())
    reg.register(TruncationProfilingProgram())
    reg.register(SavMutationProgram())
    reg.register(DeepCharacterizationProgram())
    return reg
