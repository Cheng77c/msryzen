"""Template kernel — YAML-backed pipeline presets.

Spec: docs/design/template-system-design.md
"""
from __future__ import annotations

from .instantiator import InstantiatedStep, MultiParentNotSupported, instantiate
from .loader import load_all, validate
from .models import (
    LoadWarning,
    Template,
    TemplateEdge,
    TemplateMetadata,
    TemplateStep,
    TemplateValidationError,
)

__all__ = [
    "Template",
    "TemplateStep",
    "TemplateEdge",
    "TemplateMetadata",
    "LoadWarning",
    "TemplateValidationError",
    "load_all",
    "validate",
    "instantiate",
    "InstantiatedStep",
    "MultiParentNotSupported",
]
