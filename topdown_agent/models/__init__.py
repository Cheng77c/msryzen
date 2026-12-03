"""Model access: configuration, key references, the model factory and failure classification."""
from topdown_agent.models.config import ModelConfigError, ModelRecord, ModelsConfig, Role
from topdown_agent.models.errors import ModelCallError, classify
from topdown_agent.models.factory import activate, cache_supported, config_revision, get_model, model_record

__all__ = [
    "ModelCallError",
    "ModelConfigError",
    "ModelRecord",
    "ModelsConfig",
    "Role",
    "activate",
    "cache_supported",
    "classify",
    "config_revision",
    "get_model",
    "model_record",
]
