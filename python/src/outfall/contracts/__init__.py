"""Typed contracts shared by the gateway, the router and the CLI.

The models are pydantic, and the exports here resolve lazily (PEP 562) so that
pydantic is only needed by the code that actually builds a model. The modules
that have to run *without* the gateway stack — `contracts/worker_protocol.py`
(the worker's wire format) and the dataset builder behind it — are imported by
the training kernel, which installs torch/transformers/peft and nothing else;
an eager re-export made `stage_dataset()` die on `No module named 'pydantic'`
in a torch-only environment. `from outfall.contracts import RouterConfig` is
still one statement, it just no longer happens because a parser was imported.
"""

from __future__ import annotations

import importlib
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:  # keeps the names visible to mypy and to editors
    from outfall.contracts.knowledge import (
        IndexState,
        KnowledgeEntry,
        KnowledgeHistoryRecord,
        Provenance,
        StoreManifest,
        Tombstone,
    )
    from outfall.contracts.types import (
        Artifact,
        ContextItem,
        DecisionLogConfig,
        Delegation,
        DelegationConfig,
        DelegationDefaults,
        DelegationResult,
        DelegationTarget,
        EventType,
        FallbackRef,
        KnowledgeConfig,
        LocalModelConfig,
        PrivacyConfig,
        PrivacyPatternConfig,
        ProviderAccount,
        ProviderConfig,
        ProviderPricing,
        ProviderQuota,
        RequestLogConfig,
        ResponseFormat,
        ResponseStyleConfig,
        RouterConfig,
        RouterEvent,
        StyleMode,
        TaskConstraints,
        TeacherConfig,
        WorkerConfig,
    )
    from outfall.contracts.worker_dataset import (
        Qwen4DatasetKind,
        Qwen4DatasetRow,
        Qwen4Expect,
        Qwen4Source,
        Qwen4Split,
        Qwen4Target,
        deterministic_id,
    )

__all__ = [
    "Artifact",
    "ContextItem",
    "Delegation",
    "DelegationConfig",
    "DelegationDefaults",
    "DelegationResult",
    "DelegationTarget",
    "EventType",
    "FallbackRef",
    "KnowledgeConfig",
    "KnowledgeEntry",
    "KnowledgeHistoryRecord",
    "IndexState",
    "LocalModelConfig",
    "PrivacyConfig",
    "PrivacyPatternConfig",
    "ProviderAccount",
    "ProviderConfig",
    "ProviderPricing",
    "ProviderQuota",
    "Provenance",
    "Qwen4DatasetKind",
    "Qwen4DatasetRow",
    "Qwen4Expect",
    "Qwen4Source",
    "Qwen4Split",
    "Qwen4Target",
    "DecisionLogConfig",
    "RequestLogConfig",
    "ResponseFormat",
    "ResponseStyleConfig",
    "RouterConfig",
    "RouterEvent",
    "StoreManifest",
    "StyleMode",
    "TaskConstraints",
    "TeacherConfig",
    "Tombstone",
    "WorkerConfig",
    "deterministic_id",
]

_MODELS = "outfall.contracts.types"
_KNOWLEDGE = "outfall.contracts.knowledge"
_KNOWLEDGE_NAMES = frozenset(
    {
        "IndexState",
        "KnowledgeEntry",
        "KnowledgeHistoryRecord",
        "Provenance",
        "StoreManifest",
        "Tombstone",
    }
)
_WORKER_DATASET = "outfall.contracts.worker_dataset"
_WORKER_DATASET_NAMES = frozenset(
    {
        "Qwen4DatasetKind",
        "Qwen4DatasetRow",
        "Qwen4Expect",
        "Qwen4Source",
        "Qwen4Split",
        "Qwen4Target",
        "deterministic_id",
    }
)


def __getattr__(name: str) -> Any:
    if name not in __all__:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    if name in _WORKER_DATASET_NAMES:
        module = _WORKER_DATASET
    elif name in _KNOWLEDGE_NAMES:
        module = _KNOWLEDGE
    else:
        module = _MODELS
    value = getattr(importlib.import_module(module), name)
    globals()[name] = value  # cache — the next access is a dict lookup
    return value


def __dir__() -> list[str]:
    return sorted(__all__)
