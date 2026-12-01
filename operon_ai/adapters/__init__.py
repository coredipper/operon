"""Framework-Neutral Portability Adapters and Certificate Contracts.

This package exposes the **Tier 1** portability surface of Operon:
- Framework-agnostic IR (:class:`ExternalTopology`, :func:`analyze_external_topology`)
- Categorical compilation (:class:`Architecture`, :class:`CompilerFunctor`,
  :class:`PreservationResult`, :data:`langgraph_functor`)
- Cross-framework certificate transport (A2A certificate parts, Gas City,
  AgentFlow, and DSPy compile provenance certificates)
- LangGraph watcher integration (:func:`operon_watcher_node`)

Exploratory framework-specific adapters and seeders (Swarms, DeerFlow, Ralph,
Scion, AnimaWorks, A-Evolve, GEPA, workflow generation) are available cleanly
under :mod:`operon_ai.adapters.contrib` (and remain accessible via
:mod:`operon_ai.convergence` for backward compatibility).
"""

from ..convergence.a2a_certificate import (
    A2A_CERTIFICATE_MIME_TYPE,
    A2A_CERTIFICATE_SCHEMA,
    InvalidCertificatePartError,
    UnknownTheoremError,
    agent_card_skill_for_theorem,
    certificate_from_a2a_part,
    certificate_to_a2a_part,
    is_certificate_part,
    safe_certificate_from_a2a_part,
)
from ..convergence.agentflow_adapter import (
    AgentflowCertificateAdapter,
    EdgeEvent,
    EvolveEvent,
    NodeEvent,
)
from ..convergence.agentflow_certificate import make_agentflow_compile_certificate
from ..convergence.categorical import (
    Architecture,
    CompilationResult,
    CompilerFunctor,
    PreservationResult,
    extract_architecture,
    extract_compiled_architecture,
    langgraph_functor,
)
from ..convergence.dspy_certificate import make_dspy_compile_certificate
from ..convergence.gascity_adapter import (
    DispatchEvent,
    GascityCertificateAdapter,
    HookEvent,
    MailEvent,
    verification_to_dolt_envelope,
)
from ..convergence.langgraph_watcher import (
    create_watcher_config,
    operon_watcher_node,
)
from ..convergence.swarms_adapter import (
    analyze_external_topology,
    topology_to_template,
)
from ..convergence.types import AdapterResult, ExternalTopology, RuntimeConfig

__all__ = [
    # Core IR & analysis
    "AdapterResult",
    "ExternalTopology",
    "RuntimeConfig",
    "analyze_external_topology",
    "topology_to_template",
    # Categorical compilation
    "Architecture",
    "CompilationResult",
    "CompilerFunctor",
    "PreservationResult",
    "extract_architecture",
    "extract_compiled_architecture",
    "langgraph_functor",
    # LangGraph watcher
    "operon_watcher_node",
    "create_watcher_config",
    # A2A certificate codec
    "A2A_CERTIFICATE_SCHEMA",
    "A2A_CERTIFICATE_MIME_TYPE",
    "UnknownTheoremError",
    "InvalidCertificatePartError",
    "certificate_to_a2a_part",
    "certificate_from_a2a_part",
    "safe_certificate_from_a2a_part",
    "is_certificate_part",
    "agent_card_skill_for_theorem",
    # Production certificate hooks
    "GascityCertificateAdapter",
    "HookEvent",
    "DispatchEvent",
    "MailEvent",
    "verification_to_dolt_envelope",
    "AgentflowCertificateAdapter",
    "NodeEvent",
    "EdgeEvent",
    "EvolveEvent",
    "make_dspy_compile_certificate",
    "make_agentflow_compile_certificate",
]
