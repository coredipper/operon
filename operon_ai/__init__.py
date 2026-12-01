"""
Operon: Functorial Pattern Spaces and Verifiable Interfaces for Agentic Control
===============================================================================

Operon provides a minimal, category-theoretically grounded library for building
and analyzing reliable AI agent systems across five cohesive layers:

1. **Core Pattern Space & Semantics** (``operon_ai.core``):
   Typed wiring diagrams (``WiringDiagram``, ``Optic``, ``BarrierFilter``),
   composable coalgebras (``Coalgebra``, ``StateMachine``), functorial pattern
   realizations (``PatternSpec``, ``Realization``, ``LaxityReport``,
   ``PolycomputingFiber``), replayable ``Certificate`` invariants, and
   bi-temporal epistemic light cones (``CognitiveLightCone``, ``epistemic_analyze``).
2. **Bi-Temporal Substrate** (``operon_ai.memory``):
   Append-only factual memory (``BiTemporalMemory``) with valid-time and
   record-time axes for auditable belief-state reconstruction.
3. **Proven Control Motifs** (``operon_ai.motifs``):
   Conjunctive verification (``ReviewerGate``), decaying-signal quorum sensing
   (``QuorumSensingBio``), chaperone refolding (``Chaperone``, ``ChaperoneLoop``),
   metabolic priority gating & integrity (``ATP_Store``, ``MTORScaler``,
   ``DNARepair``, ``Genome``), two-signal surveillance & stagnation monitoring
   (``ImmuneSystem``, ``StagnationMonitor``), morphogen diffusion
   (``DiffusionField``, ``MorphogenGradient``), and multiscale boundaries
   (``Tissue``, ``TissueBoundary``, ``PlasmidRegistry``).
4. **Composable Runtime & Providers** (``operon_ai.runtime``):
   ``SkillOrganism``, ``SkillStage``, ``SpecialistSwarm``, ``WatcherComponent``,
   ``VerifierComponent``, ``CertificateGateComponent``, ``Nucleus``, and LLM
   provider backends.
5. **Portability Adapters** (``operon_ai.adapters``):
   Framework-neutral ``ExternalTopology`` IR, ``CompilerFunctor``, LangGraph,
   and A2A/provenance certificate contracts.

Legacy cellular-organelle wrappers and secondary symbols previously exported at
top level remain accessible via PEP 562 lazy shims (emitting ``DeprecationWarning``)
or directly under ``operon_ai.legacy``.
"""

from __future__ import annotations

from typing import Any

# =============================================================================
# 1. Core: Pattern Space, Realization, Epistemic Light Cones & Certificates
# =============================================================================
from .core.certificate import (
    Certificate,
    CertificateVerification,
    certificate_from_dict,
    certificate_to_dict,
)
from .core.coalgebra import (
    Coalgebra,
    FunctionalCoalgebra,
    StateMachine,
    check_bisimulation,
)
from .core.denature import (
    BarrierFilter,
    ChainFilter,
    NormalizeFilter,
    StripMarkupFilter,
)
from .core.epistemic import (
    EpistemicAnalysis,
    TopologyClass,
    analyze as epistemic_analyze,
)
from .core.light_cone import CognitiveLightCone
from .core.optics import (
    ComposedOptic,
    LensOptic,
    Optic,
    OpticError,
    PrismOptic,
    TraversalOptic,
)
from .core.pattern import (
    LaxityReport,
    LensProjection,
    PatternSpec,
    PolycomputingFiber,
    Realization,
)
from .core.types import (
    ApprovalToken,
    Capability,
    DataType,
    IntegrityLabel,
)
from .core.wagent import (
    ModuleSpec,
    PortType,
    Wire,
    WiringDiagram,
    WiringError,
)
from .core.wiring_runtime import DiagramExecutor

# =============================================================================
# 2. Memory: Bi-Temporal Epistemic Substrate
# =============================================================================
from .memory.bitemporal import (
    BiTemporalFact,
    BiTemporalMemory,
    BiTemporalQuery,
)

# =============================================================================
# 3. Proven Structural Control Motifs
# =============================================================================
from .coordination.diffusion import DiffusionField
from .coordination.morphogen import MorphogenGradient
from .coordination.quorum_sensing import QuorumSensingBio
from .healing.chaperone_loop import ChaperoneLoop
from .health.epiplexity import HealthStatus, StagnationMonitor
from .multicell.tissue import Tissue, TissueBoundary
from .organelles.chaperone import Chaperone
from .organelles.plasmid import PlasmidRegistry
from .state.dna_repair import DNARepair
from .state.genome import Genome
from .state.metabolism import ATP_Store
from .state.mtor import MTORScaler
from .surveillance.immune_system import ImmuneSystem

# =============================================================================
# 4. Composable Runtime & Providers
# =============================================================================
from .organelles.nucleus import Nucleus
from .patterns.advisor import advise_topology
from .patterns.certificate_gate import CertificateGateComponent
from .patterns.organism import SkillOrganism, TelemetryProbe, skill_organism
from .patterns.review import ReviewerGate, reviewer_gate
from .patterns.swarm import SpecialistSwarm, specialist_swarm
from .patterns.types import SkillStage
from .patterns.verifier import VerifierComponent
from .patterns.watcher import WatcherComponent
from .providers import (
    AnthropicProvider,
    GeminiProvider,
    LLMProvider,
    MockProvider,
    OpenAIProvider,
)

# =============================================================================
# Canonical Public API (~60 focused symbols across 5 layers)
# =============================================================================
__all__ = [
    # 1. Core: Pattern Space, Realization, Epistemic Light Cones & Certificates
    "WiringDiagram",
    "ModuleSpec",
    "PortType",
    "Wire",
    "WiringError",
    "DiagramExecutor",
    "DataType",
    "IntegrityLabel",
    "Capability",
    "ApprovalToken",
    "Optic",
    "OpticError",
    "LensOptic",
    "PrismOptic",
    "TraversalOptic",
    "ComposedOptic",
    "BarrierFilter",
    "StripMarkupFilter",
    "NormalizeFilter",
    "ChainFilter",
    "Coalgebra",
    "StateMachine",
    "FunctionalCoalgebra",
    "check_bisimulation",
    "PatternSpec",
    "Realization",
    "LaxityReport",
    "LensProjection",
    "PolycomputingFiber",
    "Certificate",
    "CertificateVerification",
    "certificate_to_dict",
    "certificate_from_dict",
    "CognitiveLightCone",
    "EpistemicAnalysis",
    "TopologyClass",
    "epistemic_analyze",
    "advise_topology",
    # 2. Memory: Bi-Temporal Epistemic Substrate
    "BiTemporalMemory",
    "BiTemporalFact",
    "BiTemporalQuery",
    # 3. Proven Control Motifs
    "ReviewerGate",
    "reviewer_gate",
    "QuorumSensingBio",
    "Chaperone",
    "ChaperoneLoop",
    "ATP_Store",
    "MTORScaler",
    "DNARepair",
    "Genome",
    "ImmuneSystem",
    "StagnationMonitor",
    "HealthStatus",
    "DiffusionField",
    "MorphogenGradient",
    "Tissue",
    "TissueBoundary",
    "PlasmidRegistry",
    # 4. Runtime & Providers
    "SkillOrganism",
    "SkillStage",
    "skill_organism",
    "SpecialistSwarm",
    "specialist_swarm",
    "WatcherComponent",
    "VerifierComponent",
    "CertificateGateComponent",
    "TelemetryProbe",
    "Nucleus",
    "LLMProvider",
    "MockProvider",
    "OpenAIProvider",
    "AnthropicProvider",
    "GeminiProvider",
]


def __getattr__(name: str) -> Any:
    """PEP 562 lazy deprecation bridge for pre-v0.40 top-level exports."""
    from .legacy import LEGACY_EXPORTS, resolve_legacy

    if name in LEGACY_EXPORTS:
        return resolve_legacy(name, warn=True, stacklevel=2)
    raise AttributeError(f"module 'operon_ai' has no attribute {name!r}")


# Single source of truth is pyproject.toml. importlib.metadata resolves the
# version by *distribution name*, independent of which path `import operon_ai`
# loaded — so a source checkout could otherwise report a different operon-ai
# installed elsewhere in the environment. Prefer the pyproject.toml adjacent to
# this package (source tree); fall back to installed dist metadata, then a
# sentinel. This keeps pyproject.toml authoritative and non-drifting.
def _resolve_version() -> str:
    from pathlib import Path

    pyproject = Path(__file__).resolve().parent.parent / "pyproject.toml"
    if pyproject.is_file():
        try:
            import tomllib  # stdlib >= 3.11 (project's minimum)

            with pyproject.open("rb") as fh:
                return tomllib.load(fh)["project"]["version"]
        except Exception:
            pass  # malformed/unexpected — fall through to dist metadata
    try:
        from importlib.metadata import version as _v

        return _v("operon-ai")
    except Exception:
        return "0.0.0+unknown"  # not installed and no source pyproject


__version__ = _resolve_version()
del _resolve_version
