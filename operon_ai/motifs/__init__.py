"""Proven Structural Control Motifs.

Consolidates the biological and cybernetic control motifs backed by formal
theorems, replayable :class:`~operon_ai.core.certificate.Certificate` checks,
or empirical comparative benchmarks (Monograph §4–§6; Paper 4):

- **Conjunctive Verification:** :class:`ReviewerGate`, :func:`reviewer_gate`,
  :class:`CoherentFeedForwardLoop`
- **Quorum with Auto-Inducer Decay:** :class:`QuorumSensingBio`
- **Chaperone Structural Refolding:** :class:`Chaperone`, :class:`ChaperoneLoop`
- **Metabolic Priority Gating & State Integrity:** :class:`ATP_Store`,
  :class:`MTORScaler`, :class:`DNARepair`, :class:`Genome`
- **Two-Signal Immune Surveillance & Stagnation Monitoring:**
  :class:`ImmuneSystem`, :class:`InnateImmunity`, :class:`StagnationMonitor`
- **Spatial Coordination & Multiscale Boundaries:** :class:`DiffusionField`,
  :class:`MorphogenGradient`, :class:`Tissue`, :class:`TissueBoundary`,
  :class:`PlasmidRegistry`
"""

from ..coordination.diffusion import DiffusionField, DiffusionParams, MorphogenSource
from ..coordination.morphogen import (
    GradientOrchestrator,
    MorphogenGradient,
    MorphogenType,
    MorphogenValue,
)
from ..coordination.quorum_sensing import (
    AutoinducerSignal,
    QuorumSensingBio,
    SignalEnvironment,
)
from ..healing.chaperone_loop import (
    ChaperoneLoop,
    HealingOutcome,
    HealingResult,
    RefoldingAttempt,
)
from ..health.epiplexity import (
    DistanceProvider,
    EmbeddingProvider,
    HealthStatus,
    MockEmbeddingProvider,
    StagnationMonitor,
    StagnationResult,
    StagnationState,
)
from ..multicell.cell_type import CellType, DifferentiatedCell, ExpressionProfile
from ..multicell.tissue import Tissue, TissueBoundary, TissueError
from ..organelles.chaperone import (
    Chaperone,
    EnhancedFoldedProtein,
    FoldingAttempt,
    FoldingStrategy,
)
from ..organelles.plasmid import (
    AcquisitionResult,
    Plasmid,
    PlasmidError,
    PlasmidRegistry,
)
from ..patterns.review import ReviewerGate, reviewer_gate
from ..patterns.types import ReviewerGateConfig, ReviewerGateResult
from ..state.dna_repair import (
    CorruptionType,
    DamageReport,
    DamageSeverity,
    DNARepair,
    RepairStrategy,
    StateCheckpoint,
)
from ..state.genome import ExpressionLevel, Gene, GeneType, Genome, Mutation
from ..state.metabolism import (
    ATP_Store,
    EnergyTransaction,
    EnergyType,
    MetabolicAccessPolicy,
    MetabolicState,
)
from ..state.mtor import AMPKRatio, MTORScaler, ScalingState
from ..surveillance.immune_system import ImmuneSystem
from ..surveillance.innate import (
    InflammationLevel,
    InflammationResponse,
    InflammationState,
    InnateCheckResult,
    InnateImmunity,
    PAMPCategory,
    TLRPattern,
)
from ..topology.loops import (
    CircuitState,
    CoherentFeedForwardLoop,
    GateLogic,
    LoopResult,
    NegativeFeedbackLoop,
)

__all__ = [
    # Conjunctive verification (CFFL)
    "ReviewerGate",
    "ReviewerGateConfig",
    "ReviewerGateResult",
    "reviewer_gate",
    "CoherentFeedForwardLoop",
    "NegativeFeedbackLoop",
    "GateLogic",
    "CircuitState",
    "LoopResult",
    # Quorum with auto-inducer decay
    "QuorumSensingBio",
    "AutoinducerSignal",
    "SignalEnvironment",
    # Chaperone structural refolding
    "Chaperone",
    "FoldingStrategy",
    "FoldingAttempt",
    "EnhancedFoldedProtein",
    "ChaperoneLoop",
    "HealingResult",
    "HealingOutcome",
    "RefoldingAttempt",
    # Metabolic priority gating, scaling & integrity
    "ATP_Store",
    "MetabolicState",
    "EnergyType",
    "EnergyTransaction",
    "MetabolicAccessPolicy",
    "MTORScaler",
    "AMPKRatio",
    "ScalingState",
    "DNARepair",
    "StateCheckpoint",
    "CorruptionType",
    "DamageSeverity",
    "DamageReport",
    "RepairStrategy",
    "Genome",
    "Gene",
    "GeneType",
    "ExpressionLevel",
    "Mutation",
    # Two-signal surveillance & stagnation monitoring
    "ImmuneSystem",
    "InnateImmunity",
    "InnateCheckResult",
    "TLRPattern",
    "PAMPCategory",
    "InflammationLevel",
    "InflammationState",
    "InflammationResponse",
    "StagnationMonitor",
    "StagnationState",
    "StagnationResult",
    "HealthStatus",
    "EmbeddingProvider",
    "MockEmbeddingProvider",
    "DistanceProvider",
    # Spatial coordination & multiscale boundaries
    "DiffusionField",
    "MorphogenSource",
    "DiffusionParams",
    "MorphogenGradient",
    "MorphogenType",
    "MorphogenValue",
    "GradientOrchestrator",
    "Tissue",
    "TissueBoundary",
    "TissueError",
    "CellType",
    "ExpressionProfile",
    "DifferentiatedCell",
    "Plasmid",
    "PlasmidRegistry",
    "PlasmidError",
    "AcquisitionResult",
]
