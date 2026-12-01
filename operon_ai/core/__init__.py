"""
Operon Core: Fundamental Types and Agents
=========================================

The core module provides the fundamental building blocks:
- BioAgent: The basic signal-processing agent abstraction
- Signal: Input messages (transcription factors)
- ActionProtein: Output actions (expressed proteins)
- FoldedProtein: Validated output structures
- CellState: Aggregate agent state
- Pathway: Signal routing
"""

from .agent import BioAgent, BioAgentConfig
from .types import (
    Signal,
    SignalType,
    SignalStrength,
    ActionProtein,
    ActionType,
    IntegrityLabel,
    DataType,
    Capability,
    ApprovalToken,
    FoldedProtein,
    CellState,
    Pathway,
)
from .wagent import (
    WiringError,
    ResourceCost,
    PortType,
    ModuleSpec,
    Wire,
    WiringDiagram,
)
from .denature import (
    BarrierFilter,
    DenatureFilter,
    SummarizeFilter,
    StripMarkupFilter,
    NormalizeFilter,
    ChainFilter,
)
from .certificate import (
    Certificate,
    CertificateVerification,
    certificate_to_dict,
    certificate_from_dict,
    register_verify_fn,
    resolve_verify_fn,
    verify_compiled,
)
from .pattern import (
    SubstrateKind,
    PatternSpec,
    LaxityReport,
    Realization,
    LensProjection,
    PolycomputingEntry,
    PolycomputingFiber,
    cffl_correlated_failure,
    frechet_hoeffding_rho_bounds,
)
from .light_cone import (
    CognitiveLightCone,
)
from .coalgebra import (
    Coalgebra,
    StateMachine,
    FunctionalCoalgebra,
    ParallelCoalgebra,
    SequentialCoalgebra,
    TransitionRecord,
    BisimulationResult,
    check_bisimulation,
)
from .optics import (
    Optic,
    OpticError,
    LensOptic,
    PrismOptic,
    TraversalOptic,
    BudgetOptic,
    ComposedOptic,
)
from .analyzer import (
    Optimization,
    dependency_graph,
    find_independent_groups,
    find_dead_wires,
    critical_path,
    total_cost,
    suggest_optimizations,
)
from .optimizer import (
    OptimizedDiagram,
    OptimizationPass,
    EliminateDeadWires,
    ParallelGrouping,
    CostOrderSchedule,
    optimize,
)

__all__ = [
    "BioAgent",
    "Signal",
    "SignalType",
    "SignalStrength",
    "ActionProtein",
    "ActionType",
    "IntegrityLabel",
    "DataType",
    "Capability",
    "ApprovalToken",
    "FoldedProtein",
    "CellState",
    "Pathway",
    "WiringError",
    "ResourceCost",
    "PortType",
    "ModuleSpec",
    "Wire",
    "WiringDiagram",
    "BarrierFilter",
    "DenatureFilter",
    "SummarizeFilter",
    "StripMarkupFilter",
    "NormalizeFilter",
    "ChainFilter",
    # Certificates & Functorial Pattern Realization (Paper 7 / Monograph §3.6)
    "Certificate",
    "CertificateVerification",
    "certificate_to_dict",
    "certificate_from_dict",
    "register_verify_fn",
    "resolve_verify_fn",
    "verify_compiled",
    "SubstrateKind",
    "PatternSpec",
    "LaxityReport",
    "Realization",
    "LensProjection",
    "PolycomputingEntry",
    "PolycomputingFiber",
    "cffl_correlated_failure",
    "frechet_hoeffding_rho_bounds",
    "CognitiveLightCone",
    # Coalgebra (Paper §3.5)
    "Coalgebra",
    "StateMachine",
    "FunctionalCoalgebra",
    "ParallelCoalgebra",
    "SequentialCoalgebra",
    "TransitionRecord",
    "BisimulationResult",
    "check_bisimulation",
    # Optics (Paper §3.4)
    "Optic",
    "OpticError",
    "LensOptic",
    "PrismOptic",
    "TraversalOptic",
    "BudgetOptic",
    "ComposedOptic",
    # Analyzer (Paper §7)
    "Optimization",
    "dependency_graph",
    "find_independent_groups",
    "find_dead_wires",
    "critical_path",
    "total_cost",
    "suggest_optimizations",
    # Optimizer (Paper §7)
    "OptimizedDiagram",
    "OptimizationPass",
    "EliminateDeadWires",
    "ParallelGrouping",
    "CostOrderSchedule",
    "optimize",
]
