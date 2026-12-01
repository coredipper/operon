"""Composable Agent Runtime and Model/Tool Providers.

Consolidates Operon's single canonical execution runtime (:class:`SkillOrganism`,
:class:`SkillStage`, :func:`skill_organism`), high-level coordination factories
(:func:`reviewer_gate`, :func:`specialist_swarm`, :func:`advise_topology`),
harness runtime components (:class:`WatcherComponent`, :class:`VerifierComponent`,
:class:`CertificateGateComponent`, :class:`TelemetryProbe`), and neural/symbolic
provider interfaces (:class:`Nucleus`, :class:`Mitochondria`, LLM providers).
"""

from ..organelles.mitochondria import Mitochondria, SimpleTool, Tool
from ..organelles.nucleus import Nucleus, Transcription
from ..patterns.advisor import advise_topology
from ..patterns.certificate_gate import CertificateGateComponent
from ..patterns.organism import SkillOrganism, TelemetryProbe, skill_organism
from ..patterns.review import ReviewerGate, reviewer_gate
from ..patterns.swarm import SpecialistSwarm, specialist_swarm
from ..patterns.types import (
    InterventionKind,
    ReviewerGateConfig,
    ReviewerGateResult,
    SkillRunResult,
    SkillRuntimeComponent,
    SkillStage,
    SkillStageResult,
    SpecialistSwarmConfig,
    SpecialistSwarmResult,
    SubstrateView,
    TelemetryEvent,
    TopologyAdvice,
    WatcherIntervention,
)
from ..patterns.verifier import VerifierComponent, VerifierConfig
from ..patterns.watcher import (
    SignalCategory,
    WatcherComponent,
    WatcherConfig,
    WatcherSignal,
)
from ..providers import (
    AnthropicProvider,
    GeminiProvider,
    LLMProvider,
    LLMResponse,
    MockProvider,
    NucleusError,
    OpenAICompatibleProvider,
    OpenAIProvider,
    ProviderConfig,
    ProviderUnavailableError,
    QuotaExhaustedError,
    ToolCall,
    ToolResult,
    ToolSchema,
    TranscriptionFailedError,
)

__all__ = [
    # Runtime & factories
    "SkillOrganism",
    "SkillStage",
    "SkillStageResult",
    "SkillRunResult",
    "SkillRuntimeComponent",
    "SubstrateView",
    "skill_organism",
    "ReviewerGate",
    "ReviewerGateConfig",
    "ReviewerGateResult",
    "reviewer_gate",
    "SpecialistSwarm",
    "SpecialistSwarmConfig",
    "SpecialistSwarmResult",
    "specialist_swarm",
    "advise_topology",
    "TopologyAdvice",
    # Harness components
    "WatcherComponent",
    "WatcherConfig",
    "WatcherIntervention",
    "WatcherSignal",
    "SignalCategory",
    "InterventionKind",
    "VerifierComponent",
    "VerifierConfig",
    "CertificateGateComponent",
    "TelemetryProbe",
    "TelemetryEvent",
    # Model & tool slots
    "Nucleus",
    "Transcription",
    "Mitochondria",
    "Tool",
    "SimpleTool",
    # LLM providers
    "LLMProvider",
    "LLMResponse",
    "ProviderConfig",
    "ToolSchema",
    "ToolCall",
    "ToolResult",
    "MockProvider",
    "OpenAIProvider",
    "OpenAICompatibleProvider",
    "AnthropicProvider",
    "GeminiProvider",
    "NucleusError",
    "ProviderUnavailableError",
    "QuotaExhaustedError",
    "TranscriptionFailedError",
]
