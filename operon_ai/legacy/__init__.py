"""Legacy and Deprecated Compatibility Shims (Operon v0.40).

Starting in v0.40, Operon's top-level namespace (``operon_ai``) is streamlined
to ~55 canonical symbols across five layers (``core``, ``memory``, ``motifs``,
``runtime``, ``adapters``).

Every previously top-level exported symbol—including deprecated cellular
organelle roleplay wrappers (``Ribosome``, ``Lysosome``, ``Telomere``,
``IntegratedCell``), renamed protocols (``DenatureFilter`` → ``BarrierFilter``,
``EpiplexityMonitor`` → ``StagnationMonitor``), and secondary/supporting types—
remains accessible both via ``operon_ai.<Name>`` (with a ``DeprecationWarning``)
and directly via ``operon_ai.legacy.<Name>``.
"""

from __future__ import annotations

import importlib
import warnings
from typing import Any

# Mapping: symbol_name -> (relative_module_path, attr_name, guidance_hint)
LEGACY_EXPORTS: dict[str, tuple[str, str, str]] = {
    # --- Forced organelle roleplay (scheduled for removal in v0.50) ---
    "Ribosome": (".organelles.ribosome", "Ribosome", "Use standard Python string/template formatting; Ribosome is deprecated."),
    "mRNA": (".organelles.ribosome", "mRNA", "Deprecated organelle wrapper (scheduled for removal in v0.50)."),
    "tRNA": (".organelles.ribosome", "tRNA", "Deprecated organelle wrapper (scheduled for removal in v0.50)."),
    "Protein": (".organelles.ribosome", "Protein", "Deprecated organelle wrapper (scheduled for removal in v0.50)."),
    "Codon": (".organelles.ribosome", "Codon", "Deprecated organelle wrapper (scheduled for removal in v0.50)."),
    "CodonType": (".organelles.ribosome", "CodonType", "Deprecated organelle wrapper (scheduled for removal in v0.50)."),
    "Lysosome": (".organelles.lysosome", "Lysosome", "Use standard error handling / Autophagy; Lysosome is deprecated."),
    "Waste": (".organelles.lysosome", "Waste", "Deprecated organelle wrapper (scheduled for removal in v0.50)."),
    "WasteType": (".organelles.lysosome", "WasteType", "Deprecated organelle wrapper (scheduled for removal in v0.50)."),
    "DigestResult": (".organelles.lysosome", "DigestResult", "Deprecated organelle wrapper (scheduled for removal in v0.50)."),
    "Telomere": (".state.telomere", "Telomere", "Use ATP_Store or explicit step limits; Telomere is deprecated."),
    "TelomereStatus": (".state.telomere", "TelomereStatus", "Deprecated lifecycle wrapper (scheduled for removal in v0.50)."),
    "LifecyclePhase": (".state.telomere", "LifecyclePhase", "Deprecated lifecycle wrapper (scheduled for removal in v0.50)."),
    "SenescenceReason": (".state.telomere", "SenescenceReason", "Deprecated lifecycle wrapper (scheduled for removal in v0.50)."),
    "IntegratedCell": (".cell", "IntegratedCell", "Use operon_ai.SkillOrganism / operon_ai.runtime instead."),
    "BioAgent": (".core.agent", "BioAgent", "Use operon_ai.SkillStage / operon_ai.Coalgebra instead."),

    # --- Renamed canonical protocols ---
    "DenatureFilter": (".core.denature", "DenatureFilter", "Renamed to operon_ai.BarrierFilter (matching Paper §5.3 species-barrier framing)."),
    "EpiplexityMonitor": (".health.epiplexity", "EpiplexityMonitor", "Renamed to operon_ai.StagnationMonitor (avoiding collision with Finzi et al. epiplexity)."),
    "EpiplexityState": (".health.epiplexity", "EpiplexityState", "Use operon_ai.motifs.StagnationState."),
    "EpiplexityResult": (".health.epiplexity", "EpiplexityResult", "Use operon_ai.motifs.StagnationResult."),

    # --- Overlapping / secondary memory & developmental layers ---
    "HistoneStore": (".state.histone", "HistoneStore", "Use operon_ai.BiTemporalMemory for durable auditable memory."),
    "MarkerType": (".state.histone", "MarkerType", "Import from operon_ai.state.histone or migrate to BiTemporalMemory."),
    "MarkerStrength": (".state.histone", "MarkerStrength", "Import from operon_ai.state.histone or migrate to BiTemporalMemory."),
    "EpigeneticMarker": (".state.histone", "EpigeneticMarker", "Import from operon_ai.state.histone or migrate to BiTemporalMemory."),
    "RetrievalResult": (".state.histone", "RetrievalResult", "Import from operon_ai.state.histone or migrate to BiTemporalMemory."),
    "MemoryTier": (".memory.episodic", "MemoryTier", "Import from operon_ai.memory or migrate to BiTemporalMemory."),
    "MemoryEntry": (".memory.episodic", "MemoryEntry", "Import from operon_ai.memory or migrate to BiTemporalMemory."),
    "EpisodicMemory": (".memory.episodic", "EpisodicMemory", "Import from operon_ai.memory or migrate to BiTemporalMemory."),
    "FactSnapshot": (".memory.bitemporal", "FactSnapshot", "Import from operon_ai.memory."),
    "CorrectionResult": (".memory.bitemporal", "CorrectionResult", "Import from operon_ai.memory."),
    "DevelopmentController": (".state.development", "DevelopmentController", "Import from operon_ai.state.development."),
    "DevelopmentConfig": (".state.development", "DevelopmentConfig", "Import from operon_ai.state.development."),
    "DevelopmentalStage": (".state.development", "DevelopmentalStage", "Import from operon_ai.state.development."),
    "DevelopmentStatus": (".state.development", "DevelopmentStatus", "Import from operon_ai.state.development."),
    "CriticalPeriod": (".state.development", "CriticalPeriod", "Import from operon_ai.state.development."),
    "StageTransition": (".state.development", "StageTransition", "Import from operon_ai.state.development."),

    # --- Duplicate / superseded topologies & filters ---
    "QuorumSensing": (".topology.quorum", "QuorumSensing", "Use operon_ai.QuorumSensingBio (auto-inducer decay + certificate)."),
    "EmergencyQuorum": (".topology.quorum", "EmergencyQuorum", "Use operon_ai.QuorumSensingBio."),
    "VotingStrategy": (".topology.quorum", "VotingStrategy", "Import from operon_ai.topology.quorum."),
    "VoteType": (".topology.quorum", "VoteType", "Import from operon_ai.topology.quorum."),
    "Vote": (".topology.quorum", "Vote", "Import from operon_ai.topology.quorum."),
    "QuorumResult": (".topology.quorum", "QuorumResult", "Import from operon_ai.topology.quorum."),
    "Membrane": (".organelles.membrane", "Membrane", "Use operon_ai.motifs.InnateImmunity or operon_ai.ImmuneSystem."),
    "ThreatLevel": (".organelles.membrane", "ThreatLevel", "Import from operon_ai.organelles.membrane or operon_ai.surveillance."),
    "ThreatSignature": (".organelles.membrane", "ThreatSignature", "Import from operon_ai.organelles.membrane."),
    "FilterResult": (".organelles.membrane", "FilterResult", "Import from operon_ai.organelles.membrane."),
    "Cascade": (".topology.cascade", "Cascade", "Import from operon_ai.topology.cascade or use operon_ai.skill_organism."),
    "AgentCascade": (".topology.cascade", "AgentCascade", "Import from operon_ai.topology.cascade or use operon_ai.skill_organism."),
    "MAPKCascade": (".topology.cascade", "MAPKCascade", "Import from operon_ai.topology.cascade."),
    "CascadeStage": (".topology.cascade", "CascadeStage", "Import from operon_ai.topology.cascade."),
    "CascadeResult": (".topology.cascade", "CascadeResult", "Import from operon_ai.topology.cascade."),
    "StageResult": (".topology.cascade", "StageResult", "Import from operon_ai.topology.cascade."),
    "StageStatus": (".topology.cascade", "StageStatus", "Import from operon_ai.topology.cascade."),
    "CascadeMode": (".topology.cascade", "CascadeMode", "Import from operon_ai.topology.cascade."),
    "Oscillator": (".topology.oscillator", "Oscillator", "Import from operon_ai.topology.oscillator."),
    "CircadianOscillator": (".topology.oscillator", "CircadianOscillator", "Import from operon_ai.topology.oscillator."),
    "HeartbeatOscillator": (".topology.oscillator", "HeartbeatOscillator", "Import from operon_ai.topology.oscillator."),
    "CellCycleOscillator": (".topology.oscillator", "CellCycleOscillator", "Import from operon_ai.topology.oscillator."),
    "OscillatorPhase": (".topology.oscillator", "OscillatorPhase", "Import from operon_ai.topology.oscillator."),
    "OscillatorState": (".topology.oscillator", "OscillatorState", "Import from operon_ai.topology.oscillator."),
    "OscillatorStatus": (".topology.oscillator", "OscillatorStatus", "Import from operon_ai.topology.oscillator."),
    "CycleResult": (".topology.oscillator", "CycleResult", "Import from operon_ai.topology.oscillator."),
    "WaveformType": (".topology.oscillator", "WaveformType", "Import from operon_ai.topology.oscillator."),

    # --- Secondary Core / Types (import from operon_ai.core) ---
    "Signal": (".core.types", "Signal", "Import from operon_ai.core."),
    "SignalType": (".core.types", "SignalType", "Import from operon_ai.core."),
    "SignalStrength": (".core.types", "SignalStrength", "Import from operon_ai.core."),
    "ActionProtein": (".core.types", "ActionProtein", "Import from operon_ai.core."),
    "ActionType": (".core.types", "ActionType", "Import from operon_ai.core."),
    "FoldedProtein": (".core.types", "FoldedProtein", "Import from operon_ai.core."),
    "CellState": (".core.types", "CellState", "Import from operon_ai.core."),
    "SummarizeFilter": (".core.denature", "SummarizeFilter", "Import from operon_ai.core."),
    "ParallelCoalgebra": (".core.coalgebra", "ParallelCoalgebra", "Import from operon_ai.core."),
    "SequentialCoalgebra": (".core.coalgebra", "SequentialCoalgebra", "Import from operon_ai.core."),
    "TransitionRecord": (".core.coalgebra", "TransitionRecord", "Import from operon_ai.core."),
    "BisimulationResult": (".core.coalgebra", "BisimulationResult", "Import from operon_ai.core."),
    "ObservationProfile": (".core.epistemic", "ObservationProfile", "Import from operon_ai.core.epistemic."),
    "EpistemicPartition": (".core.epistemic", "EpistemicPartition", "Import from operon_ai.core.epistemic."),
    "TopologyClassification": (".core.epistemic", "TopologyClassification", "Import from operon_ai.core.epistemic."),
    "TopologyRecommendation": (".core.epistemic", "TopologyRecommendation", "Import from operon_ai.core.epistemic."),
    "classify_topology": (".core.epistemic", "classify_topology", "Import from operon_ai.core.epistemic."),
    "TypedValue": (".core.wiring_runtime", "TypedValue", "Import from operon_ai.core.wiring_runtime."),
    "ModuleExecution": (".core.wiring_runtime", "ModuleExecution", "Import from operon_ai.core.wiring_runtime."),
    "ExecutionReport": (".core.wiring_runtime", "ExecutionReport", "Import from operon_ai.core.wiring_runtime."),

    # --- Secondary Motifs (import from operon_ai.motifs) ---
    "MetabolicState": (".state.metabolism", "MetabolicState", "Import from operon_ai.motifs."),
    "EnergyType": (".state.metabolism", "EnergyType", "Import from operon_ai.motifs."),
    "EnergyTransaction": (".state.metabolism", "EnergyTransaction", "Import from operon_ai.motifs."),
    "MetabolicAccessPolicy": (".state.metabolism", "MetabolicAccessPolicy", "Import from operon_ai.motifs."),
    "Gene": (".state.genome", "Gene", "Import from operon_ai.motifs."),
    "GeneType": (".state.genome", "GeneType", "Import from operon_ai.motifs."),
    "ExpressionLevel": (".state.genome", "ExpressionLevel", "Import from operon_ai.motifs."),
    "Mutation": (".state.genome", "Mutation", "Import from operon_ai.motifs."),
    "StateCheckpoint": (".state.dna_repair", "StateCheckpoint", "Import from operon_ai.motifs."),
    "CorruptionType": (".state.dna_repair", "CorruptionType", "Import from operon_ai.motifs."),
    "DamageSeverity": (".state.dna_repair", "DamageSeverity", "Import from operon_ai.motifs."),
    "DamageReport": (".state.dna_repair", "DamageReport", "Import from operon_ai.motifs."),
    "RepairStrategy": (".state.dna_repair", "RepairStrategy", "Import from operon_ai.motifs."),
    "CoherentFeedForwardLoop": (".topology.loops", "CoherentFeedForwardLoop", "Import from operon_ai.motifs or use operon_ai.reviewer_gate."),
    "NegativeFeedbackLoop": (".topology.loops", "NegativeFeedbackLoop", "Import from operon_ai.motifs."),
    "GateLogic": (".topology.loops", "GateLogic", "Import from operon_ai.motifs."),
    "CircuitState": (".topology.loops", "CircuitState", "Import from operon_ai.motifs."),
    "LoopResult": (".topology.loops", "LoopResult", "Import from operon_ai.motifs."),
    "FoldingStrategy": (".organelles.chaperone", "FoldingStrategy", "Import from operon_ai.motifs."),
    "FoldingAttempt": (".organelles.chaperone", "FoldingAttempt", "Import from operon_ai.motifs."),
    "EnhancedFoldedProtein": (".organelles.chaperone", "EnhancedFoldedProtein", "Import from operon_ai.motifs."),
    "HealingResult": (".healing.chaperone_loop", "HealingResult", "Import from operon_ai.motifs."),
    "HealingOutcome": (".healing.chaperone_loop", "HealingOutcome", "Import from operon_ai.motifs."),
    "RefoldingAttempt": (".healing.chaperone_loop", "RefoldingAttempt", "Import from operon_ai.motifs."),
    "Plasmid": (".organelles.plasmid", "Plasmid", "Import from operon_ai.motifs."),
    "PlasmidError": (".organelles.plasmid", "PlasmidError", "Import from operon_ai.motifs."),
    "AcquisitionResult": (".organelles.plasmid", "AcquisitionResult", "Import from operon_ai.motifs."),
    "InnateImmunity": (".surveillance.innate", "InnateImmunity", "Import from operon_ai.motifs."),
    "InnateCheckResult": (".surveillance.innate", "InnateCheckResult", "Import from operon_ai.motifs."),
    "TLRPattern": (".surveillance.innate", "TLRPattern", "Import from operon_ai.motifs."),
    "PAMPCategory": (".surveillance.innate", "PAMPCategory", "Import from operon_ai.motifs."),
    "InflammationLevel": (".surveillance.innate", "InflammationLevel", "Import from operon_ai.motifs."),
    "InflammationState": (".surveillance.innate", "InflammationState", "Import from operon_ai.motifs."),
    "InflammationResponse": (".surveillance.innate", "InflammationResponse", "Import from operon_ai.motifs."),
    "JSONValidator": (".surveillance.innate", "JSONValidator", "Import from operon_ai.surveillance."),
    "LengthValidator": (".surveillance.innate", "LengthValidator", "Import from operon_ai.surveillance."),
    "CharacterSetValidator": (".surveillance.innate", "CharacterSetValidator", "Import from operon_ai.surveillance."),
    "EmbeddingProvider": (".health.epiplexity", "EmbeddingProvider", "Import from operon_ai.motifs."),
    "MockEmbeddingProvider": (".health.epiplexity", "MockEmbeddingProvider", "Import from operon_ai.motifs."),
    "MorphogenType": (".coordination.morphogen", "MorphogenType", "Import from operon_ai.motifs."),
    "MorphogenValue": (".coordination.morphogen", "MorphogenValue", "Import from operon_ai.motifs."),
    "GradientUpdate": (".coordination.morphogen", "GradientUpdate", "Import from operon_ai.coordination."),
    "GradientOrchestrator": (".coordination.morphogen", "GradientOrchestrator", "Import from operon_ai.motifs."),
    "PhenotypeConfig": (".coordination.morphogen", "PhenotypeConfig", "Import from operon_ai.coordination."),
    "MorphogenSource": (".coordination.diffusion", "MorphogenSource", "Import from operon_ai.motifs."),
    "DiffusionParams": (".coordination.diffusion", "DiffusionParams", "Import from operon_ai.motifs."),
    "AutoinducerSignal": (".coordination.quorum_sensing", "AutoinducerSignal", "Import from operon_ai.motifs."),
    "SignalEnvironment": (".coordination.quorum_sensing", "SignalEnvironment", "Import from operon_ai.motifs."),
    "ExpressionProfile": (".multicell.cell_type", "ExpressionProfile", "Import from operon_ai.motifs."),
    "CellType": (".multicell.cell_type", "CellType", "Import from operon_ai.motifs."),
    "DifferentiatedCell": (".multicell.cell_type", "DifferentiatedCell", "Import from operon_ai.motifs."),
    "TissueError": (".multicell.tissue", "TissueError", "Import from operon_ai.motifs."),

    # --- Secondary Healing / Social / Experimental wrappers ---
    "RegenerativeSwarm": (".healing.regenerative_swarm", "RegenerativeSwarm", "Import from operon_ai.healing."),
    "SwarmResult": (".healing.regenerative_swarm", "SwarmResult", "Import from operon_ai.healing."),
    "SimpleWorker": (".healing.regenerative_swarm", "SimpleWorker", "Import from operon_ai.healing."),
    "WorkerMemory": (".healing.regenerative_swarm", "WorkerMemory", "Import from operon_ai.healing."),
    "WorkerStatus": (".healing.regenerative_swarm", "WorkerStatus", "Import from operon_ai.healing."),
    "AutophagyDaemon": (".healing.autophagy_daemon", "AutophagyDaemon", "Import from operon_ai.healing."),
    "PruneResult": (".healing.autophagy_daemon", "PruneResult", "Import from operon_ai.healing."),
    "ContextMetrics": (".healing.autophagy_daemon", "ContextMetrics", "Import from operon_ai.healing."),
    "ContextHealthStatus": (".healing.autophagy_daemon", "ContextHealthStatus", "Import from operon_ai.healing."),
    "SleepConsolidation": (".healing.consolidation", "SleepConsolidation", "Import from operon_ai.healing."),
    "ConsolidationResult": (".healing.consolidation", "ConsolidationResult", "Import from operon_ai.healing."),
    "CounterfactualResult": (".healing.consolidation", "CounterfactualResult", "Import from operon_ai.healing."),
    "counterfactual_replay": (".healing.consolidation", "counterfactual_replay", "Import from operon_ai.healing."),
    "SocialLearning": (".coordination.social_learning", "SocialLearning", "Import from operon_ai.coordination."),
    "PeerExchange": (".coordination.social_learning", "PeerExchange", "Import from operon_ai.coordination."),
    "TrustRegistry": (".coordination.social_learning", "TrustRegistry", "Import from operon_ai.coordination."),
    "AdoptionResult": (".coordination.social_learning", "AdoptionResult", "Import from operon_ai.coordination."),
    "AdoptionOutcome": (".coordination.social_learning", "AdoptionOutcome", "Import from operon_ai.coordination."),
    "ScaffoldingResult": (".coordination.social_learning", "ScaffoldingResult", "Import from operon_ai.coordination."),

    # --- Secondary Runtime / Providers / Patterns (import from operon_ai.runtime or operon_ai.patterns) ---
    "Mitochondria": (".organelles.mitochondria", "Mitochondria", "Import from operon_ai.runtime."),
    "MetabolicPathway": (".organelles.mitochondria", "MetabolicPathway", "Import from operon_ai.organelles.mitochondria."),
    "ATP": (".organelles.mitochondria", "ATP", "Import from operon_ai.organelles.mitochondria."),
    "MetabolicResult": (".organelles.mitochondria", "MetabolicResult", "Import from operon_ai.organelles.mitochondria."),
    "Tool": (".organelles.mitochondria", "Tool", "Import from operon_ai.runtime."),
    "SimpleTool": (".organelles.mitochondria", "SimpleTool", "Import from operon_ai.runtime."),
    "Transcription": (".organelles.nucleus", "Transcription", "Import from operon_ai.runtime."),
    "LLMResponse": (".providers.base", "LLMResponse", "Import from operon_ai.runtime or operon_ai.providers."),
    "ProviderConfig": (".providers.base", "ProviderConfig", "Import from operon_ai.runtime or operon_ai.providers."),
    "ToolSchema": (".providers.base", "ToolSchema", "Import from operon_ai.runtime or operon_ai.providers."),
    "ToolCall": (".providers.base", "ToolCall", "Import from operon_ai.runtime or operon_ai.providers."),
    "ToolResult": (".providers.base", "ToolResult", "Import from operon_ai.runtime or operon_ai.providers."),
    "OpenAICompatibleProvider": (".providers.openai_compatible_provider", "OpenAICompatibleProvider", "Import from operon_ai.runtime or operon_ai.providers."),
    "NucleusError": (".providers.base", "NucleusError", "Import from operon_ai.runtime or operon_ai.providers."),
    "ProviderUnavailableError": (".providers.base", "ProviderUnavailableError", "Import from operon_ai.runtime or operon_ai.providers."),
    "QuotaExhaustedError": (".providers.base", "QuotaExhaustedError", "Import from operon_ai.runtime or operon_ai.providers."),
    "TranscriptionFailedError": (".providers.base", "TranscriptionFailedError", "Import from operon_ai.runtime or operon_ai.providers."),
    "AdaptiveRunResult": (".patterns.adaptive", "AdaptiveRunResult", "Import from operon_ai.patterns."),
    "AdaptiveSkillOrganism": (".patterns.adaptive", "AdaptiveSkillOrganism", "Import from operon_ai.patterns or use operon_ai.SkillOrganism."),
    "adaptive_skill_organism": (".patterns.adaptive", "adaptive_skill_organism", "Import from operon_ai.patterns or use operon_ai.skill_organism."),
    "assemble_pattern": (".patterns.adaptive", "assemble_pattern", "Import from operon_ai.patterns."),
    "CognitiveMode": (".patterns.types", "CognitiveMode", "Import from operon_ai.patterns."),
    "resolve_cognitive_mode": (".patterns.types", "resolve_cognitive_mode", "Import from operon_ai.patterns."),
    "ExperienceRecord": (".patterns.watcher", "ExperienceRecord", "Import from operon_ai.patterns."),
    "InterventionKind": (".patterns.types", "InterventionKind", "Import from operon_ai.runtime."),
    "SignalCategory": (".patterns.watcher", "SignalCategory", "Import from operon_ai.runtime."),
    "PatternLibrary": (".patterns.repository", "PatternLibrary", "Import from operon_ai.patterns."),
    "PatternRunRecord": (".patterns.repository", "PatternRunRecord", "Import from operon_ai.patterns."),
    "PatternTemplate": (".patterns.repository", "PatternTemplate", "Import from operon_ai.patterns."),
    "TaskFingerprint": (".patterns.repository", "TaskFingerprint", "Import from operon_ai.patterns."),
    "ReviewerGateConfig": (".patterns.types", "ReviewerGateConfig", "Import from operon_ai.runtime."),
    "ReviewerGateResult": (".patterns.types", "ReviewerGateResult", "Import from operon_ai.runtime."),
    "SkillRunResult": (".patterns.types", "SkillRunResult", "Import from operon_ai.runtime."),
    "SkillRuntimeComponent": (".patterns.types", "SkillRuntimeComponent", "Import from operon_ai.runtime."),
    "SkillStageResult": (".patterns.types", "SkillStageResult", "Import from operon_ai.runtime."),
    "SubstrateView": (".patterns.types", "SubstrateView", "Import from operon_ai.runtime."),
    "SpecialistSwarmConfig": (".patterns.types", "SpecialistSwarmConfig", "Import from operon_ai.runtime."),
    "SpecialistSwarmResult": (".patterns.types", "SpecialistSwarmResult", "Import from operon_ai.runtime."),
    "TelemetryEvent": (".patterns.types", "TelemetryEvent", "Import from operon_ai.runtime."),
    "TopologyAdvice": (".patterns.types", "TopologyAdvice", "Import from operon_ai.runtime."),
    "WatcherConfig": (".patterns.watcher", "WatcherConfig", "Import from operon_ai.runtime."),
    "WatcherIntervention": (".patterns.types", "WatcherIntervention", "Import from operon_ai.runtime."),
    "WatcherSignal": (".patterns.watcher", "WatcherSignal", "Import from operon_ai.runtime."),
    "CLIResult": (".patterns.cli", "CLIResult", "Import from operon_ai.patterns."),
    "cli_handler": (".patterns.cli", "cli_handler", "Import from operon_ai.patterns."),
    "cli_organism": (".patterns.cli", "cli_organism", "Import from operon_ai.patterns."),
    "ManagedOrganism": (".patterns.managed", "ManagedOrganism", "Import from operon_ai.patterns or use operon_ai.SkillOrganism."),
    "ManagedRunResult": (".patterns.managed", "ManagedRunResult", "Import from operon_ai.patterns."),
    "managed_organism": (".patterns.managed", "managed_organism", "Import from operon_ai.patterns or use operon_ai.skill_organism."),
    "consolidate": (".patterns.managed", "consolidate", "Import from operon_ai.patterns."),
}


def resolve_legacy(name: str, *, warn: bool = True, stacklevel: int = 3) -> Any:
    """Resolve a deprecated top-level export by name, optionally emitting DeprecationWarning."""
    entry = LEGACY_EXPORTS.get(name)
    if entry is None:
        raise AttributeError(f"module 'operon_ai' has no attribute {name!r}")
    rel_module, attr_name, hint = entry
    if warn:
        warnings.warn(
            f"Importing {name!r} from top-level 'operon_ai' is deprecated in v0.40 "
            f"and will be removed from top-level exports in v0.50. {hint}",
            DeprecationWarning,
            stacklevel=stacklevel,
        )
    module = importlib.import_module(rel_module, package="operon_ai")
    return getattr(module, attr_name)


def __getattr__(name: str) -> Any:
    if name in LEGACY_EXPORTS:
        # Direct import from operon_ai.legacy does not spam warnings;
        # top-level operon_ai.__getattr__ emits the DeprecationWarning.
        return resolve_legacy(name, warn=False)
    raise AttributeError(f"module 'operon_ai.legacy' has no attribute {name!r}")


__all__ = sorted(LEGACY_EXPORTS.keys())
