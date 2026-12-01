"""Tier-2 / Exploratory Framework Adapters (Swarms, DeerFlow, Ralph, Scion, AnimaWorks, A-Evolve, GEPA).

Separated from :mod:`operon_ai.adapters` so the primary portability surface stays
focused on the core :class:`~operon_ai.adapters.ExternalTopology` IR,
:class:`~operon_ai.adapters.CompilerFunctor`, LangGraph, and A2A/provenance
certificate contracts.
"""

from ..convergence.aevolve_adapter import (
    aevolve_skills_to_stages,
    aevolve_to_template,
    parse_aevolve_workspace,
)
from ..convergence.aevolve_skills import (
    import_aevolve_skills,
    seed_library_from_aevolve,
)
from ..convergence.animaworks_adapter import (
    animaworks_roles_to_stages,
    animaworks_to_template,
    parse_animaworks_org,
)
from ..convergence.async_thinking import (
    AsyncOrganizer,
    AsyncThinkResult,
    async_stage_handler,
)
from ..convergence.catalog import (
    get_atomic_skill_patterns,
    get_builtin_swarms_patterns,
    seed_library_from_acg_survey,
    seed_library_from_atomic_skills,
    seed_library_from_deerflow,
    seed_library_from_ralph,
    seed_library_from_swarms,
)
from ..convergence.categorical import (
    deerflow_functor,
    ralph_functor,
    scion_functor,
    swarms_functor,
)
from ..convergence.codesign import (
    DesignProblem,
    compose_parallel,
    compose_series,
    feasibility_check,
    feedback_fixed_point,
)
from ..convergence.deerflow_adapter import (
    deerflow_skills_to_stages,
    deerflow_to_template,
    parse_deerflow_session,
)
from ..convergence.deerflow_compiler import (
    deerflow_to_topology,
    managed_to_deerflow,
    organism_to_deerflow,
)
from ..convergence.deerflow_executor import (
    HAS_DEERFLOW,
    DeerFlowExecutionConfig,
    DeerFlowResult,
    execute_deerflow,
)
from ..convergence.deerflow_skills import (
    extract_workflow_steps,
    parse_skill_frontmatter,
    skill_to_template,
    template_to_skill,
)
from ..convergence.distributed_watcher import (
    DistributedWatcher,
    HttpTransport,
    InMemoryTransport,
)
from ..convergence.gepa_adapter import (
    EvaluationBatch,
    OperonCertificateAdapter,
    default_obligation_formatter,
)
from ..convergence.hybrid_assembly import (
    default_template_generator,
    hybrid_skill_organism,
)
from ..convergence.memory_bridge import (
    bridge_animaworks_memory,
    bridge_deerflow_memory,
)
from ..convergence.prompt_optimization import (
    EvolutionaryOptimizer,
    NoOpOptimizer,
    PromptOptimizer,
    attach_optimizer,
)
from ..convergence.ralph_adapter import (
    parse_ralph_config,
    ralph_hats_to_stages,
    ralph_to_template,
)
from ..convergence.ralph_compiler import managed_to_ralph, organism_to_ralph
from ..convergence.scion_adapter import (
    parse_scion_grove,
    scion_agents_to_stages,
    scion_to_template,
)
from ..convergence.scion_compiler import managed_to_scion, organism_to_scion
from ..convergence.swarms_adapter import parse_swarm_topology, swarm_to_template
from ..convergence.swarms_compiler import (
    managed_to_swarms,
    organism_to_swarms,
    swarms_to_topology,
)
from ..convergence.workflow_generation import (
    HeuristicGenerator,
    ReasoningGenerator,
    WorkflowGenerator,
    generate_and_register,
)

__all__ = [
    "parse_swarm_topology",
    "swarm_to_template",
    "parse_animaworks_org",
    "animaworks_roles_to_stages",
    "animaworks_to_template",
    "parse_deerflow_session",
    "deerflow_skills_to_stages",
    "deerflow_to_template",
    "parse_ralph_config",
    "ralph_hats_to_stages",
    "ralph_to_template",
    "parse_aevolve_workspace",
    "aevolve_skills_to_stages",
    "aevolve_to_template",
    "parse_scion_grove",
    "scion_agents_to_stages",
    "scion_to_template",
    "seed_library_from_swarms",
    "seed_library_from_deerflow",
    "seed_library_from_ralph",
    "seed_library_from_acg_survey",
    "get_builtin_swarms_patterns",
    "seed_library_from_atomic_skills",
    "get_atomic_skill_patterns",
    "import_aevolve_skills",
    "seed_library_from_aevolve",
    "skill_to_template",
    "template_to_skill",
    "parse_skill_frontmatter",
    "extract_workflow_steps",
    "hybrid_skill_organism",
    "default_template_generator",
    "AsyncOrganizer",
    "AsyncThinkResult",
    "async_stage_handler",
    "DesignProblem",
    "compose_series",
    "compose_parallel",
    "feedback_fixed_point",
    "feasibility_check",
    "bridge_animaworks_memory",
    "bridge_deerflow_memory",
    "organism_to_swarms",
    "managed_to_swarms",
    "organism_to_deerflow",
    "managed_to_deerflow",
    "organism_to_ralph",
    "managed_to_ralph",
    "organism_to_scion",
    "managed_to_scion",
    "deerflow_to_topology",
    "swarms_to_topology",
    "DeerFlowExecutionConfig",
    "DeerFlowResult",
    "HAS_DEERFLOW",
    "execute_deerflow",
    "DistributedWatcher",
    "InMemoryTransport",
    "HttpTransport",
    "swarms_functor",
    "deerflow_functor",
    "ralph_functor",
    "scion_functor",
    "PromptOptimizer",
    "EvolutionaryOptimizer",
    "NoOpOptimizer",
    "attach_optimizer",
    "WorkflowGenerator",
    "ReasoningGenerator",
    "HeuristicGenerator",
    "generate_and_register",
    "OperonCertificateAdapter",
    "EvaluationBatch",
    "default_obligation_formatter",
]
