"""
Health monitoring for epistemic state via surface-novelty stagnation checks.

Provides :class:`StagnationMonitor` (canonical v0.40+ name) and its legacy
alias :class:`EpiplexityMonitor` (retained for backward compatibility).
"""

from .epiplexity import (
    DistanceProvider,
    EpiplexityMonitor,
    EpiplexityState,
    EpiplexityResult,
    StagnationMonitor,
    StagnationState,
    StagnationResult,
    HealthStatus,
    EmbeddingProvider,
    MockEmbeddingProvider,
)

__all__ = [
    "DistanceProvider",
    "StagnationMonitor",
    "StagnationState",
    "StagnationResult",
    "EpiplexityMonitor",
    "EpiplexityState",
    "EpiplexityResult",
    "HealthStatus",
    "EmbeddingProvider",
    "MockEmbeddingProvider",
]
