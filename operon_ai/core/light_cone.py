"""Cognitive Light Cones: Bi-Temporal Epistemic Horizons Over Wiring Diagrams.

Formalizes Michael Levin's *cognitive light cone* (TAME 2022; *Ingressing Minds*
2026) inside Operon's typed wiring and bi-temporal memory formalism (Paper 7
Definition 3 & Proposition 1; Monograph Definition 6):

An agent's cognitive light cone combines:
1. **Spatial / topological reach** — the optic-filtered observation profile
   :class:`ObservationProfile` induced by incoming wires in a :class:`WiringDiagram`.
2. **Temporal reach** — valid-time window ``[valid_from, valid_to)`` and
   record-time horizon ``record_horizon`` over a :class:`BiTemporalMemory`.
3. **Capability ceiling** — optional capability set bounded under tissue
   coarse-graining (:meth:`CognitiveLightCone.coarse_grain`).
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from typing import TYPE_CHECKING, Any

from .epistemic import ObservationProfile, observation_profiles
from .types import Capability
from .wagent import WiringDiagram

if TYPE_CHECKING:
    from ..memory.bitemporal import BiTemporalFact, BiTemporalMemory


def _intervals_overlap(
    a_start: datetime | None,
    a_end: datetime | None,
    b_start: datetime | None,
    b_end: datetime | None,
) -> bool:
    """Return True iff half-open intervals ``[a_start, a_end)`` and ``[b_start, b_end)`` overlap.

    ``None`` denotes an unbounded endpoint (-inf for start, +inf for end).
    """
    if a_end is not None and b_start is not None and a_end <= b_start:
        return False
    if b_end is not None and a_start is not None and b_end <= a_start:
        return False
    return True


@dataclass(frozen=True)
class CognitiveLightCone:
    """Spatiotemporal epistemic horizon ``LC_i(V_i, t_r)`` of an agent or tissue.

    Unifies topological observation reach (:class:`ObservationProfile`) with
    bi-temporal validity and record horizons over :class:`BiTemporalMemory`.
    """

    agent_id: str
    observation_profile: ObservationProfile
    valid_from: datetime | None = None
    valid_to: datetime | None = None
    record_horizon: datetime | None = None
    allowed_capabilities: frozenset[Capability] | None = None

    @classmethod
    def from_diagram(
        cls,
        diagram: WiringDiagram,
        module_name: str,
        *,
        valid_from: datetime | None = None,
        valid_to: datetime | None = None,
        record_horizon: datetime | None = None,
        allowed_capabilities: frozenset[Capability] | None = None,
    ) -> "CognitiveLightCone":
        """Derive a module's cognitive light cone directly from a :class:`WiringDiagram`."""
        profiles = observation_profiles(diagram)
        if module_name not in profiles:
            raise KeyError(f"Unknown module {module_name!r} in wiring diagram")
        caps = allowed_capabilities
        if caps is None and module_name in diagram.modules:
            mod_caps = diagram.modules[module_name].capabilities
            if mod_caps:
                caps = frozenset(mod_caps)
        return cls(
            agent_id=module_name,
            observation_profile=profiles[module_name],
            valid_from=valid_from,
            valid_to=valid_to,
            record_horizon=record_horizon,
            allowed_capabilities=caps,
        )

    @property
    def spatial_width(self) -> int:
        """Number of transitively observable upstream modules."""
        return self.observation_profile.observation_width

    @property
    def observable_modules(self) -> frozenset[str]:
        """All modules inside this cone (transitive upstream sources plus self)."""
        return self.observation_profile.transitive_sources | frozenset({self.agent_id})

    def contains_fact(self, fact: "BiTemporalFact") -> bool:
        """Return True iff *fact* lies inside this cone's ``(V_i, t_r)`` horizon.

        Checks:
        1. Record-time horizon: if ``record_horizon`` is set, the fact must have
           been recorded at or before ``record_horizon`` and still active on the
           record axis at ``record_horizon`` (not yet superseded at ``t_r``).
        2. Valid-time window: the fact's valid interval ``[fact.valid_from, fact.valid_to)``
           must overlap the cone's valid window ``[valid_from, valid_to)``.
        """
        if self.record_horizon is not None:
            if fact.recorded_from > self.record_horizon:
                return False
            if fact.recorded_to is not None and fact.recorded_to <= self.record_horizon:
                return False
        return _intervals_overlap(
            self.valid_from,
            self.valid_to,
            fact.valid_from,
            fact.valid_to,
        )

    def filter_memory(
        self,
        memory: "BiTemporalMemory",
        *,
        subject: str | None = None,
        predicate: str | None = None,
    ) -> tuple["BiTemporalFact", ...]:
        """Return all facts in *memory* visible inside this cognitive light cone."""
        # Collect candidate facts without mutating memory.
        if subject is not None:
            candidates = memory.history(subject)
        else:
            candidates = memory._facts
        visible = []
        for fact in candidates:
            if predicate is not None and fact.predicate != predicate:
                continue
            if self.contains_fact(fact):
                visible.append(fact)
        return tuple(visible)

    def compose_parallel(
        self,
        other: "CognitiveLightCone",
        *,
        group_id: str | None = None,
    ) -> "CognitiveLightCone":
        """Compute the pooled distributed light cone under parallel composition (``⊗``).

        Pooled reach unions observable modules and spans the convex hull of valid
        windows, intersected on the record-time horizon (common knowledge cutoff)
        and unioned on capabilities.
        """
        name = group_id or f"{self.agent_id}⊗{other.agent_id}"
        combined_profile = ObservationProfile(
            module_name=name,
            direct_sources=self.observation_profile.direct_sources
            | other.observation_profile.direct_sources,
            transitive_sources=self.observation_profile.transitive_sources
            | other.observation_profile.transitive_sources,
            input_wires=self.observation_profile.input_wires
            + other.observation_profile.input_wires,
            has_optic_filter=(
                self.observation_profile.has_optic_filter
                or other.observation_profile.has_optic_filter
            ),
            has_denature_filter=(
                self.observation_profile.has_denature_filter
                or other.observation_profile.has_denature_filter
            ),
        )
        # Convex hull on valid window (unbounded if either is unbounded)
        v_from = (
            None
            if (self.valid_from is None or other.valid_from is None)
            else min(self.valid_from, other.valid_from)
        )
        v_to = (
            None
            if (self.valid_to is None or other.valid_to is None)
            else max(self.valid_to, other.valid_to)
        )
        # Conservative shared record horizon (min of defined horizons)
        if self.record_horizon is None:
            r_horizon = other.record_horizon
        elif other.record_horizon is None:
            r_horizon = self.record_horizon
        else:
            r_horizon = min(self.record_horizon, other.record_horizon)

        if self.allowed_capabilities is None and other.allowed_capabilities is None:
            caps = None
        else:
            caps = (self.allowed_capabilities or frozenset()) | (
                other.allowed_capabilities or frozenset()
            )

        return CognitiveLightCone(
            agent_id=name,
            observation_profile=combined_profile,
            valid_from=v_from,
            valid_to=v_to,
            record_horizon=r_horizon,
            allowed_capabilities=caps,
        )

    def coarse_grain(
        self,
        boundary_name: str,
        boundary: Any,
    ) -> "CognitiveLightCone":
        """Project this internal cone through a tissue/subsystem boundary.

        Accepts a :class:`TissueBoundary` (or any duck-typed object exposing
        ``allowed_capabilities`` and ``inputs``). Internal micro-sources are
        collapsed behind the macro boundary port set, and capabilities are
        capped at ``boundary.allowed_capabilities`` (Paper 7 Proposition 1(4)).
        """
        boundary_caps = frozenset(getattr(boundary, "allowed_capabilities", ()))
        if self.allowed_capabilities is not None:
            capped_caps = self.allowed_capabilities & boundary_caps
        else:
            capped_caps = boundary_caps

        boundary_inputs = frozenset(getattr(boundary, "inputs", {}).keys())
        macro_profile = ObservationProfile(
            module_name=boundary_name,
            direct_sources=boundary_inputs,
            transitive_sources=boundary_inputs,
            input_wires=(),
            has_optic_filter=self.observation_profile.has_optic_filter,
            has_denature_filter=self.observation_profile.has_denature_filter,
        )
        return CognitiveLightCone(
            agent_id=boundary_name,
            observation_profile=macro_profile,
            valid_from=self.valid_from,
            valid_to=self.valid_to,
            record_horizon=self.record_horizon,
            allowed_capabilities=capped_caps,
        )
