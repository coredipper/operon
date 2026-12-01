"""Functorial Pattern Space, Realization ("Pointers"), and Polycomputing Fibers.

Implements the category-theoretic formalization of Levin's *Ingressing Minds*
(Philosophies 11(5):161, 2026) developed in Paper 7 and Monograph §3.6:

- :class:`PatternSpec`: An abstract pattern specification ``(D, A, K)`` in
  Pattern Space — a typed :class:`WiringDiagram` paired with structural axioms
  and mechanically replayable :class:`Certificate` obligations.
- :class:`Realization`: A concrete embodiment ("pointer" / lax monoidal
  realization functor ``Φ: D → S``) on a ``natural``, ``synthetic``, or
  ``hybrid`` substrate, binding abstract slots to concrete implementations.
- :class:`LaxityReport`: Distinguishes *strict ingression* (all certificates
  replay and zero laxator defects — Levin's structural "free lunch") from *lax
  realization* (quantified degradation via explicit laxator metrics such as
  CFFL error correlation ``ρ`` or sequential handoff loss ``ΔI``).
- :class:`PolycomputingFiber`: Multiple pattern realizations sharing a single
  physical/computational substrate carrier through distinct lenses, with
  non-interference verification via lens put-get commutativity.

Example::

    from operon_ai import (
        PatternSpec, Realization, WiringDiagram, ModuleSpec,
        PortType, DataType, ATP_Store,
    )

    d = WiringDiagram()
    d.add_module(ModuleSpec("worker", outputs={"out": PortType(DataType.TEXT)}))
    d.add_module(ModuleSpec("reviewer", inputs={"in": PortType(DataType.TEXT)}))
    d.connect("worker", "out", "reviewer", "in")

    pattern = PatternSpec(
        name="conjunctive_review",
        diagram=d,
        obligations=("priority_gating",),
        axioms=("independent_verifier",),
    )
    budget = ATP_Store(budget=100, silent=True)
    realization = Realization(
        pattern=pattern,
        substrate_kind="hybrid",
        bindings={"worker": "llm:fast", "reviewer": "symbolic:check"},
        certificates=(budget.certify(),),
    )
    report = realization.verify_ingression()
    assert report.strict and report.all_certificates_hold
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any, Callable, Literal, Mapping, Sequence

from .certificate import Certificate, CertificateVerification
from .wagent import WiringDiagram

SubstrateKind = Literal["natural", "synthetic", "hybrid"]


# ---------------------------------------------------------------------------
# Quantitative Laxator Math (Paper 7 Theorem 2 / Monograph Theorem 2)
# ---------------------------------------------------------------------------


def frechet_hoeffding_rho_bounds(p: float, q: float) -> tuple[float, float]:
    """Return admissible Fréchet-Hoeffding bounds ``[rho_min, rho_max]``
    for the phi correlation between Bernoulli(p) and Bernoulli(q).

    Raises :class:`ValueError` unless ``0 < p < 1`` and ``0 < q < 1``.
    """
    if not (0.0 < p < 1.0 and 0.0 < q < 1.0):
        raise ValueError(f"p and q must lie in (0, 1); got p={p}, q={q}")
    denom = math.sqrt(p * (1.0 - p) * q * (1.0 - q))
    rho_min = (max(0.0, p + q - 1.0) - p * q) / denom
    rho_max = (min(p, q) - p * q) / denom
    return (rho_min, rho_max)


def cffl_correlated_failure(p: float, q: float, rho: float = 0.0) -> float:
    """Compute exact CFFL conjunctive failure probability under correlation ``ρ``.

    ``P(E_gen ∧ M_ver) = p*q + ρ * sqrt(p(1-p)q(1-q))``

    When ``ρ = 0`` (strict realization), recovers the multiplicative free lunch
    ``p * q``. As ``ρ`` approaches its Fréchet-Hoeffding upper bound, failure
    degrades toward ``min(p, q)``.
    """
    if not (0.0 <= p <= 1.0 and 0.0 <= q <= 1.0):
        raise ValueError(f"Probabilities must lie in [0, 1]; got p={p}, q={q}")
    if p in (0.0, 1.0) or q in (0.0, 1.0):
        return p * q
    rho_min, rho_max = frechet_hoeffding_rho_bounds(p, q)
    if rho < rho_min - 1e-12 or rho > rho_max + 1e-12:
        raise ValueError(
            f"Correlation rho={rho} outside Fréchet-Hoeffding bounds "
            f"[{rho_min:.6f}, {rho_max:.6f}] for p={p}, q={q}"
        )
    clamped_rho = max(rho_min, min(rho_max, rho))
    return p * q + clamped_rho * math.sqrt(p * (1.0 - p) * q * (1.0 - q))


# ---------------------------------------------------------------------------
# Pattern Space & Realization Functor ("Pointer")
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class PatternSpec:
    """An abstract structural pattern ``(D, A, K)`` in Pattern Space.

    Attributes:
        name: Human-readable pattern identifier.
        diagram: Typed :class:`WiringDiagram` defining interface slots and wires.
        obligations: Registered :class:`Certificate` theorem names required for
            strict ingression of this pattern.
        axioms: Declarative structural assumptions (e.g., ``"disjoint_state"``,
            ``"independent_verifier"``).
    """

    name: str
    diagram: WiringDiagram
    obligations: tuple[str, ...] = ()
    axioms: tuple[str, ...] = ()

    @property
    def required_slots(self) -> frozenset[str]:
        """Module names in the wiring diagram that a realization must bind."""
        return frozenset(self.diagram.modules.keys())


@dataclass(frozen=True)
class LaxityReport:
    """Outcome of verifying whether an embodiment realizes a pattern strictly or laxly.

    Strict ingression holds iff:
    1. Every module slot in ``pattern.diagram`` is bound,
    2. Every declared obligation theorem is covered by a supplied certificate,
    3. Every replayed certificate verification holds, and
    4. All reported laxator defects are zero (within numerical tolerance).
    """

    pattern_name: str
    substrate_kind: SubstrateKind
    strict: bool
    all_certificates_hold: bool
    missing_obligations: tuple[str, ...]
    unbound_slots: tuple[str, ...]
    verifications: tuple[CertificateVerification, ...]
    lax_defects: Mapping[str, float]

    def effective_cffl_failure(self, p: float, q: float | None = None) -> float:
        """Evaluate Theorem 2 CFFL failure bound using ``verifier_correlation_rho``."""
        miss_prob = p if q is None else q
        rho = float(self.lax_defects.get("verifier_correlation_rho", 0.0))
        return cffl_correlated_failure(p, miss_prob, rho)


@dataclass(frozen=True)
class Realization:
    """Concrete embodiment ("pointer") realizing a :class:`PatternSpec` on a substrate.

    Represents a lax monoidal realization functor ``Φ: D → S`` across natural
    (``"natural"``), synthetic (``"synthetic"``), or hybrid (``"hybrid"``)
    substrates, carrying replayable :class:`Certificate` witnesses.
    """

    pattern: PatternSpec
    substrate_kind: SubstrateKind
    bindings: Mapping[str, Any]
    certificates: tuple[Certificate, ...] = ()

    def __init__(
        self,
        pattern: PatternSpec,
        substrate_kind: SubstrateKind,
        bindings: Mapping[str, Any],
        certificates: Sequence[Certificate] = (),
    ) -> None:
        if substrate_kind not in ("natural", "synthetic", "hybrid"):
            raise ValueError(
                f"substrate_kind must be 'natural', 'synthetic', or 'hybrid'; got {substrate_kind!r}"
            )
        object.__setattr__(self, "pattern", pattern)
        object.__setattr__(self, "substrate_kind", substrate_kind)
        object.__setattr__(self, "bindings", MappingProxyType(dict(bindings)))
        object.__setattr__(self, "certificates", tuple(certificates))

    def verify_ingression(
        self,
        lax_defects: Mapping[str, float] | None = None,
        *,
        tolerance: float = 1e-12,
    ) -> LaxityReport:
        """Replay all attached certificates and classify strict vs. lax ingression."""
        defects = MappingProxyType(
            {k: float(v) for k, v in (lax_defects or {}).items()}
        )
        verifications = tuple(cert.verify() for cert in self.certificates)
        all_hold = all(v.holds for v in verifications)

        covered_theorems = {cert.theorem for cert in self.certificates}
        missing = tuple(
            obl for obl in self.pattern.obligations if obl not in covered_theorems
        )
        unbound = tuple(sorted(self.pattern.required_slots - set(self.bindings.keys())))
        has_nonzero_defect = any(abs(v) > tolerance for v in defects.values())

        strict = (
            all_hold
            and not missing
            and not unbound
            and not has_nonzero_defect
        )
        return LaxityReport(
            pattern_name=self.pattern.name,
            substrate_kind=self.substrate_kind,
            strict=strict,
            all_certificates_hold=all_hold,
            missing_obligations=missing,
            unbound_slots=unbound,
            verifications=verifications,
            lax_defects=defects,
        )

    def compose_compiler(
        self,
        target_substrate: SubstrateKind,
        transformed_bindings: Mapping[str, Any],
        compiled_certificates: Sequence[Certificate] | None = None,
    ) -> "Realization":
        """Compose this realization with a compiler functor ``F: S → S'``.

        By Theorem 1 (strict functorial portability), if ``compiled_certificates``
        is omitted, the source certificates transfer directly by replay.
        """
        certs = (
            tuple(compiled_certificates)
            if compiled_certificates is not None
            else self.certificates
        )
        return Realization(
            pattern=self.pattern,
            substrate_kind=target_substrate,
            bindings=transformed_bindings,
            certificates=certs,
        )


# ---------------------------------------------------------------------------
# Polycomputing Fiber (Paper 7 Definition 4 & Proposition 2)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class LensProjection:
    """A read/write lens ``(get, put)`` selecting one pattern's view of a shared substrate."""

    name: str
    get: Callable[[Any], Any]
    put: Callable[[Any, Any], Any]


@dataclass(frozen=True)
class PolycomputingEntry:
    """One element ``(P_α, Φ_α, ℓ_α)`` of a substrate's polycomputing fiber."""

    realization: Realization
    lens: LensProjection


@dataclass(frozen=True)
class PolycomputingFiber:
    """Collection of distinct pattern realizations sharing one substrate carrier ``X``.

    Formalizes Bongard & Levin's *polycomputing* (2023) as a fiber of
    realizations over a shared substrate, with pairwise non-interference
    verified via lens put-get commutativity (Paper 7 Proposition 2).
    """

    carrier: Any
    entries: tuple[PolycomputingEntry, ...] = field(default_factory=tuple)

    def with_realization(
        self,
        realization: Realization,
        lens: LensProjection,
    ) -> "PolycomputingFiber":
        """Return a new fiber with an additional pattern realization attached."""
        return PolycomputingFiber(
            carrier=self.carrier,
            entries=self.entries + (PolycomputingEntry(realization=realization, lens=lens),),
        )

    def verify_all(
        self,
        lax_defects_by_pattern: Mapping[str, Mapping[str, float]] | None = None,
    ) -> dict[str, LaxityReport]:
        """Verify ingression for every pattern realized in the fiber."""
        defect_map = lax_defects_by_pattern or {}
        return {
            entry.realization.pattern.name: entry.realization.verify_ingression(
                defect_map.get(entry.realization.pattern.name)
            )
            for entry in self.entries
        }

    def check_non_interference(
        self,
        state: Any,
        sample_updates: Mapping[str, Any],
    ) -> tuple[bool, tuple[tuple[str, str], ...]]:
        """Check Proposition 2 put-get commutativity across all lens pairs.

        For every ordered pair ``(i, j)`` with ``i != j`` where a sample update
        ``v_j`` is provided for lens ``j``, checks:
        ``get_i(put_j(state, v_j)) == get_i(state)``.

        Returns ``(all_non_interfering, interfering_pairs)``.
        """
        interfering: list[tuple[str, str]] = []
        for i_entry in self.entries:
            base_view = i_entry.lens.get(state)
            for j_entry in self.entries:
                if i_entry.lens.name == j_entry.lens.name:
                    continue
                if j_entry.lens.name not in sample_updates:
                    continue
                updated_state = j_entry.lens.put(state, sample_updates[j_entry.lens.name])
                after_view = i_entry.lens.get(updated_state)
                if after_view != base_view:
                    interfering.append((i_entry.lens.name, j_entry.lens.name))
        return (len(interfering) == 0, tuple(interfering))
