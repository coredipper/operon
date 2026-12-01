"""Tests for PatternSpec, Realization, LaxityReport, and PolycomputingFiber."""

from __future__ import annotations

import math
import pytest

from operon_ai import (
    ATP_Store,
    Certificate,
    DataType,
    IntegrityLabel,
    LaxityReport,
    LensProjection,
    ModuleSpec,
    PatternSpec,
    PolycomputingFiber,
    PortType,
    Realization,
    WiringDiagram,
)
from operon_ai.core.pattern import (
    cffl_correlated_failure,
    frechet_hoeffding_rho_bounds,
)


def _review_diagram() -> WiringDiagram:
    d = WiringDiagram()
    d.add_module(
        ModuleSpec(
            "generator",
            outputs={"draft": PortType(DataType.TEXT, IntegrityLabel.UNTRUSTED)},
        )
    )
    d.add_module(
        ModuleSpec(
            "reviewer",
            inputs={"draft": PortType(DataType.TEXT, IntegrityLabel.UNTRUSTED)},
        )
    )
    d.connect("generator", "draft", "reviewer", "draft")
    return d


def test_strict_realization_transfers_certificates_across_substrates() -> None:
    pattern = PatternSpec(
        name="conjunctive_review",
        diagram=_review_diagram(),
        obligations=("priority_gating",),
        axioms=("independent_verifier",),
    )
    budget = ATP_Store(budget=100, silent=True)
    cert = budget.certify()

    for kind in ("natural", "synthetic", "hybrid"):
        realization = Realization(
            pattern=pattern,
            substrate_kind=kind,
            bindings={"generator": f"{kind}:gen", "reviewer": f"{kind}:rev"},
            certificates=(cert,),
        )
        report = realization.verify_ingression()
        assert isinstance(report, LaxityReport)
        assert report.strict is True
        assert report.all_certificates_hold is True
        assert report.missing_obligations == ()
        assert report.unbound_slots == ()
        assert math.isclose(report.effective_cffl_failure(0.2), 0.04)


def test_lax_realization_detects_missing_obligation_unbound_slot_and_defect() -> None:
    pattern = PatternSpec(
        name="conjunctive_review",
        diagram=_review_diagram(),
        obligations=("priority_gating",),
    )
    # Missing obligation + unbound slot
    r_incomplete = Realization(
        pattern=pattern,
        substrate_kind="synthetic",
        bindings={"generator": "llm:fast"},
        certificates=(),
    )
    rep = r_incomplete.verify_ingression()
    assert rep.strict is False
    assert rep.missing_obligations == ("priority_gating",)
    assert rep.unbound_slots == ("reviewer",)

    # All slots & certs valid, but non-zero correlation laxator
    budget = ATP_Store(budget=100, silent=True)
    r_lax = Realization(
        pattern=pattern,
        substrate_kind="synthetic",
        bindings={"generator": "llm:a", "reviewer": "llm:a"},
        certificates=(budget.certify(),),
    )
    rep_lax = r_lax.verify_ingression(lax_defects={"verifier_correlation_rho": 0.5})
    assert rep_lax.strict is False
    assert rep_lax.all_certificates_hold is True
    # p=0.2, rho=0.5 => p^2 + 0.5 * p * (1-p) = 0.04 + 0.08 = 0.12
    assert math.isclose(rep_lax.effective_cffl_failure(0.2), 0.12)


def test_failing_certificate_breaks_strict_ingression() -> None:
    pattern = PatternSpec(
        name="windowed_stability",
        diagram=_review_diagram(),
        obligations=("behavioral_stability_windowed",),
    )
    failing_cert = Certificate.from_theorem(
        theorem="behavioral_stability_windowed",
        parameters={"signal_values": (0.95,), "threshold": 0.5},
        conclusion="Violated stability bound",
        source="test",
    )
    realization = Realization(
        pattern=pattern,
        substrate_kind="synthetic",
        bindings={"generator": "a", "reviewer": "b"},
        certificates=(failing_cert,),
    )
    report = realization.verify_ingression()
    assert report.all_certificates_hold is False
    assert report.strict is False


def test_compose_compiler_preserves_certificates() -> None:
    pattern = PatternSpec(
        name="portable_gate",
        diagram=_review_diagram(),
        obligations=("priority_gating",),
    )
    budget = ATP_Store(budget=100, silent=True)
    source = Realization(
        pattern=pattern,
        substrate_kind="synthetic",
        bindings={"generator": "operon:gen", "reviewer": "operon:rev"},
        certificates=(budget.certify(),),
    )
    compiled = source.compose_compiler(
        target_substrate="hybrid",
        transformed_bindings={"generator": "langgraph:gen", "reviewer": "langgraph:rev"},
    )
    report = compiled.verify_ingression()
    assert report.strict is True
    assert report.substrate_kind == "hybrid"
    assert len(report.verifications) == 1
    assert report.verifications[0].holds is True


def test_cffl_frechet_hoeffding_bounds() -> None:
    lo, hi = frechet_hoeffding_rho_bounds(0.2, 0.2)
    assert math.isclose(lo, -0.25)
    assert math.isclose(hi, 1.0)
    assert math.isclose(cffl_correlated_failure(0.2, 0.2, 0.0), 0.04)
    assert math.isclose(cffl_correlated_failure(0.2, 0.2, 1.0), 0.2)

    with pytest.raises(ValueError, match="Fréchet-Hoeffding"):
        cffl_correlated_failure(0.2, 0.2, -0.5)


def test_polycomputing_fiber_non_interference() -> None:
    pattern_a = PatternSpec(name="pattern_a", diagram=_review_diagram())
    pattern_b = PatternSpec(name="pattern_b", diagram=_review_diagram())

    r_a = Realization(pattern_a, "synthetic", {"generator": "x", "reviewer": "y"})
    r_b = Realization(pattern_b, "synthetic", {"generator": "x", "reviewer": "y"})

    # Orthogonal lenses on a shared dict carrier {"a": 1, "b": 2}
    lens_a = LensProjection(
        name="view_a",
        get=lambda s: s["a"],
        put=lambda s, v: {**s, "a": v},
    )
    lens_b = LensProjection(
        name="view_b",
        get=lambda s: s["b"],
        put=lambda s, v: {**s, "b": v},
    )

    fiber = (
        PolycomputingFiber(carrier={"a": 1, "b": 2})
        .with_realization(r_a, lens_a)
        .with_realization(r_b, lens_b)
    )
    ok, pairs = fiber.check_non_interference(
        {"a": 1, "b": 2},
        {"view_a": 10, "view_b": 20},
    )
    assert ok is True
    assert pairs == ()

    # Now add a coupled lens that mutates "a" when writing "view_c"
    lens_c = LensProjection(
        name="view_c",
        get=lambda s: s["a"] + s["b"],
        put=lambda s, v: {"a": v, "b": s["b"]},
    )
    coupled_fiber = fiber.with_realization(r_b, lens_c)
    ok2, pairs2 = coupled_fiber.check_non_interference(
        {"a": 1, "b": 2},
        {"view_a": 10, "view_b": 20, "view_c": 99},
    )
    assert ok2 is False
    assert ("view_a", "view_c") in pairs2
    assert ("view_c", "view_a") in pairs2
