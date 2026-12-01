"""Canonical Example: Functorial Pattern Realization, Polycomputing, and Cognitive Light Cones.

Demonstrates Operon v0.40's category-theoretic formalization of Michael Levin's
*Ingressing Minds* (Philosophies 11(5):161, 2026):

1. Define an abstract PatternSpec in Pattern Space: (D, A, K)
2. Realize it strictly vs. laxly on synthetic/hybrid substrates (free lunch vs. laxator defect)
3. Inspect a PolycomputingFiber (two non-interfering lenses over one substrate)
4. Derive a bi-temporal CognitiveLightCone over WiringDiagram + BiTemporalMemory
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

from operon_ai import (
    ATP_Store,
    BiTemporalMemory,
    Capability,
    CognitiveLightCone,
    DataType,
    IntegrityLabel,
    LensProjection,
    ModuleSpec,
    PatternSpec,
    PolycomputingFiber,
    PortType,
    Realization,
    TissueBoundary,
    WiringDiagram,
)


def main() -> None:
    # 1. Abstract Pattern Specification in Pattern Space
    diagram = WiringDiagram()
    diagram.add_module(
        ModuleSpec(
            "generator",
            outputs={"draft": PortType(DataType.TEXT, IntegrityLabel.UNTRUSTED)},
            capabilities={Capability.READ_FS},
        )
    )
    diagram.add_module(
        ModuleSpec(
            "reviewer",
            inputs={"draft": PortType(DataType.TEXT, IntegrityLabel.UNTRUSTED)},
            capabilities={Capability.READ_FS, Capability.NET},
        )
    )
    diagram.connect("generator", "draft", "reviewer", "draft")

    pattern = PatternSpec(
        name="conjunctive_review_gate",
        diagram=diagram,
        obligations=("priority_gating",),
        axioms=("independent_verifier",),
    )

    # 2. Strict vs. Lax Realization ("Pointer" into Pattern Space)
    budget = ATP_Store(budget=100, silent=True)
    cert = budget.certify()

    strict_hybrid = Realization(
        pattern=pattern,
        substrate_kind="hybrid",
        bindings={"generator": "llm:fast", "reviewer": "symbolic:validator"},
        certificates=(cert,),
    )
    strict_report = strict_hybrid.verify_ingression(lax_defects={"verifier_correlation_rho": 0.0})
    lax_report = strict_hybrid.verify_ingression(lax_defects={"verifier_correlation_rho": 0.6})

    print(f"Strict ingression: strict={strict_report.strict}, P(fail|p=0.2)={strict_report.effective_cffl_failure(0.2):.3f}")
    print(f"Lax ingression:    strict={lax_report.strict}, P(fail|p=0.2)={lax_report.effective_cffl_failure(0.2):.3f}")

    # 3. Polycomputing Fiber: two orthogonal lenses on a shared substrate
    fiber = (
        PolycomputingFiber(carrier={"policy": "v1", "metrics": 0})
        .with_realization(
            strict_hybrid,
            LensProjection("policy_view", lambda s: s["policy"], lambda s, v: {**s, "policy": v}),
        )
        .with_realization(
            strict_hybrid,
            LensProjection("metrics_view", lambda s: s["metrics"], lambda s, v: {**s, "metrics": v}),
        )
    )
    non_interfering, collisions = fiber.check_non_interference(
        {"policy": "v1", "metrics": 0},
        {"policy_view": "v2", "metrics_view": 42},
    )
    print(f"Polycomputing non-interference: {non_interfering} (collisions={collisions})")

    # 4. Bi-Temporal Cognitive Light Cone & Tissue Coarse-Graining
    mem = BiTemporalMemory()
    t0 = datetime(2026, 6, 1, tzinfo=timezone.utc)
    f1 = mem.record_fact("acct:1", "risk", "low", valid_from=t0, recorded_from=t0 + timedelta(hours=1), source="generator")
    mem.correct_fact(f1.fact_id, "high", valid_from=t0, recorded_from=t0 + timedelta(hours=5), source="audit")

    cone_at_decision = CognitiveLightCone.from_diagram(
        diagram, "reviewer", valid_from=t0, valid_to=t0 + timedelta(hours=3), record_horizon=t0 + timedelta(hours=2)
    )
    print(f"Reviewer light cone width={cone_at_decision.spatial_width}, decision-time facts={[f.value for f in cone_at_decision.filter_memory(mem, subject='acct:1')]}")

    boundary = TissueBoundary(
        inputs={"task": PortType(DataType.TEXT, IntegrityLabel.VALIDATED)},
        outputs={"decision": PortType(DataType.JSON, IntegrityLabel.VALIDATED)},
        allowed_capabilities={Capability.READ_FS},
    )
    macro_cone = cone_at_decision.coarse_grain("ReviewTissue", boundary)
    print(f"Coarse-grained tissue capabilities: {sorted(c.value for c in (macro_cone.allowed_capabilities or ()))}")


if __name__ == "__main__":
    main()
