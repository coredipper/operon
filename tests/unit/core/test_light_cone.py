"""Tests for CognitiveLightCone (bi-temporal epistemic horizons + coarse-graining)."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

import pytest

from operon_ai import (
    BiTemporalMemory,
    Capability,
    CognitiveLightCone,
    DataType,
    IntegrityLabel,
    ModuleSpec,
    PortType,
    TissueBoundary,
    WiringDiagram,
)


def _pipeline_diagram() -> WiringDiagram:
    d = WiringDiagram()
    d.add_module(
        ModuleSpec(
            "sensor",
            outputs={"obs": PortType(DataType.TEXT, IntegrityLabel.VALIDATED)},
            capabilities={Capability.READ_FS},
        )
    )
    d.add_module(
        ModuleSpec(
            "analyst",
            inputs={"obs": PortType(DataType.TEXT, IntegrityLabel.VALIDATED)},
            outputs={"plan": PortType(DataType.JSON, IntegrityLabel.VALIDATED)},
            capabilities={Capability.READ_FS, Capability.NET},
        )
    )
    d.add_module(
        ModuleSpec(
            "executor",
            inputs={"plan": PortType(DataType.JSON, IntegrityLabel.VALIDATED)},
            capabilities={Capability.WRITE_FS, Capability.NET},
        )
    )
    d.connect("sensor", "obs", "analyst", "obs")
    d.connect("analyst", "plan", "executor", "plan")
    return d


def test_light_cone_from_diagram_spatial_reach_and_errors() -> None:
    d = _pipeline_diagram()
    sensor_cone = CognitiveLightCone.from_diagram(d, "sensor")
    analyst_cone = CognitiveLightCone.from_diagram(d, "analyst")
    executor_cone = CognitiveLightCone.from_diagram(d, "executor")

    assert sensor_cone.spatial_width == 0
    assert analyst_cone.spatial_width == 1
    assert executor_cone.spatial_width == 2
    assert executor_cone.observable_modules == frozenset({"sensor", "analyst", "executor"})
    assert analyst_cone.allowed_capabilities == frozenset({Capability.READ_FS, Capability.NET})

    with pytest.raises(KeyError):
        CognitiveLightCone.from_diagram(d, "nonexistent")


def test_light_cone_filters_bitemporal_memory_across_corrections() -> None:
    d = _pipeline_diagram()
    mem = BiTemporalMemory()
    t0 = datetime(2026, 1, 1, tzinfo=timezone.utc)
    t1 = t0 + timedelta(days=1)
    t2 = t0 + timedelta(days=2)
    t3 = t0 + timedelta(days=3)
    t4 = t0 + timedelta(days=4)

    # Fact valid from t0, recorded at t1
    f1 = mem.record_fact(
        subject="acct:1",
        predicate="risk",
        value="low",
        valid_from=t0,
        recorded_from=t1,
        source="sensor",
    )
    # Retroactive correction recorded at t3 (supersedes f1)
    f2 = mem.correct_fact(
        old_fact_id=f1.fact_id,
        value="high",
        valid_from=t0,
        recorded_from=t3,
        source="audit",
    ).new_fact

    # Decision-time cone at record horizon t2 sees only f1 ("low")
    decision_cone = CognitiveLightCone.from_diagram(
        d, "analyst", valid_from=t0, valid_to=t2, record_horizon=t2
    )
    visible_at_decision = decision_cone.filter_memory(mem, subject="acct:1")
    assert [f.value for f in visible_at_decision] == ["low"]

    # Post-correction cone at record horizon t4 sees only f2 ("high")
    audit_cone = CognitiveLightCone.from_diagram(
        d, "analyst", valid_from=t0, valid_to=t4, record_horizon=t4
    )
    visible_at_audit = audit_cone.filter_memory(mem, subject="acct:1")
    assert [f.value for f in visible_at_audit] == ["high"]
    assert f2.fact_id == visible_at_audit[0].fact_id


def test_light_cone_parallel_composition_and_tissue_coarse_graining() -> None:
    d = _pipeline_diagram()
    t0 = datetime(2026, 1, 1, tzinfo=timezone.utc)
    t2 = t0 + timedelta(days=2)
    t5 = t0 + timedelta(days=5)

    cone_a = CognitiveLightCone.from_diagram(
        d, "sensor", valid_from=t0, valid_to=t2, record_horizon=t5
    )
    cone_b = CognitiveLightCone.from_diagram(
        d, "executor", valid_from=t2, valid_to=t5, record_horizon=t2
    )

    pooled = cone_a.compose_parallel(cone_b, group_id="team")
    assert pooled.agent_id == "team"
    assert pooled.valid_from == t0
    assert pooled.valid_to == t5
    assert pooled.record_horizon == t2
    assert pooled.allowed_capabilities == frozenset(
        {Capability.READ_FS, Capability.WRITE_FS, Capability.NET}
    )

    # Coarse-grain through a read-only tissue boundary
    boundary = TissueBoundary(
        inputs={"task": PortType(DataType.TEXT, IntegrityLabel.VALIDATED)},
        outputs={"result": PortType(DataType.JSON, IntegrityLabel.VALIDATED)},
        allowed_capabilities={Capability.READ_FS},
    )
    macro = pooled.coarse_grain("ReadOnlyTissue", boundary)
    assert macro.agent_id == "ReadOnlyTissue"
    assert macro.allowed_capabilities == frozenset({Capability.READ_FS})
    assert macro.observation_profile.direct_sources == frozenset({"task"})
