"""Tests for the streamlined v0.40 public API surface and PEP 562 legacy shims."""

from __future__ import annotations

import warnings
import pytest

import operon_ai
from operon_ai import adapters, core, legacy, memory, motifs, runtime
from operon_ai.adapters import contrib


def test_canonical_top_level_surface_is_compact_and_clean() -> None:
    # Streamlined from ~240 exports down to <80 cohesive symbols
    assert len(operon_ai.__all__) < 80

    # Forced organelle roleplay wrappers are no longer part of canonical __all__
    for deprecated_name in (
        "Ribosome",
        "Lysosome",
        "Telomere",
        "IntegratedCell",
        "HistoneStore",
        "EpiplexityMonitor",
        "DenatureFilter",
    ):
        assert deprecated_name not in operon_ai.__all__

    # New Levin-categorical & renamed canonical primitives are present
    for canonical_name in (
        "WiringDiagram",
        "PatternSpec",
        "Realization",
        "LaxityReport",
        "PolycomputingFiber",
        "CognitiveLightCone",
        "Certificate",
        "BarrierFilter",
        "StagnationMonitor",
        "BiTemporalMemory",
    ):
        assert canonical_name in operon_ai.__all__
        assert hasattr(operon_ai, canonical_name)


def test_pep562_legacy_shims_preserve_backward_compatibility_with_warnings() -> None:
    for sym in (
        "Ribosome",
        "Lysosome",
        "Telomere",
        "IntegratedCell",
        "HistoneStore",
        "QuorumSensing",
        "EpiplexityMonitor",
        "DenatureFilter",
    ):
        with pytest.warns(DeprecationWarning, match="deprecated in v0.40"):
            resolved = getattr(operon_ai, sym)
        assert resolved is not None

    # Renamed protocols alias cleanly to the exact same classes
    assert operon_ai.BarrierFilter is legacy.DenatureFilter
    assert operon_ai.StagnationMonitor is legacy.EpiplexityMonitor

    # Direct imports from operon_ai.legacy do not emit DeprecationWarning
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        _ = legacy.Ribosome
        _ = legacy.Telomere
    assert not [w for w in caught if issubclass(w.category, DeprecationWarning)]


def test_five_layer_facades_expose_expected_symbols() -> None:
    assert hasattr(core, "PatternSpec")
    assert hasattr(core, "CognitiveLightCone")
    assert hasattr(core, "BarrierFilter")
    assert hasattr(memory, "BiTemporalMemory")
    assert hasattr(motifs, "QuorumSensingBio")
    assert hasattr(motifs, "StagnationMonitor")
    assert hasattr(motifs, "MTORScaler")
    assert hasattr(runtime, "SkillOrganism")
    assert hasattr(runtime, "VerifierComponent")
    assert hasattr(adapters, "ExternalTopology")
    assert hasattr(adapters, "CompilerFunctor")
    assert hasattr(adapters, "langgraph_functor")
    assert hasattr(contrib, "swarms_functor")
    assert hasattr(contrib, "deerflow_functor")


def test_unknown_top_level_attribute_raises_attribute_error() -> None:
    with pytest.raises(AttributeError):
        getattr(operon_ai, "DefinitelyNotASymbol")
