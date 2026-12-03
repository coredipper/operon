"""
Experiment 2: Cancer as Cognitive Light-Cone Shrinkage & Gap-Junction Reconnection
==================================================================================

Tests Michael Levin's computational oncology hypothesis (Levin 2021; TAME 2022;
*Ingressing Minds* 2026) against Paper 7's categorical calculus using Operon's
multi-cellular stack (`Tissue`, `TissueBoundary`, `CellType`, `Genome`,
`DiffusionField`, `CognitiveLightCone`, `PatternSpec`, `Realization`):

  2A. Mutation-Free Defection via Gap-Junction Severance (Def. 4):
      A 4x4 (16-cell) epithelial sheet shares an identical unmutated `Genome`
      and a morphogen `DiffusionField` secreted by boundary organizer cells.
      Severing gap-junction wires around a 2x2 patch (with ZERO edits to
      `Genome`) collapses each isolated cell's epistemic light cone
      (`direct_sources`: 4 -> 0, `spatial_width`: 16 -> 0), starves it of
      polarizing morphogen (`CONFIDENCE` -> 0.0), and shifts its teleological
      attractor from tissue quiescence (x* = 0.20) to runaway unicellular
      proliferation (x -> 1.0).

  2B. Normalization Without Cell Killing — Theorem 1(2) Reconnection Threshold:
      Re-establishing gap-junction wires at t = 25 (without killing cells or
      altering `Genome`) restores the epistemic light cone (`spatial_width` = 16)
      and morphogen gradient, pulling the defected patch back into the tissue
      eigenform tube E_{X, delta} iff effective restoration rate exceeds
      oncogenic drive (delta_dyn < gamma). Sweeping coupling gain kappa across
      the critical threshold verifies Theorem 1(2)'s sharp phase boundary
      between stretched recovery horizon k(delta_dyn) and persistent escape.

Usage:
    python examples/125_cancer_light_cone_reconnection.py
    python examples/125_cancer_light_cone_reconnection.py --test
"""

from __future__ import annotations

import math
import random
import sys
from dataclasses import dataclass
from statistics import mean

from operon_ai import (
    ATP_Store,
    Capability,
    CellType,
    CognitiveLightCone,
    DataType,
    ExpressionLevel,
    ExpressionProfile,
    Gene,
    Genome,
    IntegrityLabel,
    PatternSpec,
    PortType,
    Realization,
    Tissue,
    TissueBoundary,
)
from operon_ai.coordination.diffusion import (
    DiffusionField,
    DiffusionParams,
    MorphogenSource,
)
from operon_ai.coordination.morphogen import MorphogenType

GRID_SIDE = 4
N_CELLS = GRID_SIDE * GRID_SIDE
PATCH_COORDS = frozenset({(1, 1), (1, 2), (2, 1), (2, 2)})  # interior 2x2 patch
ORGANIZER_COORDS = frozenset(
    {(0, 0), (0, 3), (3, 0), (3, 3)}  # corner bioelectric/morphogen organizers
)
TARGET_POLARIZATION = 0.20  # quiescent epithelial setpoint x*
HOMEOSTATIC_TOL = 0.08      # tissue eigenform tube radius around x*


def cell_name(r: int, c: int) -> str:
    return f"cell_{r}_{c}"


def grid_neighbors(r: int, c: int) -> list[tuple[int, int]]:
    out = []
    for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
        nr, nc = r + dr, c + dc
        if 0 <= nr < GRID_SIDE and 0 <= nc < GRID_SIDE:
            out.append((nr, nc))
    return out


# ---------------------------------------------------------------------------
# 1. Build Epithelial Tissue + DiffusionField + Unmutated Shared Genome
# ---------------------------------------------------------------------------


def build_epithelial_tissue(
    *,
    sever_patch: bool,
    sever_completely: bool = True,
) -> tuple[Tissue, DiffusionField, Genome, dict[str, set[str]]]:
    """Construct a 4x4 epithelial Tissue over an identical shared Genome.

    - ``sever_patch=False``: intact 4x4 gap-junction grid.
    - ``sever_patch=True, sever_completely=True``: interior 2x2 cells have ALL
      gap-junction edges severed (unicellular isolation, width=0).
    - ``sever_patch=True, sever_completely=False``: interior 2x2 cells connect
      only among themselves, severed from surrounding host tissue (width=4).
    """
    genome = Genome(
        genes=[
            Gene("proliferation_brake", "gap_junction_coupled", required=True),
            Gene("contact_inhibition", "enabled"),
            Gene("unicellular_growth_drive", "basal"),
        ],
        silent=True,
    )
    epithelial_type = CellType(
        name="EpithelialCell",
        expression_profile=ExpressionProfile(
            overrides={
                "contact_inhibition": ExpressionLevel.OVEREXPRESSED,
                "unicellular_growth_drive": ExpressionLevel.LOW,
            }
        ),
        required_capabilities={Capability.READ_FS},
    )

    field = DiffusionField(
        params=DiffusionParams(diffusion_rate=0.22, decay_rate=0.06, min_concentration=0.0005)
    )
    boundary = TissueBoundary(
        inputs={"nutrient": PortType(DataType.JSON, IntegrityLabel.VALIDATED)},
        outputs={"phenotype": PortType(DataType.JSON, IntegrityLabel.VALIDATED)},
        allowed_capabilities={Capability.READ_FS},
    )
    tissue = Tissue(
        name="EpithelialSheet",
        boundary=boundary,
        diffusion_field=field,
    )
    tissue.register_cell_type(epithelial_type)

    sig = PortType(DataType.JSON)
    for r in range(GRID_SIDE):
        for c in range(GRID_SIDE):
            ports_in = {
                f"in_{nr}_{nc}": sig for nr, nc in grid_neighbors(r, c)
            }
            ports_out = {
                f"out_{nr}_{nc}": sig for nr, nc in grid_neighbors(r, c)
            }
            tissue.add_cell(
                cell_name(r, c),
                "EpithelialCell",
                genome,
                inputs=ports_in,
                outputs=ports_out,
            )

    adjacency: dict[str, set[str]] = {
        cell_name(r, c): set()
        for r in range(GRID_SIDE)
        for c in range(GRID_SIDE)
    }

    for r in range(GRID_SIDE):
        for c in range(GRID_SIDE):
            for nr, nc in grid_neighbors(r, c):
                if (r, c) >= (nr, nc):
                    continue
                in_a = (r, c) in PATCH_COORDS
                in_b = (nr, nc) in PATCH_COORDS
                if sever_patch:
                    if sever_completely and (in_a or in_b):
                        continue
                    if (not sever_completely) and (in_a != in_b):
                        continue
                u, v = cell_name(r, c), cell_name(nr, nc)
                tissue.connect_cells(u, f"out_{nr}_{nc}", v, f"in_{r}_{c}")
                tissue.connect_cells(v, f"out_{r}_{c}", u, f"in_{nr}_{nc}")
                adjacency[u].add(v)
                adjacency[v].add(u)

    # Organizer corners emit polarizing morphogen CONFIDENCE
    for r, c in ORGANIZER_COORDS:
        field.add_source(
            MorphogenSource(
                node_id=cell_name(r, c),
                morphogen_type=MorphogenType.CONFIDENCE,
                emission_rate=0.35,
                max_concentration=1.0,
            )
        )

    return tissue, field, genome, adjacency


# ---------------------------------------------------------------------------
# 2. Closed-Loop Bioelectric/Proliferation Coalgebra Dynamics T_X
# ---------------------------------------------------------------------------


@dataclass
class TissueTrace:
    lyapunov_series: list[float]  # V(x_t) = max_i |x_i(t) - x*|
    patch_mean_series: list[float]
    host_mean_series: list[float]
    patch_morphogen_end: float
    recovered: bool
    recovery_steps_after_reconnect: int | None
    empirical_post_reconnect_defect: float


def simulate_tissue(
    *,
    coupling_gain: float,
    sever_at_start: bool,
    reconnect_step: int | None,
    rng: random.Random,
    total_steps: int = 70,
    oncogenic_drift: float = 0.075,
) -> TissueTrace:
    """Simulate 16-cell epithelial state x_i(t) in [0, 1].

    - When gap-junction isolated (deg=0 and local morphogen ~ 0), basal
      unicellular growth drive pushes x_i upward by ``oncogenic_drift`` per
      step toward tumorous depolarization 1.0.
    - When coupled to neighbors and morphogen m_i, gap-junction coupling
      restores x_i toward TARGET_POLARIZATION (0.20) with effective contraction
      rate proportional to ``coupling_gain * (morphogen_signal + neighbor_pull)``.
    """
    _, field, _, adj = build_epithelial_tissue(sever_patch=sever_at_start)
    # Warm up morphogen diffusion on initial topology
    field.run(25)

    states: dict[str, float] = {
        cell_name(r, c): TARGET_POLARIZATION + rng.uniform(-0.02, 0.02)
        for r in range(GRID_SIDE)
        for c in range(GRID_SIDE)
    }
    patch_names = [cell_name(r, c) for r, c in sorted(PATCH_COORDS)]
    host_names = [
        cell_name(r, c)
        for r in range(GRID_SIDE)
        for c in range(GRID_SIDE)
        if (r, c) not in PATCH_COORDS
    ]

    def lyapunov(st: dict[str, float]) -> float:
        return max(abs(v - TARGET_POLARIZATION) for v in st.values())

    v_series = [lyapunov(states)]
    patch_series = [mean(states[n] for n in patch_names)]
    host_series = [mean(states[n] for n in host_names)]

    recovery_steps: int | None = None
    post_defect = 0.0
    gamma_ref = 0.06  # nominal Theorem 1(2) contraction rate benchmark

    for step_idx in range(1, total_steps + 1):
        if reconnect_step is not None and step_idx == reconnect_step:
            # Re-wire gap junctions WITHOUT mutating Genome or killing cells
            _, field_re, _, adj_re = build_epithelial_tissue(sever_patch=False)
            # Carry existing morphogen concentrations into reconnected field
            for node, concs in field.snapshot().items():
                if "confidence" in concs:
                    field_re.set_concentration(
                        node, MorphogenType.CONFIDENCE, concs["confidence"]
                    )
            field = field_re
            adj = adj_re

        field.step()
        v_prev = lyapunov(states)
        next_states: dict[str, float] = {}

        for name, xi in states.items():
            neighbors = adj[name]
            morph = field.get_concentration(name, MorphogenType.CONFIDENCE)
            noise = rng.uniform(-0.006, 0.006)

            if not neighbors:
                # Unicellular horizon: no contact inhibition, drift toward x = 1.0
                delta = oncogenic_drift * (1.0 - xi) + noise
            else:
                nbr_mean = mean(states[nb] for nb in neighbors)
                # Gap-junction diffusive coupling + morphogen-gated setpoint pull
                restoration = coupling_gain * (
                    0.55 * (nbr_mean - xi)
                    + (0.45 + morph) * (TARGET_POLARIZATION - xi)
                )
                # Residual autonomous growth pressure persists in every cell!
                basal_push = oncogenic_drift * (1.0 - xi) * max(0.0, 1.0 - 1.8 * morph)
                delta = restoration + basal_push + noise

            next_states[name] = max(0.0, min(1.0, xi + delta))

        states = next_states
        v_curr = lyapunov(states)
        v_series.append(v_curr)
        patch_series.append(mean(states[n] for n in patch_names))
        host_series.append(mean(states[n] for n in host_names))

        if reconnect_step is not None and step_idx > reconnect_step:
            ideal_next = max(HOMEOSTATIC_TOL, v_prev - gamma_ref)
            step_def = max(0.0, v_curr - ideal_next)
            if step_def > post_defect:
                post_defect = step_def
            if recovery_steps is None and v_curr <= HOMEOSTATIC_TOL:
                recovery_steps = step_idx - reconnect_step

    patch_morph_end = mean(
        field.get_concentration(n, MorphogenType.CONFIDENCE) for n in patch_names
    )
    recovered = v_series[-1] <= HOMEOSTATIC_TOL
    return TissueTrace(
        lyapunov_series=v_series,
        patch_mean_series=patch_series,
        host_mean_series=host_series,
        patch_morphogen_end=patch_morph_end,
        recovered=recovered,
        recovery_steps_after_reconnect=recovery_steps,
        empirical_post_reconnect_defect=post_defect,
    )


# ---------------------------------------------------------------------------
# 3. Run Experiments 2A & 2B
# ---------------------------------------------------------------------------


def main(run_assertions: bool = False) -> None:
    # -----------------------------------------------------------------------
    # Experiment 2A: Structural Light-Cone Collapse Without Genomic Mutation
    # -----------------------------------------------------------------------
    intact_tissue, intact_field, intact_genome, _ = build_epithelial_tissue(
        sever_patch=False
    )
    island_tissue, island_field, island_genome, _ = build_epithelial_tissue(
        sever_patch=True, sever_completely=False
    )
    unicell_tissue, unicell_field, unicell_genome, _ = build_epithelial_tissue(
        sever_patch=True, sever_completely=True
    )
    intact_field.run(30)
    island_field.run(30)
    unicell_field.run(30)

    probe = cell_name(1, 1)
    c_intact = CognitiveLightCone.from_diagram(intact_tissue.diagram, probe)
    c_island = CognitiveLightCone.from_diagram(island_tissue.diagram, probe)
    c_unicell = CognitiveLightCone.from_diagram(unicell_tissue.diagram, probe)

    m_intact = intact_field.get_concentration(probe, MorphogenType.CONFIDENCE)
    m_island = island_field.get_concentration(probe, MorphogenType.CONFIDENCE)
    m_unicell = unicell_field.get_concentration(probe, MorphogenType.CONFIDENCE)

    same_genome = (
        intact_tissue.get_cell(probe).config
        == island_tissue.get_cell(probe).config
        == unicell_tissue.get_cell(probe).config
        and intact_genome.get_hash()
        == island_genome.get_hash()
        == unicell_genome.get_hash()
        and intact_genome.diff(unicell_genome) == {}
    )

    print("=== 2A. Cancer as Mutation-Free Cognitive Light-Cone Shrinkage ===")
    print(f"Identical Genome across all 3 regimes: {same_genome}")
    print(
        f"{'Topology State':<28} | {'1-HopNbrs':>9} {'ConeWidth':>9} "
        f"{'Morphogen':>10} | {'Regime'}"
    )
    print("-" * 78)
    print(
        f"{'Intact Epithelial Sheet':<28} | "
        f"{len(c_intact.observation_profile.direct_sources):>9} "
        f"{c_intact.spatial_width:>9} {m_intact:>10.3f} | Tissue-scale homeostasis"
    )
    print(
        f"{'Severed 2x2 Tumor Micro-Isle':<28} | "
        f"{len(c_island.observation_profile.direct_sources):>9} "
        f"{c_island.spatial_width:>9} {m_island:>10.3f} | Isolated micro-collective"
    )
    print(
        f"{'Completely Severed Unicells':<28} | "
        f"{len(c_unicell.observation_profile.direct_sources):>9} "
        f"{c_unicell.spatial_width:>9} {m_unicell:>10.3f} | Unicellular defection\n"
    )

    #Coarse-grained tissue boundary check (Proposition 1(4))
    macro_cone = c_intact.coarse_grain("EpithelialSheet", intact_tissue.boundary)
    print(
        f"Coarse-grained Tissue module external inputs = "
        f"{sorted(macro_cone.observation_profile.direct_sources)}, "
        f"capabilities = {[c.value for c in (macro_cone.allowed_capabilities or ())]}\n"
    )

    # -----------------------------------------------------------------------
    # Experiment 2B: Theorem 1(2) Reconnection Sweep (Normalization Threshold)
    # -----------------------------------------------------------------------
    print("=== 2B. Theorem 1(2) Gap-Junction Reconnection & Normalization Sweep ===")
    print(
        f"{'Intervention (reconnect@t=25)':<34} {'kappa':>5} | {'Norm%':>6} "
        f"{'RecSteps':>8} {'PatchEnd':>8} {'Final V':>8} | {'Operon strict?'}"
    )
    print("-" * 92)

    pattern = PatternSpec(
        name="epithelial_homeostasis",
        diagram=intact_tissue.diagram,
        obligations=("priority_gating",),
        axioms=("gap_junction_contraction",),
    )
    budget = ATP_Store(budget=5_000, silent=True)
    realization = Realization(
        pattern=pattern,
        substrate_kind="natural",
        bindings={
            cell_name(r, c): "cell:epithelial"
            for r in range(GRID_SIDE)
            for c in range(GRID_SIDE)
        },
        certificates=(budget.certify(),),
    )

    regimes: list[tuple[str, bool, int | None, float]] = [
        ("Intact control (never severed)", False, None, 0.35),
        ("Severed, untreated (no reconnect)", True, None, 0.35),
        ("Reconnected, sub-critical gain", True, 25, 0.04),
        ("Reconnected, near-threshold", True, 25, 0.14),
        ("Reconnected, moderate gain", True, 25, 0.25),
        ("Reconnected, strong bioelectric", True, 25, 0.45),
    ]

    n_seeds = 40
    results: dict[str, tuple[float, float, float, bool]] = {}

    for label, sever, rec_step, kappa in regimes:
        traces = [
            simulate_tissue(
                coupling_gain=kappa,
                sever_at_start=sever,
                reconnect_step=rec_step,
                rng=random.Random(5000 + s),
            )
            for s in range(n_seeds)
        ]
        norm_rate = 100.0 * mean(1.0 if t.recovered else 0.0 for t in traces)
        rec_list = [
            float(t.recovery_steps_after_reconnect)
            for t in traces
            if t.recovery_steps_after_reconnect is not None
        ]
        avg_rec = mean(rec_list) if rec_list else float("nan")
        avg_patch_end = mean(t.patch_mean_series[-1] for t in traces)
        avg_v_end = mean(t.lyapunov_series[-1] for t in traces)

        defect_val = 0.0 if norm_rate == 100.0 else round(avg_v_end - HOMEOSTATIC_TOL, 4)
        report = realization.verify_ingression(
            lax_defects={"gap_junction_contraction_defect": max(0.0, defect_val)}
            if defect_val > 0
            else {}
        )
        results[label] = (norm_rate, avg_rec, avg_v_end, report.strict)
        rec_str = f"{avg_rec:8.1f}" if not math.isnan(avg_rec) else "     inf"
        print(
            f"{label:<34} {kappa:>5.2f} | {norm_rate:5.1f}% "
            f"{rec_str} {avg_patch_end:8.3f} {avg_v_end:8.3f} | strict={report.strict}"
        )

    if run_assertions:
        assert same_genome is True
        assert c_intact.spatial_width == 16
        assert c_island.spatial_width == 4
        assert c_unicell.spatial_width == 0
        assert m_intact > 0.15 and m_island == 0.0 and m_unicell == 0.0
        # Intact stays normalized; untreated severed escapes to high proliferation
        assert results["Intact control (never severed)"][0] == 100.0
        assert results["Severed, untreated (no reconnect)"][0] == 0.0
        # Sub-critical reconnection fails (delta_dyn >= gamma); above-threshold normalizes 100%
        assert results["Reconnected, sub-critical gain"][0] == 0.0
        assert results["Reconnected, moderate gain"][0] == 100.0
        assert results["Reconnected, strong bioelectric"][0] == 100.0
        # Horizon stretching: moderate gain takes strictly more steps than strong gain
        assert (
            results["Reconnected, moderate gain"][1]
            > results["Reconnected, strong bioelectric"][1]
        )
        print("\nAll assertions passed.")


if __name__ == "__main__":
    main(run_assertions=("--test" in sys.argv))
