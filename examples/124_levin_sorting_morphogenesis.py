"""
Experiment 1: Distributed Sorting Morphogenesis in operon-ai v0.40
==================================================================

Tests three empirical fault lines from Zhang, Goldstein & Levin (2024) and
Levin (2026, *Ingressing Minds*) against the categorical framework in Paper 7
(*Categorical Semantics of Ingressing Patterns*):

  0. Topological Light Cones (Def. 4 & Prop. 1):
     1-hop sensory reach (boundary=1, interior=2) vs. multi-step transitive
     reach across an intact 32-cell bidirectional lattice (width=32), and
     light-cone shrinkage (width=16) when an immovable barrier severs wires.

  1A. Readout Lens Choice vs. "Delayed Gratification" (Def. 5):
      Kendall inversion count V_inv (strict Lyapunov contraction, 0 regressions)
      vs. adjacent-pair sortedness l_adj (non-monotone readout lens producing
      apparent "delayed gratification" > 0 even with zero obstacles).

  1B. Theorem 1(2) Contraction Stretching vs. Critical Breakdown:
      Passive frozen cells (refuse to initiate swaps, allow being swapped ->
      stretched horizon k(delta_dyn)) vs. immovable walls (block swaps outright
      -> contraction breakdown delta_dyn >= gamma, flipping strict=False).

  1C. Bottom-Up Ingression Fiber & Polycomputing Control (Def. 5 & Prop. 2):
      Algotype clustering in Bubble+Insertion chimeras vs. rate-asymmetric
      FastBubble+SlowBubble (identical local rule, 20x slower activation rate)
      vs. label-only control, plus a live PolycomputingFiber.check_non_interference
      probe verifying that sorting and clustering lenses fail Proposition 2
      put-get commutativity while an orthogonal audit lens commutes.

Usage:
    python examples/124_levin_sorting_morphogenesis.py
    python examples/124_levin_sorting_morphogenesis.py --test
"""

from __future__ import annotations

import random
import sys
from dataclasses import dataclass, replace
from statistics import mean
from typing import Literal

from operon_ai import (
    ATP_Store,
    CognitiveLightCone,
    DataType,
    LensProjection,
    ModuleSpec,
    PatternSpec,
    PolycomputingFiber,
    PortType,
    Realization,
    WiringDiagram,
)

AlgoType = Literal["bubble", "insertion", "slow_bubble", "label_b"]
DefectMode = Literal["none", "passive_frozen", "immovable_wall"]


# ---------------------------------------------------------------------------
# 1. Categorical Wiring Pattern P = (D, A, K) and Cognitive Light Cones
# ---------------------------------------------------------------------------


def build_lattice_pattern(
    n_cells: int,
    wall_indices: frozenset[int] = frozenset(),
) -> tuple[WiringDiagram, PatternSpec]:
    """Build a 1D nearest-neighbor bidirectional cell lattice in WAgent.

    Cells in ``wall_indices`` act as severed gap-junction barriers with no
    outgoing/incoming swap wires to neighbors.
    """
    sig = PortType(DataType.JSON)
    diagram = WiringDiagram()

    for i in range(n_cells):
        inputs: dict[str, PortType] = {}
        outputs: dict[str, PortType] = {}
        if i > 0:
            inputs["from_left"] = sig
            outputs["to_left"] = sig
        if i < n_cells - 1:
            inputs["from_right"] = sig
            outputs["to_right"] = sig
        diagram.add_module(ModuleSpec(f"cell_{i}", inputs=inputs, outputs=outputs))

    for i in range(n_cells - 1):
        if i in wall_indices or (i + 1) in wall_indices:
            continue
        diagram.connect(f"cell_{i}", "to_right", f"cell_{i + 1}", "from_left")
        diagram.connect(f"cell_{i + 1}", "to_left", f"cell_{i}", "from_right")

    pattern = PatternSpec(
        name="distributed_sorting_lattice",
        diagram=diagram,
        obligations=("priority_gating",),
        axioms=(
            "lyapunov_contraction",
            "no_immovable_barriers",
            "commuting_polycompute_lenses",
        ),
    )
    return diagram, pattern


# ---------------------------------------------------------------------------
# 2. Substrate State S_X and Readout Lenses (l_inv, l_adj, l_cluster)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Cell:
    value: int
    algotype: AlgoType
    defect: DefectMode = "none"
    activation_prob: float = 1.0
    audit_tag: int = 0


def lens_inversions(cells: list[Cell] | tuple[Cell, ...]) -> int:
    """True Lyapunov potential V_inv: total out-of-order pairs (Kendall distance)."""
    vals = [c.value for c in cells]
    inv = 0
    for i in range(len(vals)):
        vi = vals[i]
        for j in range(i + 1, len(vals)):
            if vi > vals[j]:
                inv += 1
    return inv


def lens_adjacent_sortedness(cells: list[Cell] | tuple[Cell, ...]) -> float:
    """Zhang et al. observable: fraction of adjacent pairs in ascending order."""
    if len(cells) < 2:
        return 1.0
    ordered = sum(
        1 for i in range(len(cells) - 1) if cells[i].value < cells[i + 1].value
    )
    return ordered / (len(cells) - 1)


def lens_algotype_clustering(cells: list[Cell] | tuple[Cell, ...]) -> float:
    """Mean fraction of immediate neighbors sharing a cell's algotype label."""
    n = len(cells)
    if n < 2:
        return 1.0
    scores = []
    for i in range(n):
        neighbors = []
        if i > 0:
            neighbors.append(cells[i - 1].algotype)
        if i < n - 1:
            neighbors.append(cells[i + 1].algotype)
        same = sum(1 for nb in neighbors if nb == cells[i].algotype)
        scores.append(same / len(neighbors))
    return mean(scores)


def delayed_gratification_stats(
    series: list[float],
    higher_is_better: bool,
) -> tuple[int, float]:
    """Count regressions and Zhang-style delayed-gratification ratio:
    sum of negative steps / sum of positive steps (0.0 if strictly monotone).
    """
    pos_delta = 0.0
    neg_delta = 0.0
    reg_steps = 0
    for a, b in zip(series, series[1:]):
        diff = (b - a) if higher_is_better else (a - b)
        if diff > 0:
            pos_delta += diff
        elif diff < 0:
            neg_delta += -diff
            reg_steps += 1
    ratio = (
        (neg_delta / pos_delta)
        if pos_delta > 0
        else (float("inf") if neg_delta > 0 else 0.0)
    )
    return reg_steps, ratio


# ---------------------------------------------------------------------------
# 3. Local Cell-View Dynamics T_X (Asynchronous Coalgebra Step)
# ---------------------------------------------------------------------------


def _prefix_sorted_ignoring_frozen(cells: list[Cell], idx: int) -> bool:
    """Insertion cell local precondition (matches Zhang et al. cell_research)."""
    active_vals = [c.value for c in cells[:idx] if c.defect == "none"]
    return all(a < b for a, b in zip(active_vals, active_vals[1:]))


def step_round(cells: list[Cell], rng: random.Random) -> int:
    """One macro-round: visit cells in random order; each active cell attempts
    one local swap according to its algotype. Returns swap count.
    """
    n = len(cells)
    order = list(range(n))
    rng.shuffle(order)
    swaps = 0

    for i in order:
        cell = cells[i]
        if cell.defect != "none":
            continue
        if cell.activation_prob < 1.0 and rng.random() > cell.activation_prob:
            continue

        if cell.algotype in ("bubble", "slow_bubble", "label_b"):
            sides = []
            if i > 0:
                sides.append(i - 1)
            if i < n - 1:
                sides.append(i + 1)
            j = rng.choice(sides)
            neighbor = cells[j]
            if neighbor.defect == "immovable_wall":
                continue
            should_swap = (j == i - 1 and neighbor.value > cell.value) or (
                j == i + 1 and cell.value > neighbor.value
            )
            if should_swap:
                cells[i], cells[j] = cells[j], cells[i]
                swaps += 1

        elif cell.algotype == "insertion":
            if i == 0:
                continue
            left = cells[i - 1]
            if left.defect == "immovable_wall":
                continue
            if left.value > cell.value and _prefix_sorted_ignoring_frozen(cells, i):
                cells[i - 1], cells[i] = cells[i], cells[i - 1]
                swaps += 1

    return swaps


@dataclass
class RunTrace:
    inv_series: list[int]
    adj_series: list[float]
    cluster_series: list[float]
    rounds: int
    converged: bool
    empirical_delta_dyn: float  # sup_t (V_inv(t+1) - max(0, V_inv(t) - gamma))_+


def run_lattice(
    cells: list[Cell],
    rng: random.Random,
    max_rounds: int = 400,
    gamma_nom: float = 1.0,
) -> RunTrace:
    """Simulate closed-loop dynamics T_X and record readout lenses & dynamical defect."""
    inv_series = [lens_inversions(cells)]
    adj_series = [lens_adjacent_sortedness(cells)]
    cluster_series = [lens_algotype_clustering(cells)]

    max_defect = 0.0
    stall_rounds = 0

    for _ in range(1, max_rounds + 1):
        v_prev = inv_series[-1]
        if v_prev == 0:
            break

        swaps = step_round(cells, rng)
        v_next = lens_inversions(cells)

        ideal_next = max(0.0, v_prev - gamma_nom)
        step_defect = max(0.0, v_next - ideal_next)
        if step_defect > max_defect:
            max_defect = step_defect

        inv_series.append(v_next)
        adj_series.append(lens_adjacent_sortedness(cells))
        cluster_series.append(lens_algotype_clustering(cells))

        if swaps == 0:
            stall_rounds += 1
            if stall_rounds >= 15:
                break
        else:
            stall_rounds = 0

    return RunTrace(
        inv_series=inv_series,
        adj_series=adj_series,
        cluster_series=cluster_series,
        rounds=len(inv_series) - 1,
        converged=(inv_series[-1] == 0),
        empirical_delta_dyn=max_defect,
    )


# ---------------------------------------------------------------------------
# 4. Run Experiments 0, 1A, 1B, 1C + operon-ai Verification
# ---------------------------------------------------------------------------


def make_bubble_cells(
    n: int,
    n_defects: int,
    mode: DefectMode,
    rng: random.Random,
) -> list[Cell]:
    vals = list(range(n))
    rng.shuffle(vals)
    cells = [Cell(value=v, algotype="bubble") for v in vals]
    if n_defects > 0 and mode != "none":
        for idx in rng.sample(range(n), n_defects):
            cells[idx] = replace(cells[idx], defect=mode)
    return cells


def make_chimera_cells(
    n: int,
    kind: Literal["bubble_insertion", "fast_slow_bubble", "label_control"],
    rng: random.Random,
) -> list[Cell]:
    vals = list(range(n))
    rng.shuffle(vals)
    half = n // 2
    cells: list[Cell] = []
    for i, v in enumerate(vals):
        is_first = i < half
        if kind == "bubble_insertion":
            cells.append(Cell(v, "bubble" if is_first else "insertion"))
        elif kind == "fast_slow_bubble":
            cells.append(
                Cell(
                    v,
                    "bubble" if is_first else "slow_bubble",
                    activation_prob=1.0 if is_first else 0.05,
                )
            )
        else:
            cells.append(Cell(v, "bubble" if is_first else "label_b"))
    rng.shuffle(cells)
    return cells


def main(run_assertions: bool = False) -> None:
    n_cells = 32
    n_seeds = 40
    diagram, pattern = build_lattice_pattern(n_cells)
    walled_diagram, _ = build_lattice_pattern(n_cells, wall_indices=frozenset({16}))

    # -----------------------------------------------------------------------
    # Experiment 0: Operon-AI Wiring & Cognitive Light Cones (1-hop vs Transitive)
    # -----------------------------------------------------------------------
    edge_cone = CognitiveLightCone.from_diagram(diagram, "cell_0")
    interior_cone = CognitiveLightCone.from_diagram(diagram, "cell_16")
    walled_left_cone = CognitiveLightCone.from_diagram(walled_diagram, "cell_0")

    edge_direct = len(edge_cone.observation_profile.direct_sources)
    interior_direct = len(interior_cone.observation_profile.direct_sources)

    print("=== 0. Operon-AI Wiring & Cognitive Light Cones ===")
    print(f"Lattice size: {n_cells} cells (bidirectional nearest-neighbor gap junctions)")
    print(f"Boundary cell_0 1-hop sensory reach   = {edge_direct} (expected 1)")
    print(f"Interior cell_16 1-hop sensory reach  = {interior_direct} (expected 2)")
    print(f"Intact cell_0 transitive light cone   = {edge_cone.spatial_width} (full recurrent lattice)")
    print(f"Walled@16 cell_0 transitive cone      = {walled_left_cone.spatial_width} (severed compartment)\n")

    # -----------------------------------------------------------------------
    # Experiment 1A: Lens Choice (V_inv vs l_adj)
    # -----------------------------------------------------------------------
    print("=== 1A. Readout Lens Choice: V_inv (Lyapunov) vs l_adj (Adjacent Sortedness) ===")
    inv_reg_counts, adj_reg_counts, adj_dg_ratios = [], [], []
    for seed in range(n_seeds):
        rng = random.Random(1000 + seed)
        trace = run_lattice(make_bubble_cells(n_cells, 0, "none", rng), rng)
        inv_regs, _ = delayed_gratification_stats(
            [float(x) for x in trace.inv_series], higher_is_better=False
        )
        adj_regs, adj_ratio = delayed_gratification_stats(
            trace.adj_series, higher_is_better=True
        )
        inv_reg_counts.append(inv_regs)
        adj_reg_counts.append(adj_regs)
        adj_dg_ratios.append(adj_ratio)

    mean_inv_regs = mean(inv_reg_counts)
    mean_adj_regs = mean(adj_reg_counts)
    mean_adj_dg = mean(adj_dg_ratios)
    print(f"Mean regression steps on V_inv (Kendall inversions): {mean_inv_regs:.2f} (exact 0.00)")
    print(f"Mean regression steps on l_adj (adjacent sortedness): {mean_adj_regs:.2f}")
    print(f"Mean Zhang DG ratio on l_adj (no obstacles):          {mean_adj_dg:.3f}\n")

    # -----------------------------------------------------------------------
    # Experiment 1B: Theorem 1(2) Contraction vs Breakdown Sweep
    # -----------------------------------------------------------------------
    print("=== 1B. Theorem 1(2) Phase Transition: Passive Frozen vs Immovable Walls ===")
    print(
        f"{'Mode':<16} {'f':>3} | {'Conv%':>6} {'Rounds':>7} "
        f"{'Final V_inv':>11} {'Mean d_dyn':>10} | {'Operon strict?'}"
    )
    print("-" * 78)

    budget = ATP_Store(budget=10_000, silent=True)
    bindings = {f"cell_{i}": "coalgebra:bubble_cell" for i in range(n_cells)}
    realization = Realization(
        pattern=pattern,
        substrate_kind="synthetic",
        certificates=(budget.certify(),),
        bindings=bindings,
    )

    sweep_results: dict[tuple[str, int], tuple[float, float, bool]] = {}
    for mode in ("passive_frozen", "immovable_wall"):
        for f in (0, 1, 2, 4, 8):
            if mode == "immovable_wall" and f == 0:
                continue
            traces = []
            for seed in range(n_seeds):
                rng = random.Random(2000 + seed)
                cells = make_bubble_cells(n_cells, f, mode, rng)
                traces.append(run_lattice(cells, rng))

            conv_rate = 100.0 * mean(1.0 if t.converged else 0.0 for t in traces)
            avg_rounds = mean(t.rounds for t in traces)
            avg_final_v = mean(t.inv_series[-1] for t in traces)
            avg_defect = mean(t.empirical_delta_dyn for t in traces)
            terminal_defect = 0.0 if conv_rate == 100.0 else round(1.0 - conv_rate / 100.0, 3)

            report = realization.verify_ingression(
                lax_defects={"lyapunov_contraction_defect": terminal_defect}
                if terminal_defect > 0
                else {}
            )
            sweep_results[(mode, f)] = (conv_rate, avg_rounds, report.strict)
            print(
                f"{mode:<16} {f:>3} | {conv_rate:5.1f}% {avg_rounds:7.1f} "
                f"{avg_final_v:11.2f} {avg_defect:10.2f} | strict={report.strict}"
            )
    print()

    # -----------------------------------------------------------------------
    # Experiment 1C: Ingression Fiber Fib_eps(X) & Polycomputing Controls
    # -----------------------------------------------------------------------
    print("=== 1C. Fib_eps(X) Bottom-Up Clustering & Rate-Asymmetry Control ===")
    print(
        f"{'Chimera Condition':<22} | {'Start':>7} {'Mean':>7} "
        f"{'Peak':>7} {'End':>7} {'Peak vs Ctrl':>12}"
    )
    print("-" * 72)

    chimera_stats: dict[str, tuple[float, float, float, float]] = {}
    for kind in ("bubble_insertion", "fast_slow_bubble", "label_control"):
        starts, means, peaks, ends = [], [], [], []
        for seed in range(n_seeds):
            rng = random.Random(3000 + seed)
            cells = make_chimera_cells(n_cells, kind, rng)
            trace = run_lattice(cells, rng, max_rounds=600)
            starts.append(trace.cluster_series[0])
            means.append(mean(trace.cluster_series))
            peaks.append(max(trace.cluster_series))
            ends.append(trace.cluster_series[-1])
        chimera_stats[kind] = (mean(starts), mean(means), mean(peaks), mean(ends))

    ctrl_peak = chimera_stats["label_control"][2]
    for kind in ("bubble_insertion", "fast_slow_bubble", "label_control"):
        s_m, avg_m, p_m, e_m = chimera_stats[kind]
        print(
            f"{kind:<22} | {s_m:7.3f} {avg_m:7.3f} "
            f"{p_m:7.3f} {e_m:7.3f} {p_m - ctrl_peak:+12.3f}"
        )

    # Live Proposition 2 check via operon_ai.PolycomputingFiber
    rng = random.Random(42)
    base_state = tuple(make_chimera_cells(n_cells, "bubble_insertion", rng))
    after_sort = list(base_state)
    step_round(after_sort, rng)
    sorted_step_state = tuple(after_sort)

    sorting_lens = LensProjection(
        "sorting_view",
        get=lens_inversions,
        put=lambda _s, new_cells: tuple(new_cells),
    )
    cluster_lens = LensProjection(
        "cluster_view",
        get=lambda s: round(lens_algotype_clustering(s), 6),
        put=lambda s, _v: s,
    )
    audit_lens = LensProjection(
        "audit_tag_view",
        get=lambda s: tuple(c.audit_tag for c in s),
        put=lambda s, tags: tuple(
            replace(c, audit_tag=t) for c, t in zip(s, tags)
        ),
    )

    coupled_fiber = (
        PolycomputingFiber(carrier=base_state)
        .with_realization(realization, sorting_lens)
        .with_realization(realization, cluster_lens)
    )
    coupled_ok, coupled_collisions = coupled_fiber.check_non_interference(
        base_state, {"sorting_view": sorted_step_state}
    )

    orthogonal_fiber = (
        PolycomputingFiber(carrier=base_state)
        .with_realization(realization, sorting_lens)
        .with_realization(realization, audit_lens)
    )
    orth_ok, orth_collisions = orthogonal_fiber.check_non_interference(
        base_state, {"audit_tag_view": tuple(1 for _ in base_state)}
    )

    print("\n=== Proposition 2 (PolycomputingFiber.check_non_interference) ===")
    print(
        f"(sorting_view, cluster_view):   non_interfering={coupled_ok}, "
        f"collisions={coupled_collisions}"
    )
    print(
        f"(sorting_view, audit_tag_view): non_interfering={orth_ok}, "
        f"collisions={orth_collisions}"
    )

    if run_assertions:
        assert edge_direct == 1 and interior_direct == 2
        assert edge_cone.spatial_width == n_cells
        assert walled_left_cone.spatial_width == 16
        assert mean_inv_regs == 0.0
        assert mean_adj_regs > 0.0 and mean_adj_dg > 0.0
        assert sweep_results[("passive_frozen", 0)][0] == 100.0
        assert sweep_results[("passive_frozen", 1)][0] == 100.0
        assert sweep_results[("passive_frozen", 1)][1] > sweep_results[("passive_frozen", 0)][1]
        assert sweep_results[("immovable_wall", 1)][0] < 50.0
        assert sweep_results[("immovable_wall", 1)][2] is False
        assert chimera_stats["bubble_insertion"][2] > ctrl_peak + 0.04
        assert chimera_stats["fast_slow_bubble"][2] > ctrl_peak + 0.04
        assert chimera_stats["bubble_insertion"][1] > chimera_stats["label_control"][1] + 0.02
        assert chimera_stats["fast_slow_bubble"][1] > chimera_stats["label_control"][1] + 0.02
        assert coupled_ok is False and ("cluster_view", "sorting_view") in coupled_collisions
        assert orth_ok is True and orth_collisions == ()
        print("\nAll assertions passed.")


if __name__ == "__main__":
    main(run_assertions=("--test" in sys.argv))
