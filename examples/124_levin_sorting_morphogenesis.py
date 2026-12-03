"""
Experiment 1: Distributed Sorting Morphogenesis in operon-ai v0.40
==================================================================

Tests four empirical fault lines from Zhang, Goldstein & Levin (2024) and
Levin (2026, *Ingressing Minds*) against the categorical framework in Paper 7
(*Categorical Semantics of Ingressing Patterns*):

  0. Topological Light Cones (Def. 4 & Prop. 1):
     1-hop sensory reach (boundary=1, interior=2) vs. multi-step transitive
     reach across an intact bidirectional lattice (width=N), and light-cone
     shrinkage when an immovable barrier severs gap-junction wires.

  1A. Readout Lens Choice vs. "Delayed Gratification" across Algotypes (Def. 5):
      Tests Bubble, Insertion, and cell-view Selection sort under Kendall
      inversion count V_inv (strict Lyapunov contraction, 0.00 regressions
      across all three algotypes!) vs. adjacent-pair sortedness l_adj
      (non-monotone lens producing apparent "delayed gratification" > 0
      even with zero obstacles).

  1B. Theorem 1(2) Contraction Stretching vs. Trapping & Breakdown:
      Contrasts (i) leaky hypo-active cells (pure horizon stretching, 100%
      convergence across f=1..8), (ii) random vs. non-adjacent vs. inverted-
      adjacent passive_frozen cells (isolating the exact combinatorial
      2-passive-cell trapping mechanism at f >= 2), and (iii) immovable walls
      (immediate critical breakdown delta_dyn >= gamma even at f = 1).

  1C. Bottom-Up Ingression Fiber & Polycomputing Control (Def. 5 & Prop. 2)
      + Multi-Scale N in {32, 64} Sweep:
      Compares Bubble+Insertion and Bubble+Selection chimeras against a
      rate-asymmetric FastBubble+SlowBubble control (identical local rule,
      20x slower activation rate) and a label-only control, plus a live
      PolycomputingFiber.check_non_interference check.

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

AlgoType = Literal["bubble", "insertion", "selection", "slow_bubble", "label_b"]
DefectMode = Literal["none", "hypo_active", "passive_frozen", "immovable_wall"]


# ---------------------------------------------------------------------------
# 1. Categorical Wiring Pattern P = (D, A, K) and Cognitive Light Cones
# ---------------------------------------------------------------------------


def build_lattice_pattern(
    n_cells: int,
    wall_indices: frozenset[int] = frozenset(),
) -> tuple[WiringDiagram, PatternSpec]:
    """Build a 1D nearest-neighbor bidirectional cell lattice in WAgent."""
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


@dataclass
class Cell:
    value: int
    algotype: AlgoType
    defect: DefectMode = "none"
    activation_prob: float = 1.0
    ideal_pos: int = 0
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
# 3. Local Cell-View Dynamics T_X (Bubble, Insertion, Selection)
# ---------------------------------------------------------------------------


def _prefix_sorted_ignoring_frozen(cells: list[Cell], idx: int) -> bool:
    """Insertion cell local precondition (matches Zhang et al. cell_research)."""
    active_vals = [
        c.value for c in cells[:idx] if c.defect not in ("passive_frozen", "immovable_wall")
    ]
    return all(a < b for a, b in zip(active_vals, active_vals[1:]))


def step_round(cells: list[Cell], rng: random.Random) -> tuple[int, int]:
    """One macro-round: visit cells in random order; each active cell attempts
    one local action according to its algotype.

    Returns ``(swaps, pointer_advances)`` so Selection-sort target updates do
    not trigger premature stall termination while pointers are still advancing.
    """
    n = len(cells)
    order = list(range(n))
    rng.shuffle(order)
    swaps = 0
    advances = 0

    for i in order:
        cell = cells[i]
        if cell.defect in ("passive_frozen", "immovable_wall"):
            continue
        eff_prob = 0.12 if cell.defect == "hypo_active" else cell.activation_prob
        if eff_prob < 1.0 and rng.random() > eff_prob:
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

        elif cell.algotype == "selection":
            # Cell-view Selection sort (Zhang et al. 2024):
            # Cell maintains target slot ideal_pos (starting at 0). It only
            # swaps when moving strictly decreases an inversion with ideal_pos;
            # if cells[ideal_pos] already holds a smaller value (when ideal_pos < i),
            # cell advances ideal_pos rightward.
            target_idx = cell.ideal_pos
            if target_idx == i:
                continue
            target = cells[target_idx]
            if target.defect == "immovable_wall":
                if cell.ideal_pos < n - 1:
                    cell.ideal_pos += 1
                    advances += 1
                continue
            if (target_idx < i and cell.value < target.value) or (
                target_idx > i and cell.value > target.value
            ):
                cells[i], cells[target_idx] = cells[target_idx], cells[i]
                swaps += 1
            elif target_idx < i and target.value < cell.value:
                if cell.ideal_pos < n - 1:
                    cell.ideal_pos += 1
                    advances += 1

    return swaps, advances


@dataclass
class RunTrace:
    inv_series: list[int]
    adj_series: list[float]
    cluster_series: list[float]
    rounds: int
    converged: bool
    empirical_delta_dyn: float


def run_lattice(
    cells: list[Cell],
    rng: random.Random,
    max_rounds: int = 500,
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

        swaps, advances = step_round(cells, rng)
        v_next = lens_inversions(cells)

        ideal_next = max(0.0, v_prev - gamma_nom)
        step_defect = max(0.0, v_next - ideal_next)
        if step_defect > max_defect:
            max_defect = step_defect

        inv_series.append(v_next)
        adj_series.append(lens_adjacent_sortedness(cells))
        cluster_series.append(lens_algotype_clustering(cells))

        if swaps == 0 and advances == 0:
            stall_rounds += 1
            if stall_rounds >= 80:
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
# 4. Builders for Controlled Perturbations and Chimeras
# ---------------------------------------------------------------------------


def make_homogeneous_cells(
    n: int,
    algotype: AlgoType,
    rng: random.Random,
) -> list[Cell]:
    vals = list(range(n))
    rng.shuffle(vals)
    return [Cell(value=v, algotype=algotype, ideal_pos=0) for v in vals]


def make_defective_bubble_cells(
    n: int,
    n_defects: int,
    mode: DefectMode,
    rng: random.Random,
    placement: Literal["random", "ordered_values", "inverted_values"] = "random",
) -> list[Cell]:
    """Build Bubble array with controlled defect placement.

    - ``ordered_values``: passive cells start in ascending value order so they
      never need to swap *with each other* (pure Theorem 1(2)(a) stretching).
    - ``inverted_values``: passive cells carry consecutive inverted values that
      active cells force together into a mutually passive 2-cell trap.
    """
    vals = list(range(n))
    rng.shuffle(vals)
    cells = [Cell(value=v, algotype="bubble") for v in vals]
    if n_defects <= 0 or mode == "none":
        return cells

    if placement == "random":
        chosen = rng.sample(range(n), n_defects)
    elif placement == "ordered_values":
        chosen = sorted(rng.sample(range(n), n_defects))
        # Sort values among chosen indices so passive cells are mutually ordered
        sorted_vals = sorted(cells[idx].value for idx in chosen)
        for idx, sv in zip(chosen, sorted_vals):
            cells[idx].value = sv
    else:  # inverted_values: pick consecutive values mid-array in reversed order
        mid = n // 2
        target_vals = set(range(mid, mid + n_defects))
        chosen = [idx for idx, c in enumerate(cells) if c.value in target_vals]
        desc_vals = sorted(target_vals, reverse=True)
        for idx, dv in zip(sorted(chosen), desc_vals):
            cells[idx].value = dv

    for idx in chosen:
        cells[idx].defect = mode
    return cells


def make_chimera_cells(
    n: int,
    kind: Literal[
        "bubble_insertion",
        "bubble_selection",
        "fast_slow_bubble",
        "label_control",
    ],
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
        elif kind == "bubble_selection":
            cells.append(Cell(v, "bubble" if is_first else "selection", ideal_pos=0))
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


# ---------------------------------------------------------------------------
# 5. Execute Full Experimental Suite
# ---------------------------------------------------------------------------


def main(run_assertions: bool = False) -> None:
    n_cells = 32
    n_seeds = 40
    diagram, pattern = build_lattice_pattern(n_cells)
    walled_diagram, _ = build_lattice_pattern(n_cells, wall_indices=frozenset({16}))

    # -----------------------------------------------------------------------
    # Experiment 0: Operon-AI Wiring & Cognitive Light Cones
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
    # Experiment 1A: Lens Choice across Bubble, Insertion, Selection
    # -----------------------------------------------------------------------
    print("=== 1A. Readout Lens Choice Across Algotypes: V_inv vs l_adj (No Obstacles) ===")
    print(
        f"{'Algotype':<12} | {'Conv%':>6} {'Rounds':>7} | "
        f"{'V_inv Regs':>10} | {'l_adj Regs':>10} {'l_adj DG':>9}"
    )
    print("-" * 68)

    algotype_lens_stats: dict[str, tuple[float, float, float]] = {}
    for algo in ("bubble", "insertion", "selection"):
        conv, rounds, inv_regs_l, adj_regs_l, adj_dg_l = [], [], [], [], []
        for seed in range(n_seeds):
            rng = random.Random(1000 + seed)
            trace = run_lattice(
                make_homogeneous_cells(n_cells, algo, rng), rng, max_rounds=600
            )
            ir, _ = delayed_gratification_stats(
                [float(x) for x in trace.inv_series], higher_is_better=False
            )
            ar, adg = delayed_gratification_stats(
                trace.adj_series, higher_is_better=True
            )
            conv.append(1.0 if trace.converged else 0.0)
            rounds.append(trace.rounds)
            inv_regs_l.append(ir)
            adj_regs_l.append(ar)
            adj_dg_l.append(adg)
        algotype_lens_stats[algo] = (
            mean(inv_regs_l),
            mean(adj_regs_l),
            mean(adj_dg_l),
        )
        print(
            f"{algo:<12} | {100*mean(conv):5.1f}% {mean(rounds):7.1f} | "
            f"{mean(inv_regs_l):10.2f} | {mean(adj_regs_l):10.2f} {mean(adj_dg_l):9.3f}"
        )
    print()

    # -----------------------------------------------------------------------
    # Experiment 1B: Theorem 1(2) Stretching vs Pairwise Trapping vs Walls
    # -----------------------------------------------------------------------
    print("=== 1B. Theorem 1(2) Breakdown & Pairwise Passive-Trapping Dissection ===")
    print(
        f"{'Regime':<26} {'f':>3} | {'Conv%':>6} {'Rounds':>7} "
        f"{'Final V_inv':>11} | {'Operon strict?'}"
    )
    print("-" * 76)

    budget = ATP_Store(budget=10_000, silent=True)
    bindings = {f"cell_{i}": "coalgebra:bubble_cell" for i in range(n_cells)}
    realization = Realization(
        pattern=pattern,
        substrate_kind="synthetic",
        certificates=(budget.certify(),),
        bindings=bindings,
    )

    configs: list[tuple[str, DefectMode, int, Literal["random", "ordered_values", "inverted_values"]]] = [
        ("intact_baseline", "none", 0, "random"),
        ("hypo_active (leaky 12%)", "hypo_active", 4, "random"),
        ("hypo_active (leaky 12%)", "hypo_active", 8, "random"),
        ("passive_frozen (single)", "passive_frozen", 1, "random"),
        ("passive_frozen (ordered)", "passive_frozen", 2, "ordered_values"),
        ("passive_frozen (ordered)", "passive_frozen", 4, "ordered_values"),
        ("passive_frozen (random)", "passive_frozen", 2, "random"),
        ("passive_frozen (inverted)", "passive_frozen", 2, "inverted_values"),
        ("immovable_wall", "immovable_wall", 1, "random"),
        ("immovable_wall", "immovable_wall", 2, "random"),
    ]

    sweep_results: dict[tuple[str, int], tuple[float, float, bool]] = {}
    for label, mode, f, placement in configs:
        traces = []
        for seed in range(n_seeds):
            rng = random.Random(2000 + seed)
            cells = make_defective_bubble_cells(n_cells, f, mode, rng, placement=placement)
            traces.append(run_lattice(cells, rng, max_rounds=600))

        conv_rate = 100.0 * mean(1.0 if t.converged else 0.0 for t in traces)
        avg_rounds = mean(t.rounds for t in traces)
        avg_final_v = mean(t.inv_series[-1] for t in traces)
        terminal_defect = 0.0 if conv_rate == 100.0 else round(1.0 - conv_rate / 100.0, 3)

        report = realization.verify_ingression(
            lax_defects={"lyapunov_contraction_defect": terminal_defect}
            if terminal_defect > 0
            else {}
        )
        sweep_results[(label, f)] = (conv_rate, avg_rounds, report.strict)
        print(
            f"{label:<26} {f:>3} | {conv_rate:5.1f}% {avg_rounds:7.1f} "
            f"{avg_final_v:11.2f} | strict={report.strict}"
        )
    print()

    # -----------------------------------------------------------------------
    # Experiment 1C: Fib_eps(X) Clustering & Multi-Scale N in {32, 64}
    # -----------------------------------------------------------------------
    print("=== 1C. Fib_eps(X) Bottom-Up Clustering & Rate-Asymmetry Across Scales ===")
    print(
        f"{'N':>3} {'Chimera Condition':<20} | {'Start':>7} {'Mean':>7} "
        f"{'Peak':>7} {'End':>7} {'Mean vs Ctrl':>12}"
    )
    print("-" * 74)

    chimera_stats: dict[tuple[int, str], tuple[float, float, float, float]] = {}
    for n_scale in (32, 64):
        seeds_for_scale = n_seeds if n_scale == 32 else 20
        max_r = 600 if n_scale == 32 else 900
        for kind in (
            "bubble_insertion",
            "bubble_selection",
            "fast_slow_bubble",
            "label_control",
        ):
            starts, means, peaks, ends = [], [], [], []
            for seed in range(seeds_for_scale):
                rng = random.Random(3000 + seed)
                cells = make_chimera_cells(n_scale, kind, rng)
                trace = run_lattice(cells, rng, max_rounds=max_r)
                starts.append(trace.cluster_series[0])
                means.append(mean(trace.cluster_series))
                peaks.append(max(trace.cluster_series))
                ends.append(trace.cluster_series[-1])
            chimera_stats[(n_scale, kind)] = (
                mean(starts),
                mean(means),
                mean(peaks),
                mean(ends),
            )

        ctrl_mean = chimera_stats[(n_scale, "label_control")][1]
        for kind in (
            "bubble_insertion",
            "bubble_selection",
            "fast_slow_bubble",
            "label_control",
        ):
            s_m, avg_m, p_m, e_m = chimera_stats[(n_scale, kind)]
            print(
                f"{n_scale:>3} {kind:<20} | {s_m:7.3f} {avg_m:7.3f} "
                f"{p_m:7.3f} {e_m:7.3f} {avg_m - ctrl_mean:+12.3f}"
            )
        print("-" * 74)

    # Live Proposition 2 check via operon_ai.PolycomputingFiber
    rng = random.Random(42)
    base_raw = make_chimera_cells(n_cells, "bubble_insertion", rng)
    base_state = tuple(replace(c) for c in base_raw)
    after_sort = [replace(c) for c in base_raw]
    step_round(after_sort, rng)
    sorted_step_state = tuple(replace(c) for c in after_sort)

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
        put=lambda s, tags: tuple(replace(c, audit_tag=t) for c, t in zip(s, tags)),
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
        # All three algotypes have strictly 0.00 regressions on V_inv, >0 on l_adj
        for algo in ("bubble", "insertion", "selection"):
            assert algotype_lens_stats[algo][0] == 0.0
            assert algotype_lens_stats[algo][1] > 0.0
            assert algotype_lens_stats[algo][2] > 0.0
        # Theorem 1(2) stretching vs pairwise passive trapping vs immovable wall
        base_rounds = sweep_results[("intact_baseline", 0)][1]
        assert sweep_results[("hypo_active (leaky 12%)", 8)][0] == 100.0
        assert sweep_results[("hypo_active (leaky 12%)", 8)][1] > base_rounds
        assert sweep_results[("passive_frozen (single)", 1)][0] == 100.0
        assert sweep_results[("passive_frozen (ordered)", 2)][0] == 100.0
        assert sweep_results[("passive_frozen (ordered)", 4)][0] == 100.0
        assert sweep_results[("passive_frozen (inverted)", 2)][0] == 0.0
        assert sweep_results[("immovable_wall", 1)][0] < 50.0
        assert sweep_results[("immovable_wall", 1)][2] is False
        # Rate-asymmetry clustering holds at both N=32 and N=64
        for n_scale in (32, 64):
            c_mean = chimera_stats[(n_scale, "label_control")][1]
            assert chimera_stats[(n_scale, "bubble_insertion")][1] > c_mean + 0.02
            assert chimera_stats[(n_scale, "fast_slow_bubble")][1] > c_mean + 0.02
        assert coupled_ok is False and ("cluster_view", "sorting_view") in coupled_collisions
        assert orth_ok is True and orth_collisions == ()
        print("\nAll assertions passed.")


if __name__ == "__main__":
    main(run_assertions=("--test" in sys.argv))
