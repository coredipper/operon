"""Reproducible multi-seed benchmark suite for Paper 8.

Executes high-power statistical sweeps (N_seeds = 200..400 per arm) with 95%
confidence intervals across:
  - Exp 1A: Readout lens disentanglement (Bubble, Insertion, Selection; N=32, 200 seeds)
  - Exp 1B: 1/f! passive subword-invariance theorem & Theorem 1(2) breakdown (N=32 & N=48, 400 seeds)
  - Exp 1C: Bottom-up Fib_eps(X) algotype clustering & kinetic rate-asymmetry (N=32 & N=64, 200 seeds)
  - Exp 2A: Mutation-free cancer light-cone shrinkage across 4x4 (16-cell) and 6x6 (36-cell) tissues
  - Exp 2B: Bioelectric gap-junction reconnection sweep across kappa (4x4 tissue, 200 seeds)

Writes structured JSON results to ``eval/results/paper8_morphogenesis.json``.
"""

from __future__ import annotations

import importlib.util
import json
import math
import random
from pathlib import Path
from statistics import mean, stdev
from typing import Any

from operon_ai import (
    Capability,
    CellType,
    CognitiveLightCone,
    DataType,
    ExpressionLevel,
    ExpressionProfile,
    Gene,
    Genome,
    IntegrityLabel,
    PortType,
    Tissue,
    TissueBoundary,
)
from operon_ai.coordination.diffusion import (
    DiffusionField,
    DiffusionParams,
    MorphogenSource,
)
from operon_ai.coordination.morphogen import MorphogenType

ROOT = Path(__file__).resolve().parent.parent


def _load_module(name: str, path: Path) -> Any:
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    import sys
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


exp1 = _load_module("exp124", ROOT / "examples" / "124_levin_sorting_morphogenesis.py")
exp2 = _load_module("exp125", ROOT / "examples" / "125_cancer_light_cone_reconnection.py")


def mean_ci95(values: list[float]) -> dict[str, float]:
    n = len(values)
    m = mean(values)
    if n < 2:
        return {"mean": round(m, 4), "ci_half": 0.0, "lo": round(m, 4), "hi": round(m, 4), "n": n}
    s = stdev(values)
    half = 1.96 * s / math.sqrt(n)
    return {
        "mean": round(m, 4),
        "ci_half": round(half, 4),
        "lo": round(m - half, 4),
        "hi": round(m + half, 4),
        "n": n,
    }


def wilson_ci95(successes: int, n: int) -> dict[str, float]:
    p = successes / n
    z = 1.96
    denom = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / denom
    half = (z / denom) * math.sqrt(p * (1.0 - p) / n + z * z / (4.0 * n * n))
    return {
        "rate_pct": round(100.0 * p, 2),
        "lo_pct": round(100.0 * max(0.0, center - half), 2),
        "hi_pct": round(100.0 * min(1.0, center + half), 2),
        "k": successes,
        "n": n,
    }


def build_grid_tissue_general(
    side: int,
    patch_coords: frozenset[tuple[int, int]],
    *,
    sever_patch: bool,
    sever_completely: bool,
) -> tuple[Tissue, DiffusionField, Genome]:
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
        params=DiffusionParams(diffusion_rate=0.22, decay_rate=0.05, min_concentration=0.0005)
    )
    boundary = TissueBoundary(
        inputs={"nutrient": PortType(DataType.JSON, IntegrityLabel.VALIDATED)},
        outputs={"phenotype": PortType(DataType.JSON, IntegrityLabel.VALIDATED)},
        allowed_capabilities={Capability.READ_FS},
    )
    tissue = Tissue(name=f"EpithelialSheet_{side}x{side}", boundary=boundary, diffusion_field=field)
    tissue.register_cell_type(epithelial_type)
    sig = PortType(DataType.JSON)

    def nbrs(r: int, c: int) -> list[tuple[int, int]]:
        return [
            (r + dr, c + dc)
            for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1))
            if 0 <= r + dr < side and 0 <= c + dc < side
        ]

    for r in range(side):
        for c in range(side):
            ports_in = {f"in_{nr}_{nc}": sig for nr, nc in nbrs(r, c)}
            ports_out = {f"out_{nr}_{nc}": sig for nr, nc in nbrs(r, c)}
            tissue.add_cell(f"cell_{r}_{c}", "EpithelialCell", genome, inputs=ports_in, outputs=ports_out)

    for r in range(side):
        for c in range(side):
            for nr, nc in nbrs(r, c):
                if (r, c) >= (nr, nc):
                    continue
                in_a = (r, c) in patch_coords
                in_b = (nr, nc) in patch_coords
                if sever_patch:
                    if sever_completely and (in_a or in_b):
                        continue
                    if (not sever_completely) and (in_a != in_b):
                        continue
                u, v = f"cell_{r}_{c}", f"cell_{nr}_{nc}"
                tissue.connect_cells(u, f"out_{nr}_{nc}", v, f"in_{r}_{c}")
                tissue.connect_cells(v, f"out_{r}_{c}", u, f"in_{nr}_{nc}")

    for r, c in ((0, 0), (0, side - 1), (side - 1, 0), (side - 1, side - 1)):
        field.add_source(MorphogenSource(f"cell_{r}_{c}", MorphogenType.CONFIDENCE, 0.35, 1.0))

    field.run(35)
    return tissue, field, genome


def main() -> None:
    results: dict[str, Any] = {}

    # ------------------------------------------------------------------
    # 1A. Readout Lens Disentanglement (N=32, 200 seeds)
    # ------------------------------------------------------------------
    n_1a = 32
    seeds_1a = 200
    res_1a: dict[str, Any] = {}
    for algo in ("bubble", "insertion", "selection"):
        convs = 0
        rounds_l, inv_regs_l, adj_regs_l, adj_dg_l = [], [], [], []
        for s in range(seeds_1a):
            rng = random.Random(10_000 + s)
            tr = exp1.run_lattice(exp1.make_homogeneous_cells(n_1a, algo, rng), rng, max_rounds=800)
            if tr.converged:
                convs += 1
            ir, _ = exp1.delayed_gratification_stats([float(x) for x in tr.inv_series], higher_is_better=False)
            ar, adg = exp1.delayed_gratification_stats(tr.adj_series, higher_is_better=True)
            rounds_l.append(float(tr.rounds))
            inv_regs_l.append(float(ir))
            adj_regs_l.append(float(ar))
            adj_dg_l.append(float(adg))
        res_1a[algo] = {
            "convergence": wilson_ci95(convs, seeds_1a),
            "rounds": mean_ci95(rounds_l),
            "v_inv_regressions": mean_ci95(inv_regs_l),
            "l_adj_regressions": mean_ci95(adj_regs_l),
            "l_adj_dg_ratio": mean_ci95(adj_dg_l),
        }
    results["exp1a_lens_disentanglement"] = res_1a
    print("1A complete:", json.dumps(res_1a, indent=2))

    # ------------------------------------------------------------------
    # 1B. 1/f! Subword-Invariance Law & Breakdown (N=32 & N=48, 400 seeds)
    # ------------------------------------------------------------------
    seeds_1b = 400
    res_1b: list[dict[str, Any]] = []
    arms_1b = [
        ("intact_baseline", 32, "none", 0, "random", 1.0),
        ("hypo_active_12pct_f4", 32, "hypo_active", 4, "random", 1.0),
        ("hypo_active_12pct_f8", 32, "hypo_active", 8, "random", 1.0),
        ("passive_ordered_f2", 32, "passive_frozen", 2, "ordered_values", 1.0),
        ("passive_ordered_f4", 32, "passive_frozen", 4, "ordered_values", 1.0),
        ("passive_inverted_f2", 32, "passive_frozen", 2, "inverted_values", 0.0),
        ("passive_random_f1_N32", 32, "passive_frozen", 1, "random", 1.0 / math.factorial(1)),
        ("passive_random_f2_N32", 32, "passive_frozen", 2, "random", 1.0 / math.factorial(2)),
        ("passive_random_f3_N32", 32, "passive_frozen", 3, "random", 1.0 / math.factorial(3)),
        ("passive_random_f4_N32", 32, "passive_frozen", 4, "random", 1.0 / math.factorial(4)),
        ("passive_random_f2_N48", 48, "passive_frozen", 2, "random", 1.0 / math.factorial(2)),
        ("passive_random_f3_N48", 48, "passive_frozen", 3, "random", 1.0 / math.factorial(3)),
        ("immovable_wall_f1", 32, "immovable_wall", 1, "random", sum(1.0 / (32 * math.comb(31, w)) for w in range(32)) / 32),
        ("immovable_wall_f2", 32, "immovable_wall", 2, "random", 0.0),
    ]
    for label, n_sz, mode, f_cnt, placement, theory_prob in arms_1b:
        convs = 0
        rounds_l, final_v_l = [], []
        max_r = 700 if n_sz == 32 else 900
        for s in range(seeds_1b):
            rng = random.Random(20_000 + s)
            cells = exp1.make_defective_bubble_cells(n_sz, f_cnt, mode, rng, placement=placement)
            tr = exp1.run_lattice(cells, rng, max_rounds=max_r)
            if tr.converged:
                convs += 1
            rounds_l.append(float(tr.rounds))
            final_v_l.append(float(tr.inv_series[-1]))
        entry = {
            "arm": label,
            "N": n_sz,
            "mode": mode,
            "f": f_cnt,
            "placement": placement,
            "theory_pct": round(100.0 * theory_prob, 2),
            "convergence": wilson_ci95(convs, seeds_1b),
            "rounds": mean_ci95(rounds_l),
            "final_v_inv": mean_ci95(final_v_l),
        }
        res_1b.append(entry)
        print(
            f"1B {label:<24}: theory={entry['theory_pct']:6.2f}% | "
            f"emp={entry['convergence']['rate_pct']:6.2f}% "
            f"[{entry['convergence']['lo_pct']:5.2f}, {entry['convergence']['hi_pct']:5.2f}] | "
            f"rounds={entry['rounds']['mean']:6.1f} | V_end={entry['final_v_inv']['mean']:6.2f}"
        )
    results["exp1b_passive_and_walls"] = res_1b

    # ------------------------------------------------------------------
    # 1C. Fib_eps(X) Clustering & Kinetic Rate-Asymmetry (N=32 & N=64)
    # ------------------------------------------------------------------
    res_1c: list[dict[str, Any]] = []
    for n_sz, n_sd, max_r in ((32, 200, 600), (64, 120, 1000)):
        ctrl_means_by_seed: list[float] = []
        raw_by_kind: dict[str, dict[str, list[float]]] = {}
        for kind in ("label_control", "bubble_insertion", "bubble_selection", "fast_slow_bubble"):
            starts, means_l, peaks_l, ends_l = [], [], [], []
            for s in range(n_sd):
                rng = random.Random(30_000 + s)
                cells = exp1.make_chimera_cells(n_sz, kind, rng)
                tr = exp1.run_lattice(cells, rng, max_rounds=max_r)
                starts.append(tr.cluster_series[0])
                means_l.append(mean(tr.cluster_series))
                peaks_l.append(max(tr.cluster_series))
                ends_l.append(tr.cluster_series[-1])
            raw_by_kind[kind] = {
                "starts": starts,
                "means": means_l,
                "peaks": peaks_l,
                "ends": ends_l,
            }
            if kind == "label_control":
                ctrl_means_by_seed = means_l

        for kind in ("bubble_insertion", "bubble_selection", "fast_slow_bubble", "label_control"):
            rk = raw_by_kind[kind]
            paired_deltas = [a - b for a, b in zip(rk["means"], ctrl_means_by_seed)]
            entry = {
                "N": n_sz,
                "condition": kind,
                "start_clust": mean_ci95(rk["starts"]),
                "mean_clust": mean_ci95(rk["means"]),
                "peak_clust": mean_ci95(rk["peaks"]),
                "end_clust": mean_ci95(rk["ends"]),
                "paired_delta_mean_vs_ctrl": mean_ci95(paired_deltas),
            }
            res_1c.append(entry)
            print(
                f"1C N={n_sz} {kind:<20}: mean={entry['mean_clust']['mean']:.3f} "
                f"(±{entry['mean_clust']['ci_half']:.3f}), peak={entry['peak_clust']['mean']:.3f}, "
                f"delta_vs_ctrl={entry['paired_delta_mean_vs_ctrl']['mean']:+.3f} "
                f"(±{entry['paired_delta_mean_vs_ctrl']['ci_half']:.3f})"
            )
    results["exp1c_chimera_clustering"] = res_1c

    # ------------------------------------------------------------------
    # 2A. Structural Light-Cone Shrinkage Across 4x4 and 6x6 Tissues
    # ------------------------------------------------------------------
    res_2a: list[dict[str, Any]] = []
    for side, patch in (
        (4, frozenset({(1, 1), (1, 2), (2, 1), (2, 2)})),
        (6, frozenset({(2, 2), (2, 3), (3, 2), (3, 3)})),
    ):
        probe_r, probe_c = min(patch)
        probe = f"cell_{probe_r}_{probe_c}"
        t_int, f_int, g_int = build_grid_tissue_general(side, patch, sever_patch=False, sever_completely=False)
        t_isl, f_isl, g_isl = build_grid_tissue_general(side, patch, sever_patch=True, sever_completely=False)
        t_uni, f_uni, g_uni = build_grid_tissue_general(side, patch, sever_patch=True, sever_completely=True)
        assert g_int.get_hash() == g_isl.get_hash() == g_uni.get_hash()

        for state_label, tis, fld in (
            ("intact_sheet", t_int, f_int),
            ("severed_2x2_micro_island", t_isl, f_isl),
            ("severed_unicells", t_uni, f_uni),
        ):
            cone = CognitiveLightCone.from_diagram(tis.diagram, probe)
            morph = fld.get_concentration(probe, MorphogenType.CONFIDENCE)
            row = {
                "grid": f"{side}x{side}",
                "total_cells": side * side,
                "state": state_label,
                "direct_1hop": len(cone.observation_profile.direct_sources),
                "transitive_cone_width": cone.spatial_width,
                "morphogen_confidence": round(morph, 4),
                "genome_hash_identical": True,
            }
            res_2a.append(row)
            print(f"2A {row['grid']} {state_label:<26}: 1hop={row['direct_1hop']}, width={row['transitive_cone_width']}, morph={row['morphogen_confidence']:.3f}")
    results["exp2a_light_cone_shrinkage"] = res_2a

    # ------------------------------------------------------------------
    # 2B. Theorem 1(2) Reconnection Threshold Sweep (4x4 Tissue, 200 seeds)
    # ------------------------------------------------------------------
    seeds_2b = 200
    res_2b: list[dict[str, Any]] = []
    regimes_2b = [
        ("intact_control", False, None, 0.35),
        ("severed_untreated", True, None, 0.35),
        ("reconnected_subcritical_0.04", True, 25, 0.04),
        ("reconnected_subcritical_0.08", True, 25, 0.08),
        ("reconnected_near_crit_0.14", True, 25, 0.14),
        ("reconnected_moderate_0.25", True, 25, 0.25),
        ("reconnected_strong_0.45", True, 25, 0.45),
    ]
    for label, sever, rec_step, kappa in regimes_2b:
        norms = 0
        rec_steps_l, patch_end_l, v_end_l = [], [], []
        for s in range(seeds_2b):
            tr = exp2.simulate_tissue(
                coupling_gain=kappa,
                sever_at_start=sever,
                reconnect_step=rec_step,
                rng=random.Random(50_000 + s),
            )
            if tr.recovered:
                norms += 1
            if tr.recovery_steps_after_reconnect is not None:
                rec_steps_l.append(float(tr.recovery_steps_after_reconnect))
            patch_end_l.append(tr.patch_mean_series[-1])
            v_end_l.append(tr.lyapunov_series[-1])
        entry = {
            "regime": label,
            "kappa": kappa,
            "reconnect_step": rec_step,
            "normalization": wilson_ci95(norms, seeds_2b),
            "recovery_steps": mean_ci95(rec_steps_l) if rec_steps_l else None,
            "patch_end": mean_ci95(patch_end_l),
            "final_v": mean_ci95(v_end_l),
        }
        res_2b.append(entry)
        rec_s = f"{entry['recovery_steps']['mean']:.1f}±{entry['recovery_steps']['ci_half']:.1f}" if entry["recovery_steps"] else "inf"
        print(
            f"2B {label:<30} (k={kappa:.2f}): norm={entry['normalization']['rate_pct']:6.2f}% | "
            f"rec_steps={rec_s:<10} | V_end={entry['final_v']['mean']:.3f}"
        )
    results["exp2b_reconnection_sweep"] = res_2b

    out_path = ROOT / "eval" / "results" / "paper8_morphogenesis.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(f"\nWrote {out_path}")


if __name__ == "__main__":
    main()
