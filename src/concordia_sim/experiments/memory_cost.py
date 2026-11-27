"""Memory system cost and power: Fig. 1 (cost / execution time tradeoff) and Table 4.

  cd src
  python3 -m concordia_sim.experiments.memory_cost --fig1   [--train T.yaml] [--infer I.yaml] [--ratios ...] [--force]
  python3 -m concordia_sim.experiments.memory_cost --table4 [--train T.yaml] [--infer I.yaml] [--ratios ...] [--force]

Defaults: llama31_405b_train.yaml and llama31_405b_infer.yaml (pass `--train` / `--infer` without a file to skip one).

--fig1   : Section 2.1. The Section 2 baseline (Belady's placement with proactive migration, conventional FTL) at
           HBM-to-total capacity ratios of 75 / 50 / 25 / 10 / 5 %. Reports the execution time normalized to the
           HBM-only system and the memory system cost per GB. -> output_files/total_results/fig1_memory_cost.csv
--table4 : Section 4.2. Sweeps the Tier 1 ratio for UTD and Concordia and reports, per architecture, the smallest
           Tier 1 ratio whose performance is within 3 % of the HBM-only system, with the cost per GB and the memory
           system power per chip at that ratio. -> output_files/total_results/table4_cost_power.csv
           The sweep is a grid (--ratios, default 87.5 ... 25 %): `min_ratio_grid` is the smallest grid point that
           meets the target and that is not followed by a smaller one that misses it; `min_ratio` interpolates
           linearly between that point and the next smaller one.

Cost per GB   = r x HBM $/GB + (1 - r) x SSD $/GB                     (r = Tier 1 share of the capacity)
Power per chip = r x HBM stacks x W per stack + (1 - r) x SSDs x W per SSD;  HBM-only: HBM stacks x W per stack
(system YAML `memory.cost_per_gb`, `memory.power_w`; Section 4.2: 30 W per HBM stack, 20 W per SSD).
Inference performance is the end-to-end latency of a request, TTFT + output tokens x TPOT.
"""
import sys

from ..core.config import load_experiment
from ..run import run_experiment
from .common import end_to_end, split_flags, write_csv

FIG1_RATIOS = [0.75, 0.5, 0.25, 0.10, 0.05]
TABLE4_RATIOS = [0.875, 0.75, 0.625, 0.5, 0.375, 0.25]
TARGET = 1.03


def cost_per_gb(exp, r):
    c = exp.memory.get("cost_per_gb", {"hbm": 15.0, "ssd": 0.3})
    return r * c["hbm"] + (1 - r) * c["ssd"]


def power_per_chip(exp, r):
    p = exp.memory.get("power_w", {"hbm_stack": 30.0, "ssd": 20.0})
    hbm = exp.memory["tier1"]["stacks"] * p["hbm_stack"]
    ssd = 0.0 if r >= 1 else exp.tier2["ssd_per_chip"] * p["ssd"]
    return r * hbm + (1 - r) * ssd


def sweep(path, archs, ratios, force):
    """{arch: {ratio: execution time normalized to HBM-only}} and the experiment."""
    out, exp0 = {}, None
    for exp, results in run_experiment(path, archs=["hbm_only"] + archs, tier1=ratios, force=force):
        exp0 = exp0 or exp
        hbm = end_to_end(exp, results, "hbm_only")
        for a in archs:
            out.setdefault(a, {})[exp.tier1_ratio] = end_to_end(exp, results, a) / hbm
    return out, exp0


def min_ratio(norm, target=TARGET):
    """Smallest Tier 1 ratio that meets the target: (grid point, interpolated value) or (None, None)."""
    rs = sorted(norm, reverse=True)
    ok = None
    for r in rs:
        if norm[r] > target:
            break
        ok = r
    if ok is None:
        return None, None
    below = [r for r in rs if r < ok]
    if not below:
        return ok, ok
    lo = below[0]   # misses the target
    frac = (target - norm[ok]) / (norm[lo] - norm[ok]) if norm[lo] > norm[ok] else 0.0
    return ok, ok - frac * (ok - lo)


def fig1(workloads, ratios, force):
    rows = []
    for kind, path in workloads:
        norm, exp = sweep(path, ["baseline"], ratios, force)
        rows.append({"workload": kind, "experiment": exp.name.split("@")[0], "hbm_ratio": 1.0,
                     "cost_per_gb": cost_per_gb(exp, 1.0), "normalized_execution_time": 1.0})
        for r in sorted(norm["baseline"], reverse=True):
            rows.append({"workload": kind, "experiment": exp.name.split("@")[0], "hbm_ratio": r,
                         "cost_per_gb": cost_per_gb(exp, r), "normalized_execution_time": norm["baseline"][r]})
    write_csv("fig1_memory_cost.csv", rows)
    return rows


def table4(workloads, ratios, force):
    rows = []
    for kind, path in workloads:
        norm, exp = sweep(path, ["utd", "concordia"], ratios, force)
        name = exp.name.split("@")[0]
        rows.append({"workload": kind, "experiment": name, "arch": "hbm_only", "min_ratio_grid": 1.0, "min_ratio": 1.0,
                     "hbm_portion_pct": 100.0, "cost_per_gb": cost_per_gb(exp, 1.0),
                     "power_per_chip_w": power_per_chip(exp, 1.0)})
        for a in ("utd", "concordia"):
            grid, r = min_ratio(norm[a])
            row = {"workload": kind, "experiment": name, "arch": a, "min_ratio_grid": grid, "min_ratio": r}
            if r is not None:
                row.update({"hbm_portion_pct": 100 * r, "cost_per_gb": cost_per_gb(exp, r),
                            "power_per_chip_w": power_per_chip(exp, r)})
            row.update({f"norm_time@{x:g}": norm[a][x] for x in sorted(norm[a], reverse=True)})
            rows.append(row)
    write_csv("table4_cost_power.csv", rows)
    return rows


def main(argv=None):
    pos, opts = split_flags(argv if argv is not None else sys.argv[1:],
                            {"fig1": False, "table4": False, "train": True, "infer": True, "ratios": True, "force": False})
    train = opts.get("train", ["llama31_405b_train.yaml"])
    infer = opts.get("infer", ["llama31_405b_infer.yaml"])
    workloads = [("training", p) for p in train] + [("inference", p) for p in infer]
    ratios = [float(x) for x in opts.get("ratios", [])] or None
    if "fig1" not in opts and "table4" not in opts:
        raise SystemExit(__doc__)
    if "fig1" in opts:
        fig1(workloads, ratios or FIG1_RATIOS, "force" in opts)
    if "table4" in opts:
        table4(workloads, ratios or TABLE4_RATIOS, "force" in opts)


if __name__ == "__main__":
    main()
