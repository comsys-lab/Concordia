"""Section 4 evaluation: Fig. 13 (training time), Fig. 14 (TPOT / TTFT), effective Tier 2 bandwidth, Fig. 15
(memory access breakdown) and Fig. 16 (time breakdown over the Tier 1 ratio).

  cd src
  python3 -m concordia_sim.experiments.sec4_evaluation [experiment.yaml ...] [--all] [--sweep] [--force]

experiment.yaml : training (*_train.yaml) and / or inference (*_infer.yaml) experiments
                  (default: llama31_405b_infer.yaml; --all = the eight workloads of Table 3)
--sweep         : additionally runs Tier 1 = 50 / 37.5 / 25 / 5 % (Fig. 15 / Fig. 16)

Architectures: hbm_only, utd, concordia_nc, concordia, ideal. Writes
output_files/total_results/sec4_evaluation.csv with one row per (experiment, Tier 1 ratio, metric, architecture):
  normalized_to_hbm_only          Fig. 13 (metric TRAIN) / Fig. 14 (TPOT, TTFT); experiment GEOMEAN = geometric mean
  time_vs_utd                     execution time relative to UTD
  t2_*_bw_accum_gbps, *_vs_utd    effective Tier 2 bandwidth (bytes / accumulated request latency)
  access_tier1 / access_tier2_*   Fig. 15: share of the off-chip memory accesses
  norm_compute ... norm_ftl       Fig. 16: time breakdown normalized to the HBM-only time
"""
import sys

from ..run import run_experiment
from .common import add_reference, geomean_rows, metric_rows, split_flags, write_csv

ARCHS = ["hbm_only", "utd", "concordia_nc", "concordia", "ideal"]
SWEEP = [0.5, 0.375, 0.25, 0.125, 0.05]
TABLE3 = [f"{m}_{p}.yaml" for p in ("train", "infer") for m in ("qwen25_32b", "qwen25_72b", "llama31_405b", "llama4_400b")]


def main(argv=None):
    pos, opts = split_flags(argv if argv is not None else sys.argv[1:], {"all": False, "sweep": False, "force": False})
    exps = TABLE3 if "all" in opts else (pos or ["llama31_405b_infer.yaml"])
    rows = []
    for path in exps:
        for exp, results in run_experiment(path, archs=ARCHS, tier1=SWEEP if "sweep" in opts else None,
                                           force="force" in opts):
            rows.extend(metric_rows(exp, results, ARCHS))
    add_reference(rows, "utd")
    rows.extend(geomean_rows(rows))
    write_csv("sec4_evaluation.csv", rows)
    for r in rows:
        if r["normalized_to_hbm_only"] is not None:
            print(f"{r['experiment']:22s} T1={r['tier1_ratio']:<6g} {r['metric']:5s} {r['arch']:13s} "
                  f"{r['normalized_to_hbm_only']:.3f}x HBM-only" + (f", {r['time_vs_utd']:.3f}x UTD" if r.get('time_vs_utd') else ""))


if __name__ == "__main__":
    main()
