"""Section 2 analysis (Fig. 3, 5, 6 and the effective-bandwidth comparison) for Llama 3.1 inference.

  cd /home/jy/concordia/src
  python3 -m concordia_sim.experiments.sec2_motivation [experiment.yaml]

Sweeps Tier 1 = 50 / 37.5 / 25 / 12.5 / 5 % with hbm_only, baseline (Default LPNs), baseline_contig
(Contiguous LPNs) and ideal, and writes output_files/total_results/sec2_<experiment>.csv with
  * fig3 : fraction of Tier 2 accesses to hot data among all off-chip accesses
  * fig5 : TTFT / TPOT breakdown (compute, data access, inter-chip, GC, FTL) normalized to HBM-only
  * fig6 : flash transaction breakdown (user data / GC / translation page writes), Default vs Contiguous
  * bw   : effective Tier 2 read/write bandwidth (accumulated-latency definition) vs ideal FTL
"""
import csv
import os
import sys

from ..core.config import OUTPUT_DIR
from ..run import run_experiment

RATIOS = [0.5, 0.375, 0.25, 0.125, 0.05]
ARCHS = ["hbm_only", "baseline", "baseline_contig", "ideal"]


def main(argv=None):
    argv = argv if argv is not None else sys.argv[1:]
    exp_path = argv[0] if argv else "llama31_405b_infer.yaml"
    results = run_experiment(exp_path, archs=ARCHS, tier1=RATIOS)
    rows = []
    for exp, windows in results:
        for w in windows:
            hbm = w["archs"]["hbm_only"]["time"]
            ts = w.get("tier_stats", {})
            for arch in ARCHS:
                r = w["archs"].get(arch)
                if not r:
                    continue
                full = (r.get("mqsim") or {}).get("full") or (r.get("mqsim") or {}).get("ideal") or {}
                ftl = full.get("ftl", {})
                tot_tx = sum(ftl.get(k, 0) for k in ["flash_user_reads", "flash_user_writes", "flash_gc_reads",
                                                     "flash_gc_writes", "flash_mapping_writes", "flash_mapping_reads"])
                rows.append({
                    "tier1_ratio": exp.tier1_ratio, "window": w["window"], "arch": arch,
                    "fig3_tier2_hot_fraction": ts.get("tier2_hot_fraction_of_offchip"),
                    "norm_time": r["time"] / hbm if hbm else None,
                    "norm_compute": (r.get("compute") or 0) / hbm, "norm_data_access": (r.get("data_access") or 0) / hbm,
                    "norm_inter_chip": (r.get("inter_chip") or 0) / hbm, "norm_gc": (r.get("gc") or 0) / hbm,
                    "norm_ftl": (r.get("ftl") or 0) / hbm,
                    "fig6_data_tx": (ftl.get("flash_user_reads", 0) + ftl.get("flash_user_writes", 0)) / tot_tx if tot_tx else None,
                    "fig6_gc_tx": (ftl.get("flash_gc_reads", 0) + ftl.get("flash_gc_writes", 0)) / tot_tx if tot_tx else None,
                    "fig6_ftl_tx": ftl.get("flash_mapping_writes", 0) / tot_tx if tot_tx else None,
                    "fig6_translation_page_writes": ftl.get("flash_mapping_writes"),
                    "bw_read_accum_gbps": full.get("read_bw_accum_gbps_chip"),
                    "bw_write_accum_gbps": full.get("write_bw_accum_gbps_chip"),
                })
    name = os.path.splitext(os.path.basename(exp_path))[0]
    out = os.path.join(OUTPUT_DIR, "total_results", f"sec2_{name}.csv")
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(out)


if __name__ == "__main__":
    main()
