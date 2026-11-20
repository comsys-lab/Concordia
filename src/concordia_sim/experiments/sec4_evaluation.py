"""Section 4 evaluation for Llama 3.1 inference (Fig. 14 TPOT/TTFT, effective Tier 2 bandwidth, Fig. 15, Fig. 16).

  cd /home/jy/concordia/src
  python3 -m concordia_sim.experiments.sec4_evaluation [experiment.yaml] [--sweep]

Default: Tier 1 = 12.5 %, archs hbm_only / concordia_nc / concordia / ideal (+ baseline for reference; the
prior work UTD is not modeled). --sweep additionally runs Tier 1 = 50 ... 5 % (Fig. 15/16 style).
Writes output_files/total_results/sec4_<experiment>.csv.
"""
import csv
import os
import sys

from ..core.config import OUTPUT_DIR
from ..run import run_experiment

ARCHS = ["hbm_only", "baseline", "concordia_nc", "concordia", "ideal"]


def main(argv=None):
    argv = argv if argv is not None else sys.argv[1:]
    sweep = "--sweep" in argv
    argv = [a for a in argv if a != "--sweep"]
    exp_path = argv[0] if argv else "llama31_405b_infer.yaml"
    ratios = [0.5, 0.375, 0.25, 0.125, 0.05] if sweep else None
    results = run_experiment(exp_path, archs=ARCHS, tier1=ratios)
    rows = []
    for exp, windows in results:
        agg = {}
        for w in windows:
            metric = "TTFT" if w["phase"] == "prefill" else "TPOT"
            for arch, r in w["archs"].items():
                a = agg.setdefault((metric, arch), {"n": 0, "time": 0.0, "ftl": 0.0, "gc": 0.0, "bw_r": [], "bw_w": [],
                                                   "bypass": 0, "preexec": 0, "user_r": 0, "user_w": 0})
                a["n"] += 1
                a["time"] += r["time"]
                a["ftl"] += r.get("ftl") or 0.0
                a["gc"] += r.get("gc") or 0.0
                full = (r.get("mqsim") or {}).get("full") or {}
                if full.get("read_bw_accum_gbps_chip"):
                    a["bw_r"].append(full["read_bw_accum_gbps_chip"])
                    a["bw_w"].append(full["write_bw_accum_gbps_chip"])
                ftl = full.get("ftl", {})
                for k, fk in [("bypass", "bypass_reads"), ("preexec", "preexec_writes"),
                              ("user_r", "flash_user_reads"), ("user_w", "flash_user_writes")]:
                    a[k] += ftl.get(fk, 0)
        for (metric, arch), a in agg.items():
            hbm = agg[(metric, "hbm_only")]["time"] / agg[(metric, "hbm_only")]["n"]
            t = a["time"] / a["n"]
            rows.append({
                "tier1_ratio": exp.tier1_ratio, "metric": metric, "arch": arch, "time_s": t,
                "normalized_to_hbm_only": t / hbm, "ftl_s": a["ftl"] / a["n"], "gc_s": a["gc"] / a["n"],
                "t2_read_bw_accum_gbps": sum(a["bw_r"]) / len(a["bw_r"]) if a["bw_r"] else None,
                "t2_write_bw_accum_gbps": sum(a["bw_w"]) / len(a["bw_w"]) if a["bw_w"] else None,
                # Fig. 15 style: share of Tier 2 flash reads/writes whose FTL overhead is mitigated
                "ftl_mitigated_reads": a["bypass"] / a["user_r"] if a["user_r"] else None,
                "ftl_mitigated_writes": a["preexec"] / a["user_w"] if a["user_w"] else None,
            })
    name = os.path.splitext(os.path.basename(exp_path))[0]
    out = os.path.join(OUTPUT_DIR, "total_results", f"sec4_{name}.csv")
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(out)


if __name__ == "__main__":
    main()
