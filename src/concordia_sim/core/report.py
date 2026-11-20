"""Result files (output_files/total_results/<experiment>/): results.json (all details) + summary.csv."""
import csv
import json
import os

FIELDS = ["window", "phase", "tier1_ratio", "arch", "time_s", "normalized_to_hbm_only", "compute_s", "data_access_s",
          "inter_chip_s", "gc_s", "ftl_s",
          "t2_read_bw_accum_gbps", "t2_write_bw_accum_gbps", "t2_read_bw_span_gbps", "t2_write_bw_span_gbps",
          "flash_user_reads", "flash_user_writes", "flash_mapping_writes", "flash_gc_reads", "flash_gc_writes",
          "bypass_reads", "preexec_writes", "tier2_hot_fraction_of_offchip", "steady_state_reached"]


def _row(res, arch, r, hbm_time):
    m = (r.get("mqsim") or {}).get("full") or (r.get("mqsim") or {}).get("ideal") or {}
    ftl = m.get("ftl", {})
    t = r.get("time")
    return {
        "window": res["window"], "phase": res["phase"], "tier1_ratio": res["tier1_ratio"], "arch": arch,
        "time_s": t, "normalized_to_hbm_only": (t / hbm_time) if (t and hbm_time) else None,
        "compute_s": r.get("compute"), "data_access_s": r.get("data_access"), "inter_chip_s": r.get("inter_chip"),
        "gc_s": r.get("gc"), "ftl_s": r.get("ftl"),
        "t2_read_bw_accum_gbps": m.get("read_bw_accum_gbps_chip"), "t2_write_bw_accum_gbps": m.get("write_bw_accum_gbps_chip"),
        "t2_read_bw_span_gbps": m.get("read_bw_span_gbps_chip"), "t2_write_bw_span_gbps": m.get("write_bw_span_gbps_chip"),
        "flash_user_reads": ftl.get("flash_user_reads"), "flash_user_writes": ftl.get("flash_user_writes"),
        "flash_mapping_writes": ftl.get("flash_mapping_writes"), "flash_gc_reads": ftl.get("flash_gc_reads"),
        "flash_gc_writes": ftl.get("flash_gc_writes"), "bypass_reads": ftl.get("bypass_reads"),
        "preexec_writes": ftl.get("preexec_writes"),
        "tier2_hot_fraction_of_offchip": (res.get("tier_stats") or {}).get("tier2_hot_fraction_of_offchip"),
        "steady_state_reached": m.get("steady_state_reached"),
    }


def write(exp, results):
    out = exp.output_dir("total_results")
    with open(os.path.join(out, "results.json"), "w") as f:
        json.dump({"experiment": exp.name, "tier1_ratio": exp.tier1_ratio, "windows": results}, f, indent=1,
                  default=str)
    rows = []
    agg = {}
    for res in results:
        hbm = res["archs"].get("hbm_only", {}).get("time")
        for arch, r in res["archs"].items():
            row = _row(res, arch, r, hbm)
            rows.append(row)
            key = ("TTFT" if res["phase"] == "prefill" else "TPOT", arch)
            agg.setdefault(key, []).append(row)
    # aggregated metrics: TTFT (prefill) and TPOT (mean over the sampled decode steps)
    for (metric, arch), rs in agg.items():
        n = len(rs)

        def mean(k):
            vals = [x[k] for x in rs if isinstance(x[k], (int, float))]
            return sum(vals) / len(vals) if vals else None
        row = {k: mean(k) for k in FIELDS if k not in ("window", "phase", "arch", "steady_state_reached")}
        row.update({"window": f"{metric}(mean of {n})", "phase": metric, "arch": arch,
                    "steady_state_reached": all(x["steady_state_reached"] in (True, None) for x in rs)})
        hb = [x for (m2, a2), xs in agg.items() if m2 == metric and a2 == "hbm_only" for x in xs]
        if hb and row["time_s"]:
            hbm_mean = sum(x["time_s"] for x in hb) / len(hb)
            row["normalized_to_hbm_only"] = row["time_s"] / hbm_mean
        rows.append(row)
    with open(os.path.join(out, "summary.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        for r in rows:
            w.writerow(r)
    return [os.path.join(out, "results.json"), os.path.join(out, "summary.csv")]
