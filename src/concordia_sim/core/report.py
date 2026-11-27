"""Result files (output_files/total_results/<experiment>/): results.json (all details) + summary.csv."""
import csv
import json
import os

FIELDS = ["window", "phase", "tier1_ratio", "arch", "time_s", "normalized_to_hbm_only", "compute_s", "non_gemm_s",
          "data_access_s", "inter_chip_s", "gc_s", "ftl_s",
          "t2_read_bw_gbps", "t2_write_bw_gbps", "t2_read_bw_accum_gbps", "t2_write_bw_accum_gbps",
          "flash_user_reads", "flash_user_writes", "flash_mapping_writes", "flash_gc_reads", "flash_gc_writes",
          "bypass_reads", "preexec_writes", "tier2_hot_fraction_of_offchip", "steady_state_reached"]


def _row(res, arch, r, hbm_time):
    m = (r.get("mqsim") or {}).get("full") or (r.get("mqsim") or {}).get("ideal") or {}
    ftl = m.get("ftl", {})
    t = r.get("time")
    return {
        "window": res["window"], "phase": res["phase"], "tier1_ratio": res["tier1_ratio"], "arch": arch,
        "time_s": t, "normalized_to_hbm_only": (t / hbm_time) if (t and hbm_time) else None,
        "compute_s": r.get("compute"), "non_gemm_s": r.get("non_gemm"), "data_access_s": r.get("data_access"), "inter_chip_s": r.get("inter_chip"),
        "gc_s": r.get("gc"), "ftl_s": r.get("ftl"),
        "t2_read_bw_accum_gbps": m.get("read_bw_accum_gbps_chip"), "t2_write_bw_accum_gbps": m.get("write_bw_accum_gbps_chip"),
        "t2_read_bw_gbps": m.get("read_bw_busy_gbps_chip"), "t2_write_bw_gbps": m.get("write_bw_busy_gbps_chip"),
        "flash_user_reads": ftl.get("flash_user_reads"), "flash_user_writes": ftl.get("flash_user_writes"),
        "flash_mapping_writes": ftl.get("flash_mapping_writes"), "flash_gc_reads": ftl.get("flash_gc_reads"),
        "flash_gc_writes": ftl.get("flash_gc_writes"), "bypass_reads": ftl.get("bypass_reads"),
        "preexec_writes": ftl.get("preexec_writes"),
        "tier2_hot_fraction_of_offchip": (res.get("tier_stats") or {}).get("tier2_hot_fraction_of_offchip"),
        "steady_state_reached": m.get("steady_state_reached"),
    }


def summary_rows(results):
    """Rows of summary.csv: one per (window, arch) followed by the aggregated TTFT / TPOT / TRAIN rows."""
    rows = []
    agg = {}
    for res in results:
        hbm = res["archs"].get("hbm_only", {}).get("time")
        for arch, r in res["archs"].items():
            row = _row(res, arch, r, hbm)
            rows.append(row)
            row = dict(row, _repeat=res.get("repeat", 1), _weight=res.get("weight"))
            key = ({"prefill": "TTFT", "train": "TRAIN"}.get(res["phase"], "TPOT"), arch)
            agg.setdefault(key, []).append(row)
    # aggregated metrics: TTFT (prefill) and TPOT (mean over the sampled decode steps)
    for (metric, arch), rs in agg.items():
        n = len(rs)

        def mean(k):
            vals = [(x[k], x.get("_weight")) for x in rs if isinstance(x[k], (int, float))]
            if not vals:
                return None
            if all(w is not None for _, w in vals):   # sampled prefill chunks: trapezoidal weights
                return sum(v * w for v, w in vals) / sum(w for _, w in vals)
            return sum(v for v, _ in vals) / len(vals)
        row = {k: mean(k) for k in FIELDS if k not in ("window", "phase", "arch", "steady_state_reached")}
        rep = rs[0].get("_repeat", 1)
        if rep > 1:   # chunked prefill: TTFT = number of chunks x mean of the sampled chunks
            for k in ("time_s", "compute_s", "non_gemm_s", "data_access_s", "inter_chip_s", "gc_s", "ftl_s"):
                if row[k] is not None:
                    row[k] *= rep
        label = f"{metric}({rep} chunks, mean of {n})" if rep > 1 else f"{metric}(mean of {n})"
        row.update({"window": label, "phase": metric, "arch": arch,
                    "steady_state_reached": all(x["steady_state_reached"] in (True, None) for x in rs)})
        hb = [x for (m2, a2), xs in agg.items() if m2 == metric and a2 == "hbm_only" for x in xs]
        if hb and row["time_s"]:
            if all(x.get("_weight") is not None for x in hb):
                hbm_mean = rep * sum(x["time_s"] * x["_weight"] for x in hb) / sum(x["_weight"] for x in hb)
            else:
                hbm_mean = rep * sum(x["time_s"] for x in hb) / len(hb)
            row["normalized_to_hbm_only"] = row["time_s"] / hbm_mean
        rows.append(row)
    return rows


def aggregated(results):
    """{(metric, arch): row} of the aggregated rows; metric = TTFT | TPOT | TRAIN."""
    return {(r["phase"], r["arch"]): r for r in summary_rows(results) if r["phase"] in ("TTFT", "TPOT", "TRAIN")}


def write(exp, results):
    out = exp.output_dir("total_results")
    with open(os.path.join(out, "results.json"), "w") as f:
        json.dump({"experiment": exp.name, "tier1_ratio": exp.tier1_ratio, "windows": results}, f, indent=1,
                  default=str)
    rows = summary_rows(results)
    with open(os.path.join(out, "summary.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        for r in rows:
            w.writerow(r)
    return [os.path.join(out, "results.json"), os.path.join(out, "summary.csv")]
