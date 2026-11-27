"""Shared helpers of the experiment scripts."""
import csv
import math
import os

from ..core import report
from ..core.config import GB, KB, OUTPUT_DIR

BREAKDOWN = ("compute_s", "data_access_s", "inter_chip_s", "gc_s", "ftl_s")


def split_flags(argv, flags):
    """Split argv into (positional arguments, {flag: True | [values]}). flags: {name: takes_values}."""
    pos, opts, cur = [], {}, None
    for a in argv:
        if a.startswith("--"):
            if a[2:] not in flags:
                raise SystemExit(f"unknown option {a}")
            cur = a[2:] if flags[a[2:]] else None
            opts[a[2:]] = [] if flags[a[2:]] else True
        elif cur:
            opts[cur].append(a)
        else:
            pos.append(a)
    return pos, opts


def geomean(xs):
    xs = [x for x in xs if x]
    return math.exp(sum(math.log(x) for x in xs) / len(xs)) if xs else None


def write_csv(fname, rows):
    out = os.path.join(OUTPUT_DIR, "total_results", fname)
    fields = []
    for r in rows:
        fields.extend(k for k in r if k not in fields)
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    print(out)
    return out


def metric_rows(exp, results, archs, label=None):
    """Aggregated TTFT / TPOT / TRAIN rows of one run with the breakdown normalized to the HBM-only time."""
    agg = report.aggregated(results)
    rows = []
    for (metric, arch), r in agg.items():
        if arch not in archs:
            continue
        hbm = (agg.get((metric, "hbm_only")) or {}).get("time_s")
        row = {"experiment": label or exp.name.split("@")[0], "tier1_ratio": exp.tier1_ratio, "metric": metric,
               "arch": arch, "time_s": r["time_s"], "normalized_to_hbm_only": r["normalized_to_hbm_only"]}
        for k in BREAKDOWN:
            row["norm_" + k[:-2]] = (r[k] / hbm) if (hbm and r.get(k) is not None) else None
        row.update({"t2_read_bw_accum_gbps": r["t2_read_bw_accum_gbps"],
                    "t2_write_bw_accum_gbps": r["t2_write_bw_accum_gbps"],
                    "steady_state_reached": r["steady_state_reached"]})
        row.update(access_breakdown(exp, results, metric, arch))
        rows.append(row)
    return rows


def access_breakdown(exp, results, metric, arch):
    """Fig. 15: off-chip memory accesses (bytes, including migration) served by Tier 1, by Tier 2 with the
    conventional FTL path (FTL exposed) and by Tier 2 with PPN-direct reads / pre-executed writes (FTL mitigated)."""
    phase = {"TTFT": "prefill", "TPOT": "decode", "TRAIN": "train"}[metric]
    unit = float(exp.tier2.get("lpn_unit_kb", 16)) * KB
    t1 = exposed = mitigated = 0.0
    for res in results:
        r = res["archs"].get(arch)
        if res["phase"] != phase or not r or "trace" not in r:
            continue
        t1 += (res.get("tier_stats") or {}).get("tier1_access_gb", 0.0) * GB
        for key, c in r["trace"]["cmd_counts"].items():
            kind, flags = key.split("_")[0], int(key.rsplit("flags", 1)[1])
            if kind == "R":
                if flags & 0x1:
                    mitigated += c["units"] * unit
                else:
                    exposed += c["units"] * unit
            elif kind == "W":
                if flags == 0x3:
                    mitigated += c["units"] * unit
                else:
                    exposed += c["units"] * unit
    tot = t1 + exposed + mitigated
    if tot <= 0:
        return {}
    return {"access_tier1": t1 / tot, "access_tier2_ftl_exposed": exposed / tot,
            "access_tier2_ftl_mitigated": mitigated / tot}


def add_reference(rows, ref_arch="utd"):
    """Adds the execution time and the effective Tier 2 bandwidth relative to the reference architecture."""
    ref = {(r["experiment"], r["tier1_ratio"], r["metric"]): r for r in rows if r["arch"] == ref_arch}
    for r in rows:
        u = ref.get((r["experiment"], r["tier1_ratio"], r["metric"]))
        if not u:
            continue
        r[f"time_vs_{ref_arch}"] = r["time_s"] / u["time_s"] if u["time_s"] else None
        for k in ("read", "write"):
            a, b = r.get(f"t2_{k}_bw_accum_gbps"), u.get(f"t2_{k}_bw_accum_gbps")
            r[f"t2_{k}_bw_vs_{ref_arch}"] = (a / b) if (a and b) else None
    return rows


def geomean_rows(rows, key="normalized_to_hbm_only"):
    """GEOMEAN over the experiments for every (tier1_ratio, metric, arch)."""
    groups = {}
    for r in rows:
        groups.setdefault((r["tier1_ratio"], r["metric"], r["arch"]), []).append(r)
    out = []
    for (ratio, metric, arch), rs in groups.items():
        if len({r["experiment"] for r in rs}) < 2:
            continue
        out.append({"experiment": "GEOMEAN", "tier1_ratio": ratio, "metric": metric, "arch": arch,
                    key: geomean([r[key] for r in rs]),
                    "time_vs_utd": geomean([r.get("time_vs_utd") for r in rs])})
    return out


def end_to_end(exp, results, arch):
    """Execution time of one training iteration, or end-to-end latency of one inference request
    (TTFT + output tokens x TPOT; a phase that was not run is left out)."""
    agg = report.aggregated(results)
    if ("TRAIN", arch) in agg:
        return agg[("TRAIN", arch)]["time_s"]
    t = 0.0
    if ("TTFT", arch) in agg:
        t += agg[("TTFT", arch)]["time_s"]
    if ("TPOT", arch) in agg:
        t += agg[("TPOT", arch)]["time_s"] * int(exp.workload["phases"]["decode"]["output_len"])
    return t
