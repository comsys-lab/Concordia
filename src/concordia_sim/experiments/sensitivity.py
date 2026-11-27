"""Section 4.2 sensitivity studies of the inference decode phase (TPOT).

  cd src
  python3 -m concordia_sim.experiments.sensitivity --seq-len    [lengths ...]  [--exp E.yaml] [--force]   # Fig. 17
  python3 -m concordia_sim.experiments.sensitivity --three-tier [ratios ...]   [--exp E.yaml] [--force]   # Table 5
  python3 -m concordia_sim.experiments.sensitivity --skew       [--exponent 1.2] [--seeds 1 2 3 4 5]
                                                               [--exp E.yaml] [--force]     # expert selection

Common options: --steps s0 s1 ... (decode steps to simulate; default: `sample_steps` of the workload),
                --layers n (simulation.layers_simulated).
Architectures: hbm_only, utd, concordia, ideal.

--seq-len (Fig. 17, default experiment llama31_405b_infer.yaml, lengths 65536 131072 262144 524288 1048576):
    input sequence length of the decode phase; the output length stays as configured (8,192). Tier 1 keeps the
    default capacity (tier1_ratio x off-chip capacity) and only Tier 2 grows: its capacity is set so that the
    data that does not fit in Tier 1 fills at most `mqsim.max_occupancy` of the SSDs (never below the default).
    TPOT is normalized to UTD at the first length. -> output_files/total_results/fig17_sequence_length.csv
--three-tier (Table 5, default experiment llama31_405b_infer.yaml, ratios 0 1 2 3):
    host memory of k x the Tier 1 capacity between HBM and the SSDs (system YAML `memory.host_memory`); the SSD
    tier holds the remaining capacity. TPOT normalized to the HBM-only system.
    -> output_files/total_results/table5_three_tier.csv
--skew (default experiment llama4_400b_infer.yaml):
    Zipfian expert selection (workload `moe_routing`), with an independent expert popularity per layer, averaged
    over the seeds, next to the uniformly random selection of the default setup.
    -> output_files/total_results/expert_skew.csv
"""
import sys

from ..core.config import GB, load_experiment
from ..core.model_graph import footprint_bytes
from ..core import report
from ..run import run_experiment
from .common import split_flags, write_csv

ARCHS = ["hbm_only", "utd", "concordia", "ideal"]
SEQ_LENS = [65536, 131072, 262144, 524288, 1048576]
HOST_RATIOS = [0, 1, 2, 3]


def base_overrides(opts):
    ov = {}
    if opts.get("steps"):
        ov.setdefault("workload_overrides", {}).setdefault("phases", {})["decode"] = {
            "sample_steps": [int(s) for s in opts["steps"]]}
    if opts.get("layers"):
        ov.setdefault("simulation", {})["layers_simulated"] = int(opts["layers"][0])
    return ov


def merge(a, b):
    out = dict(a)
    for k, v in b.items():
        out[k] = merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else v
    return out


def tpot(path, overrides, force):
    """{arch: (TPOT seconds, steady state reached)} of the decode phase, and the experiment."""
    (exp, results), = run_experiment(path, archs=ARCHS, phases=["decode"], force=force, overrides=overrides)
    agg = report.aggregated(results)
    return {a: (agg[("TPOT", a)]["time_s"], agg[("TPOT", a)]["steady_state_reached"]) for a in ARCHS}, exp


def name_of(path, overrides):
    return load_experiment(path, overrides).name


def seq_len(path, lens, opts):
    rows, ref = [], None
    base = name_of(path, None)
    for n in lens:
        ov = merge(base_overrides(opts), {"workload_overrides": {"phases": {"decode": {"input_len": n}}}})
        e = load_experiment(path, ov)
        default_len = load_experiment(path).workload["phases"]["decode"]["input_len"]
        if n != default_len or base_overrides(opts):
            ov["name"] = f"{base}@in{n}" + ("_custom" if base_overrides(opts) else "")
        # expand only Tier 2: the data beyond Tier 1 must fit into the SSDs
        cap = e.memory["offchip_capacity_gb"] * GB
        need = (footprint_bytes(e, "decode") - e.tier1_ratio * cap) / float(e.exp.get("mqsim", {}).get("max_occupancy", 0.85))
        t2 = max((1 - e.tier1_ratio) * cap, need)
        if t2 > (1 - e.tier1_ratio) * cap:
            ov = merge(ov, {"system_overrides": {"memory": {"tier2": {"capacity_gb": t2 / GB}}}})
        res, exp = tpot(path, ov, "force" in opts)
        ref = ref or res["utd"][0]
        for a in ARCHS:
            rows.append({"input_len": n, "arch": a, "tpot_s": res[a][0], "normalized_to_utd_at_first_len": res[a][0] / ref,
                         "normalized_to_hbm_only": res[a][0] / res["hbm_only"][0],
                         "tier2_capacity_gb": t2 / GB, "steady_state_reached": res[a][1]})
    write_csv("fig17_sequence_length.csv", rows)
    return rows


def three_tier(path, ratios, opts):
    rows = []
    base = name_of(path, None)
    for k in ratios:
        ov = base_overrides(opts)
        if k > 0:
            ov = merge(ov, {"system_overrides": {"memory": {"host_memory": {"ratio_to_tier1": k}}}})
        if k > 0 or ov:
            ov["name"] = f"{base}@host{k:g}x" + ("_custom" if base_overrides(opts) else "")
        res, exp = tpot(path, ov, "force" in opts)
        for a in ARCHS:
            rows.append({"host_mem_to_hbm": k, "arch": a, "tpot_s": res[a][0],
                         "normalized_to_hbm_only": res[a][0] / res["hbm_only"][0], "steady_state_reached": res[a][1]})
    write_csv("table5_three_tier.csv", rows)
    return rows


def skew(path, opts):
    rows = []
    base = name_of(path, None)
    s = float((opts.get("exponent") or [1.2])[0])
    seeds = [int(x) for x in (opts.get("seeds") or [1, 2, 3, 4, 5])]
    runs = {"uniform": [], f"zipf_{s:g}": []}
    ov0 = base_overrides(opts)
    if ov0:
        ov0["name"] = f"{base}@uniform_custom"
    runs["uniform"].append(tpot(path, ov0, "force" in opts)[0])
    for seed in seeds:
        ov = merge(base_overrides(opts), {"seed": seed, "name": f"{base}@zipf{s:g}_seed{seed}" + ("_custom" if base_overrides(opts) else ""),
                                          "workload_overrides": {"moe_routing": {"distribution": "zipf", "exponent": s}}})
        runs[f"zipf_{s:g}"].append(tpot(path, ov, "force" in opts)[0])
    for sel, rs in runs.items():
        mean = {a: sum(r[a][0] for r in rs) / len(rs) for a in ARCHS}
        for a in ARCHS:
            rows.append({"expert_selection": sel, "runs": len(rs), "arch": a, "tpot_s": mean[a],
                         "normalized_to_hbm_only": mean[a] / mean["hbm_only"], "tpot_vs_utd": mean[a] / mean["utd"],
                         "tpot_vs_ideal": mean[a] / mean["ideal"],
                         "steady_state_reached": all(r[a][1] for r in rs)})
    write_csv("expert_skew.csv", rows)
    return rows


def main(argv=None):
    pos, opts = split_flags(argv if argv is not None else sys.argv[1:],
                            {"seq-len": True, "three-tier": True, "skew": False, "exp": True, "steps": True,
                             "layers": True, "exponent": True, "seeds": True, "force": False})
    exp = (opts.get("exp") or [None])[0]
    if "seq-len" in opts:
        seq_len(exp or "llama31_405b_infer.yaml", [int(x) for x in opts["seq-len"]] or SEQ_LENS, opts)
    elif "three-tier" in opts:
        three_tier(exp or "llama31_405b_infer.yaml", [float(x) for x in opts["three-tier"]] or HOST_RATIOS, opts)
    elif "skew" in opts:
        skew(exp or "llama4_400b_infer.yaml", opts)
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    main()
