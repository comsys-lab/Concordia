"""Concordia simulator pipeline (steps 1-9).

usage:
  cd /home/jy/concordia/src
  python3 -m concordia_sim.run run llama31_405b_infer.yaml [--archs ...] [--phases prefill decode]
                                                          [--tier1 0.125 0.05] [--force]
  python3 -m concordia_sim.run validate-scalesim llama31_405b_infer.yaml
"""
import argparse
import concurrent.futures as cf
import json
import os
import sys
import time

from .core import mqsim_runner, perf_model, report, tier_sim
from .core.config import GB, KB, load_experiment
from .core.model_graph import build_window, footprint_bytes
from .core.mqsim_trace import TraceBuilder
from .core.offchip_trace import AddressSpace, build_block_accesses, write_offchip_trace
from .core.scalesim_runner import ScaleSimRunner, validate
from .baseline.conventional_policy import ConventionalPolicy
from .concordia.concordia_policy import ConcordiaPolicy

# architecture -> (Tier 2 policy, MQSim mode used for its execution time)
ARCHS = {
    "hbm_only": (None, None),
    "baseline": ("conventional_default", "full"),          # Section 2 baseline (Default LPNs)
    "baseline_contig": ("conventional_contiguous", "full"),  # Section 2 'Contiguous' (Fig. 6)
    "ideal": ("conventional_default", "ideal"),             # no FTL overhead
    "concordia_nc": ("concordia_nc", "full"),               # Section 4 Concordia-NC
    "concordia": ("concordia", "full"),                     # Section 4 Concordia
}


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def make_policy(name, exp, n_units, units_per_block, block_units_fn, hot_units, window_type):
    seed = int(exp.exp.get("seed", 1))
    if name == "conventional_default":
        return ConventionalPolicy(exp, n_units, units_per_block, block_units_fn, "default", seed)
    if name == "conventional_contiguous":
        return ConventionalPolicy(exp, n_units, units_per_block, block_units_fn, "contiguous", seed)
    if name == "concordia":
        return ConcordiaPolicy(exp, n_units, units_per_block, block_units_fn, True, hot_units, window_type, seed)
    if name == "concordia_nc":
        return ConcordiaPolicy(exp, n_units, units_per_block, block_units_fn, False, hot_units, window_type, seed)
    raise ValueError(name)


def windows_of(exp, phases):
    out = []
    for ph in phases:
        if ph == "prefill":
            out.append(("prefill", None))
        else:
            for s in exp.workload["phases"]["decode"].get("sample_steps", [0]):
                out.append(("decode", int(s)))
    return out


def run_window(exp, phase, step, archs, ssr, force=False):
    tag = phase if phase == "prefill" else f"decode_step{step}"
    log(f"== window {tag} (Tier 1 = {exp.tier1_ratio:.3g}) ==")
    # ---------------- steps 1-2: SCALE-Sim ----------------
    w = build_window(exp, phase, step=step or 0)
    ssr.annotate_window(w)
    ssr.write_topology(w, tag)
    ssr.write_results(w, tag)
    ssr.save()
    base = perf_model.op_base_times(exp, w)
    timeline = perf_model.stall_free_timeline(base)
    scale = w.layers_total / w.layers_simulated
    # ---------------- step 3: off-chip access trace ----------------
    block_bytes = int(exp.sim.get("placement_unit_kb", 2048) * KB)
    unit_bytes = int(exp.tier2.get("lpn_unit_kb", 16) * KB)
    aspace = AddressSpace(w.tensors, block_bytes)
    write_offchip_trace(exp, w, timeline, tag)
    accesses = build_block_accesses(w, aspace)
    result = {"window": tag, "phase": phase, "step": step, "layers_simulated": w.layers_simulated,
              "layers_total": w.layers_total, "tier1_ratio": exp.tier1_ratio, "archs": {}}
    hbm = perf_model.hbm_only_time(exp, base)
    result["archs"]["hbm_only"] = {k: (v * scale if isinstance(v, float) else v) for k, v in hbm.items()}
    need_policies = {ARCHS[a][0] for a in archs if ARCHS[a][0]}
    if not need_policies:
        return result
    # ---------------- steps 4-5: tiered memory simulation ----------------
    ts = tier_sim.simulate(exp, w, aspace, accesses)
    log(f"tier sim: {ts['stats']}")
    result["tier_stats"] = ts["stats"]
    # ---------------- step 6: Tier 2 trace per policy ----------------
    tier2_cap = (1 - exp.tier1_ratio) * exp.memory["offchip_capacity_gb"] * GB
    n_units = int(tier2_cap // unit_bytes)
    n_ssd = int(exp.tier2["ssd_per_chip"])
    logical_per_ssd = tier2_cap / n_ssd
    fp = footprint_bytes(exp, phase)
    occupancy = min(float(exp.exp.get("mqsim", {}).get("max_occupancy", 0.85)),
                    max(0.05, (fp - exp.tier1_ratio * exp.memory["offchip_capacity_gb"] * GB) / tier2_cap))
    units_per_block = block_bytes // unit_bytes
    hot_units = 0
    builder_tmp = TraceBuilder(exp, aspace, None, unit_bytes)
    for b, info in enumerate(aspace.blocks):
        if info.hot:
            hot_units += builder_tmp.block_units(b)
    hot_units = min(2 * hot_units + 1024, n_units // 2)
    trace_dir = exp.input_dir("mqsim_trace")
    event_dir = exp.input_dir("concordia_trace")
    traces = {}
    for pname in sorted(need_policies):
        pol = make_policy(pname, exp, n_units, units_per_block, builder_tmp.block_units, hot_units, phase)
        tb = TraceBuilder(exp, aspace, pol, unit_bytes)
        cmds = tb.build(ts["events"], ts["initial_location"], timeline)
        tpath = os.path.join(trace_dir, f"{tag}.{pname}.trace")
        tstat = tb.write_mqsim_trace(cmds, tpath)
        tb.write_event_csv(cmds, os.path.join(event_dir, f"{tag}.{pname}.tier2_events.csv.gz"))
        t2_rw = [[0.0, 0.0] for _ in w.ops]
        for c in cmds:
            if c.kind == "R":
                t2_rw[c.op][0] += len(c.units) * unit_bytes
            elif c.kind == "W":
                t2_rw[c.op][1] += len(c.units) * unit_bytes
        traces[pname] = {"path": tpath, "stat": tstat, "t2_rw": t2_rw, "policy_stats": pol.stats(),
                         "cmd_counts": _cmd_counts(cmds, unit_bytes)}
        log(f"trace {pname}: {tstat['lines']} lines (SSD0), R {tstat['bytes']['R']/GB:.2f} GB, W {tstat['bytes']['W']/GB:.2f} GB")
    # ---------------- step 7: MQSim ----------------
    modes_cfg = exp.exp.get("mqsim", {}).get("modes", ["full", "ideal", "nogc"])
    jobs = {}
    for a in archs:
        pname, mode = ARCHS[a]
        if not pname:
            continue
        for m in set([mode] + [x for x in modes_cfg if x in ("ideal", "nogc")]):
            jobs[(pname, m)] = None
    work = exp.output_dir("mqsim_results")
    par = int(exp.exp.get("mqsim", {}).get("parallel", 4))
    timeout = exp.exp.get("mqsim", {}).get("timeout_s")
    with cf.ThreadPoolExecutor(max_workers=par) as ex:
        futs = {}
        for (pname, m) in jobs:
            tr = traces[pname]
            cache = os.path.join(work, f"{tag}.{pname}.{m}.summary.json")
            if (not force) and os.path.exists(cache) and os.path.getmtime(cache) > os.path.getmtime(tr["path"]):
                with open(cache) as f:
                    jobs[(pname, m)] = json.load(f)
                continue
            wbytes = tr["stat"]["bytes"]["W"]
            futs[ex.submit(mqsim_runner.run_window, exp, tr["path"], m, logical_per_ssd, occupancy, wbytes,
                           os.path.join(work, tag), timeout)] = (pname, m, cache)
            log(f"MQSim {pname}/{m} submitted")
        for fu in cf.as_completed(futs):
            pname, m, cache = futs[fu]
            s = fu.result()
            with open(cache, "w") as f:
                json.dump(s, f, indent=1)
            jobs[(pname, m)] = s
            log(f"MQSim {pname}/{m}: steady={s['steady_state_reached']} R span {s['read_bw_span_gbps_chip']} GB/s, "
                f"W span {s['write_bw_span_gbps_chip']} GB/s")
    # ---------------- steps 8-9: stall and execution time ----------------
    for a in archs:
        pname, mode = ARCHS[a]
        if not pname:
            continue
        tr = traces[pname]
        bws = {}
        for m in ("full", "ideal", "nogc"):
            s = jobs.get((pname, m))
            if s:
                bws[m] = (s["read_bw_span_gbps_chip"], s["write_bw_span_gbps_chip"])
        if mode == "ideal":  # the Ideal architecture: no FTL overhead
            bws = {k: v for k, v in bws.items() if k != "full"}
            bws["full"] = bws["ideal"]
        ev = perf_model.evaluate(exp, base, ts["t1_bytes"], tr["t2_rw"], bws)
        r = {k: (v * scale if isinstance(v, float) else v) for k, v in ev.items()}
        r["policy"] = pname
        used_modes = ("ideal", "nogc") if mode == "ideal" else ("full", "ideal", "nogc")
        r["mqsim"] = {m: jobs.get((pname, m)) for m in used_modes if jobs.get((pname, m))}
        r["trace"] = {"path": tr["path"], **tr["stat"], "cmd_counts": tr["cmd_counts"]}
        r["policy_stats"] = tr["policy_stats"]
        result["archs"][a] = r
    return result


def _cmd_counts(cmds, unit_bytes):
    out = {}
    for c in cmds:
        k = f"{c.kind}{'_hot' if c.hot else ''}_flags{c.flags}"
        d = out.setdefault(k, {"cmds": 0, "units": 0})
        d["cmds"] += 1
        d["units"] += len(c.units)
    return out


def run_experiment(path, archs=None, phases=None, tier1=None, force=False, overrides=None):
    exp0 = load_experiment(path, overrides)
    archs = archs or exp0.exp.get("archs", list(ARCHS))
    phases = phases or exp0.exp.get("phases", ["prefill", "decode"])
    ratios = tier1 or [exp0.tier1_ratio]
    all_results = []
    for ratio in ratios:
        exp = exp0 if len(ratios) == 1 and ratio == exp0.tier1_ratio else exp0.with_tier1_ratio(ratio)
        ssr = ScaleSimRunner(exp)
        results = []
        for phase, step in windows_of(exp, phases):
            results.append(run_window(exp, phase, step, archs, ssr, force))
        paths = report.write(exp, results)
        log(f"results: {paths}")
        all_results.append((exp, results))
    return all_results


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("experiment")
    r.add_argument("--archs", nargs="*")
    r.add_argument("--phases", nargs="*")
    r.add_argument("--tier1", nargs="*", type=float)
    r.add_argument("--force", action="store_true")
    v = sub.add_parser("validate-scalesim")
    v.add_argument("experiment")
    args = ap.parse_args(argv)
    if args.cmd == "run":
        run_experiment(args.experiment, args.archs, args.phases, args.tier1, args.force)
    else:
        exp = load_experiment(args.experiment)
        print("shape(M,K,N) | cycles analytical / scalesim | ifmap bytes a/s | filter bytes a/s")
        for shape, a, s in validate(exp):
            print(shape, "|", a["cycles"], "/", s["cycles"], "|", a["ifmap"], "/", s["ifmap"], "|",
                  a["filter"], "/", s["filter"])


if __name__ == "__main__":
    sys.exit(main())
