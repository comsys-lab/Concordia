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
import filecmp
import os
import sys
import time

from .core import mqsim_runner, perf_model, report, tier_sim
from .core.config import GB, KB, load_experiment
from .core.model_graph import build_window, footprint_bytes, prefill_chunk, prefill_chunks
from .core.mqsim_trace import TraceBuilder
from .core.train_graph import build_train_window, classify_hot, train_footprint_bytes
from .core.offchip_trace import AddressSpace, build_block_accesses, write_offchip_trace
from .core.scalesim_runner import ScaleSimRunner, validate
from .baseline.conventional_policy import ConventionalPolicy
from .baseline.utd_policy import UTDPolicy
from .concordia.concordia_policy import ConcordiaPolicy

# architecture -> (Tier 2 policy, MQSim mode used for its execution time)
ARCHS = {
    "hbm_only": (None, None),
    "baseline": ("conventional_default", "full"),          # Section 2 baseline (Default LPNs)
    "baseline_contig": ("conventional_contiguous", "full"),  # Section 2 'Contiguous' (Fig. 6)
    "utd": ("utd", "full"),                                 # Section 4 prior work (FlatFlash + DeepTM)
    "ideal": ("concordia", "ideal"),                        # no FTL overhead (contiguous LPN layout, IDEAL FTL)
    "concordia_nc": ("concordia_nc", "full"),               # Section 4 Concordia-NC
    "concordia": ("concordia", "full"),                     # Section 4 Concordia
}


PREFILL_SAMPLE_FRACTIONS = (0, 1 / 16, 1 / 8, 3 / 16, 1 / 4, 3 / 8, 1 / 2, 1)


def chunk_weights(samples):
    """Trapezoidal weights (sum = 1) of the sampled chunk indices for the mean over all chunks."""
    xs = sorted(samples)
    if len(xs) == 1 or xs[-1] == xs[0]:
        return {x: 1.0 / len(xs) for x in xs}
    w = {}
    for i, x in enumerate(xs):
        lo = xs[i - 1] if i > 0 else x
        hi = xs[i + 1] if i + 1 < len(xs) else x
        w[x] = (hi - lo) / 2 / (xs[-1] - xs[0])
    return w


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def make_policy(name, exp, n_units, units_per_block, block_units_fn, hot_units, window_type):
    seed = int(exp.exp.get("seed", 1))
    if name == "conventional_default":
        return ConventionalPolicy(exp, n_units, units_per_block, block_units_fn, "default", seed)
    if name == "conventional_contiguous":
        return ConventionalPolicy(exp, n_units, units_per_block, block_units_fn, "contiguous", seed)
    if name == "utd":
        return UTDPolicy(exp, n_units, units_per_block, block_units_fn, seed)
    if name == "concordia":
        return ConcordiaPolicy(exp, n_units, units_per_block, block_units_fn, True, hot_units, window_type, seed)
    if name == "concordia_nc":
        return ConcordiaPolicy(exp, n_units, units_per_block, block_units_fn, False, hot_units, window_type, seed)
    raise ValueError(name)


def windows_of(exp, phases):
    out = []
    for ph in phases:
        if ph == "train":       # one training iteration (forward + backward)
            out.append(("train", None))
        elif ph == "prefill":
            if prefill_chunk(exp):   # chunked prefill: sampled chunks, TTFT = number of chunks x weighted mean
                n = prefill_chunks(exp)
                samples = exp.workload["phases"]["prefill"].get("sample_chunks")
                if not samples:
                    # early chunks (short context, little attention work) are the memory-bound ones: sample them
                    # more densely
                    samples = [round(f * (n - 1)) for f in PREFILL_SAMPLE_FRACTIONS]
                out.extend(("prefill", int(c)) for c in sorted(set(samples)))
            else:
                out.append(("prefill", None))
        else:
            for s in exp.workload["phases"]["decode"].get("sample_steps", [0]):
                out.append(("decode", int(s)))
    return out


def run_window(exp, phase, step, archs, ssr, force=False):
    if phase == "train":
        tag = "train"
    elif phase == "prefill":
        tag = "prefill" if step is None else f"prefill_chunk{step}"
    else:
        tag = f"decode_step{step}"
    log(f"== window {tag} (Tier 1 = {exp.tier1_ratio:.3g}) ==")
    # ---------------- steps 1-2: SCALE-Sim ----------------
    if phase == "train":
        w = build_train_window(exp)
        ssr.annotate_window(w)
        counts = classify_hot(exp, w)   # hot data = accessed more than 5 times within a layer
        hot = sorted(n for n, t in w.tensors.items() if t.hot)
        log(f"hot tensors ({sum(w.tensors[n].size for n in hot) / GB:.1f} GB of "
            f"{sum(t.size for t in w.tensors.values()) / GB:.1f} GB): "
            + " ".join(f"{n}:{counts.get(n, 0)}" for n in hot if n.endswith("_L0") or "_L" not in n))
    else:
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
              "layers_total": w.layers_total, "tier1_ratio": exp.tier1_ratio, "archs": {},
              # windows per request: TTFT = repeat x mean of the sampled chunks (chunked prefill)
              "repeat": prefill_chunks(exp) if (phase == "prefill" and step is not None) else 1}
    hbm = perf_model.hbm_only_time(exp, base)
    result["archs"]["hbm_only"] = {k: (v * scale if isinstance(v, float) else v) for k, v in hbm.items()}
    need_policies = {ARCHS[a][0] for a in archs if ARCHS[a][0]}
    if not need_policies:
        return result
    # ---------------- steps 4-5: tiered memory simulation ----------------
    ts = tier_sim.simulate(exp, w, aspace, accesses)
    log(f"tier sim: {ts['stats']}")
    result["tier_stats"] = ts["stats"]
    # three-tier memory (HBM / host memory / SSD): the SSD tier sees the placement of Tier 1 + host memory; the
    # transfers between Tier 1 and the host memory are timed with the host memory bandwidth
    host = tier_sim.host_memory(exp)
    host_xfers, bw_host, fast_ratio = [], None, exp.tier1_ratio
    ts_t1 = ts
    if host:
        ts = tier_sim.simulate(exp, w, aspace, accesses, extra_ratio=host["ratio"])
        host_xfers = tier_sim.split_three_tier(ts_t1, ts)
        bw_host = host["bandwidth"]
        fast_ratio = exp.tier1_ratio + host["ratio"]
        result["host_memory"] = {"ratio_to_tier1": host["ratio_to_tier1"], "bandwidth_gbps": bw_host / 1e9,
                                 "tier1_host_transfer_gb": sum(x[3] for x in host_xfers) / GB,
                                 "ssd_tier_stats": ts["stats"]}
        log(f"three-tier: host memory = {host['ratio_to_tier1']:g} x Tier 1, "
            f"Tier 1 <-> host {result['host_memory']['tier1_host_transfer_gb']:.2f} GB, SSD tier: {ts['stats']}")
    # ---------------- step 6: Tier 2 trace per policy ----------------
    tier2_cap = (1 - fast_ratio) * exp.memory["offchip_capacity_gb"] * GB
    if exp.tier2.get("capacity_gb"):   # explicit Tier 2 (SSD) capacity per chip, independent of the Tier 1 ratio
        tier2_cap = float(exp.tier2["capacity_gb"]) * GB
    n_units = int(tier2_cap // unit_bytes)
    n_ssd = int(exp.tier2["ssd_per_chip"])
    logical_per_ssd = tier2_cap / n_ssd
    fp = train_footprint_bytes(exp) if phase == "train" else footprint_bytes(exp, phase)
    occupancy = min(float(exp.exp.get("mqsim", {}).get("max_occupancy", 0.85)),
                    max(0.05, (fp - fast_ratio * exp.memory["offchip_capacity_gb"] * GB) / tier2_cap))
    if phase == "train":
        # Training cycles a large part of the Tier 2 data within one iteration (the working set of a layer), and
        # preconditioning leaves the LPNs of the trace unmapped: max_occupancy bounds static + trace data.
        dyn = sum(aspace.blocks[b].nbytes for b in {e.block for e in ts["events"] if e.kind == "write"})
        occupancy = max(0.05, occupancy - dyn / tier2_cap)
        log(f"preconditioning occupancy {occupancy:.2f} (+ {dyn / GB:.1f} GB written by the trace)")
    units_per_block = block_bytes // unit_bytes
    hot_units = 0
    builder_tmp = TraceBuilder(exp, aspace, None, unit_bytes)
    for b, info in enumerate(aspace.blocks):
        if info.hot:
            hot_units += builder_tmp.block_units(b)
    hot_units = min(2 * hot_units + 1024,
                    int(n_units * float(exp.exp.get("concordia", {}).get("hot_region_max_fraction", 0.5))))
    trace_dir = exp.input_dir("mqsim_trace")
    event_dir = exp.input_dir("concordia_trace")
    traces = {}
    hide_out = perf_model.hide_output_writes(exp)
    for pname in sorted(need_policies):
        pol = make_policy(pname, exp, n_units, units_per_block, builder_tmp.block_units, hot_units, phase)
        tb = TraceBuilder(exp, aspace, pol, unit_bytes)
        cmds = tb.build(ts["events"], ts["initial_location"], timeline, w.op_window)
        tpath = os.path.join(trace_dir, f"{tag}.{pname}.trace")
        # an unchanged trace keeps its file (and mtime), so the cached MQSim summaries of a rerun stay valid
        tstat = tb.write_mqsim_trace(cmds, tpath + ".new")
        if os.path.exists(tpath) and filecmp.cmp(tpath, tpath + ".new", shallow=False):
            os.remove(tpath + ".new")
        else:
            os.replace(tpath + ".new", tpath)
        tb.write_event_csv(cmds, os.path.join(event_dir, f"{tag}.{pname}.tier2_events.csv.gz"))
        # Tier 2 bytes used for the timing; output writes of the ops that go directly to Tier 2 (cause 'direct')
        # are hidden but stay in the MQSim trace (they still occupy the SSD)
        xfers = list(host_xfers)   # (issue op (unclamped), access op, R | W | HR | HW, bytes) for the overlap model
        for c in cmds:
            if c.kind == "R":
                xfers.append((c.issue_rel, c.access_op, "R", len(c.units) * unit_bytes))
            elif c.kind == "W" and not (hide_out and c.cause == "direct"):
                xfers.append((c.issue_rel, c.access_op, "W", len(c.units) * unit_bytes))
        traces[pname] = {"path": tpath, "stat": tstat, "xfers": xfers, "policy_stats": pol.stats(),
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
    # UTD uses the LPNs of the Default baseline and differs only in the command flags, which the ideal FTL
    # ignores: its ideal / nogc runs are identical to those of conventional_default and are not repeated
    alias = {}
    for (pname, m) in list(jobs):
        if pname == "utd" and m in ("ideal", "nogc") and ("conventional_default", m) in jobs:
            alias[(pname, m)] = ("conventional_default", m)
            del jobs[(pname, m)]
    # device parameters of a policy: UTD processes the FTL on the host (optional, memory.tier2.host_ftl)
    dev_params = {}
    utd_scale = mqsim_runner.host_ftl_scale(exp)
    if utd_scale is not None:
        dev_params["utd"] = {"FTL_Processing_Scale": f"{utd_scale:.6g}"}
        log(f"UTD host-side FTL: processing time x {utd_scale:.3g}")
    work = exp.output_dir("mqsim_results")
    par = int(exp.exp.get("mqsim", {}).get("parallel", 4))
    timeout = exp.exp.get("mqsim", {}).get("timeout_s")
    with cf.ThreadPoolExecutor(max_workers=par) as ex:
        futs = {}
        for (pname, m) in jobs:
            tr = traces[pname]
            cache = os.path.join(work, f"{tag}.{pname}.{m}.summary.json")
            dp = dev_params.get(pname, {})
            if (not force) and os.path.exists(cache) and os.path.getmtime(cache) > os.path.getmtime(tr["path"]):
                with open(cache) as f:
                    cached = json.load(f)
                if cached.get("device_params", {}) == dp:   # same per-run device parameters
                    jobs[(pname, m)] = cached
                    continue
            if tr["stat"]["lines"] == 0:
                # everything accessed in this window fits in Tier 1: no Tier 2 request, nothing to simulate
                jobs[(pname, m)] = {"mode": m, "empty_trace": True, "steady_state_reached": True, "ftl": {},
                                    "read_bw_busy_gbps_chip": None, "write_bw_busy_gbps_chip": None}
                log(f"MQSim {pname}/{m}: skipped (no Tier 2 access in this window)")
                continue
            wbytes = tr["stat"]["bytes"]["W"]
            futs[ex.submit(mqsim_runner.run_window, exp, tr["path"], m, logical_per_ssd, occupancy, wbytes,
                           os.path.join(work, tag), timeout, 1.0, dp)] = (pname, m, cache)
            log(f"MQSim {pname}/{m} submitted")
        for fu in cf.as_completed(futs):
            pname, m, cache = futs[fu]
            try:
                s = fu.result()
            except RuntimeError as e:
                # The no-GC run only separates the GC share of the breakdown. A window that writes more than a
                # fresh SSD can hold without GC cannot be run in this mode: report the breakdown without GC.
                if m != "nogc":
                    raise
                jobs[(pname, m)] = None
                log(f"MQSim {pname}/{m}: failed ({e}); the GC share of the breakdown is not reported")
                continue
            with open(cache, "w") as f:
                json.dump(s, f, indent=1)
            jobs[(pname, m)] = s
            log(f"MQSim {pname}/{m}: steady={s['steady_state_reached']} R {s['read_bw_busy_gbps_chip']} GB/s, "
                f"W {s['write_bw_busy_gbps_chip']} GB/s (busy)")
    for k, src in alias.items():
        jobs[k] = jobs[src]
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
                bws[m] = (s["read_bw_busy_gbps_chip"], s["write_bw_busy_gbps_chip"])
        if mode == "ideal":  # the Ideal architecture: no FTL overhead
            bws = {k: v for k, v in bws.items() if k != "full"}
            bws["full"] = bws["ideal"]
        ev = perf_model.evaluate(exp, base, ts_t1["t1_bytes"], tr["xfers"], bws, perf_model.staging_ops(exp, w),
                                 bw_host)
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
    if exp0.workload.get("mode") == "training":
        phases = ["train"]
    ratios = tier1 or [exp0.tier1_ratio]
    all_results = []
    for ratio in ratios:
        exp = exp0 if len(ratios) == 1 and ratio == exp0.tier1_ratio else exp0.with_tier1_ratio(ratio)
        ssr = ScaleSimRunner(exp)
        results = []
        wins = windows_of(exp, phases)
        cw = chunk_weights([st for ph, st in wins if ph == "prefill" and st is not None] or [0])
        for phase, step in wins:
            res = run_window(exp, phase, step, archs, ssr, force)
            if phase == "prefill" and step is not None:
                res["weight"] = cw[step]
            results.append(res)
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
