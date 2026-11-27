"""Steps 8-9: memory stall and end-to-end execution time.

Per operator i (all quantities in seconds):
  C_i  compute time = GEMM/GEMV (SCALE-Sim cycles / clock) + non-GEMM operators (analytical, core/nongemm.py)
  M1_i Tier 1 (HBM) time   = Tier 1 bytes / HBM bandwidth          (analytical model)
  N_i  inter-chip time     = ring all-reduce of the op output      (analytical model)
Compute, HBM and inter-chip transfers of an op overlap (double buffering): D_i = max(C_i, M1_i, N_i).

Tier 2 (event-driven overlap model, `pipeline_time`): the SSDs of a chip form one read stream and one write
stream (PCIe is full-duplex) with the bandwidths measured in MQSim. A migration is issued when the op that
triggers it starts (`lookahead_ops` ops before the access), waits for its stream (FIFO) and then takes
bytes / BW. An op starts when the previous op has finished and the data promoted for it has arrived. Tier 1 keeps a
staging area of `placement.staging_layers` layers (default 1; its size is subtracted from the Tier 1 capacity
seen by the placement policy), so the demotion that makes room for the data of op i has to leave Tier 1 only
before op i + staging starts:
    start_i = max(end_{i-1}, promotions issued for op i, demotions issued for op i - staging),  end_i = start_i + D_i
The window is periodic, so three consecutive windows are simulated and the last one is reported. Migrations that
are issued early enough are hidden behind the computation; the rest shows up as a stall.
Tier 2 bandwidth = MQSim bytes / busy time x SSDs per chip, where the busy time is the time during which at
least one read (write) request is outstanding (idle periods between bursts are not counted).

Output writes (simulation.hide_output_write_cost, default true): the off-chip write of data produced by an op
(GEMM ofmap, attention output, KV cache append) is assumed to be fully hidden. These writes still happen -- they
are part of the off-chip trace, the tiered memory simulation and the MQSim trace -- but their bytes are excluded
from M_hbm_only, M1_i (Tier 1 writes) and the Tier 2 write stream (direct writes). Migration traffic (promotion /
demotion) is not affected.

Breakdown (Fig. 4/5/16) with three MQSim runs of the same trace (full / ideal FTL / ideal FTL without GC):
  Compute    = sum C_i
  Inter-Chip = sum max(C_i, N_i) - C_i
  Data Access= T(no-GC ideal) - sum max(C_i, N_i)
  GC         = T(ideal) - T(no-GC ideal)
  FTL        = T(full) - T(ideal)
"""
from . import nongemm


def hbm_bandwidth(exp):
    t1 = exp.memory["tier1"]
    return t1["stacks"] * t1["bandwidth_gbps_per_stack"] * 1e9


def allreduce_time(exp, nbytes):
    p = exp.workload["parallelism"]["tp"]
    if p <= 1 or nbytes <= 0:
        return 0.0
    ic = exp.system["interconnect"]
    bw = ic["link_bandwidth_gbps"] * 1e9
    lat = ic.get("link_latency_us", 1.0) * 1e-6
    # ring all-reduce: reduce-scatter + all-gather
    return 2 * (p - 1) / p * nbytes / bw + 2 * (p - 1) * lat


def hide_output_writes(exp):
    return bool(exp.sim.get("hide_output_write_cost", True))


def op_base_times(exp, window):
    """Compute, inter-chip and HBM-only memory time of every op; returns list of dicts."""
    clk = exp.clock_hz()
    bw = hbm_bandwidth(exp)
    hide = hide_output_writes(exp)
    out = []
    ng_cfg = nongemm.config(exp)
    for op in window.ops:
        ng = nongemm.op_cycles(exp, op, ng_cfg) / clk
        c = op.compute_cycles / clk + ng
        op.t_compute = c
        n = allreduce_time(exp, op.collective_bytes)
        mem = sum(o.bytes for o in op.operands if not (hide and o.rw == "w")) / bw
        out.append({"C": c, "N": n, "M_hbm_only": mem, "NG": ng})
    return out


def stall_free_timeline(base):
    """Start/end (ns) of every op if Tier 2 never stalls (HBM-only timing); used as the trace issue times."""
    t = 0.0
    tl = []
    for b in base:
        d = max(b["C"], b["N"], b["M_hbm_only"])
        tl.append((t * 1e9, (t + d) * 1e9))
        t += d
    return tl


def staging_ops(exp, window):
    """Tier 1 staging depth in ops (placement.staging_layers layers, default 1)."""
    layers = float(exp.exp.get("placement", {}).get("staging_layers", 1))
    return int(round(layers * len(window.ops) / max(window.layers_simulated, 1)))


def pipeline_time(base, t1_bytes, xfers, bw_hbm, bw_read, bw_write, periods=3, staging=0, bw_host=None,
                  shared_link=False):
    """Event-driven overlap model (see the module docstring).

    xfers: list of (issue_rel, access_op, kind, bytes); issue_rel < 0 = issued in the previous window.
           kind R | W = SSD read / write stream; HR | HW = host memory -> Tier 1 / Tier 1 -> host memory
           (three-tier memory: one stream per direction with bandwidth bw_host).
    shared_link: the host memory transfers use the accelerator-side PCIe link that also carries the SSD data
           (Table 2: the SSDs are matched to the accelerator-side PCIe lanes), so the transfers of one direction
           (R + HR into the accelerator, W + HW out of it) are served one after another instead of in parallel.
    Returns the execution time of one window in the periodic steady state.
    """
    n = len(base)
    dur = [max(b["C"], b["N"], (t1_bytes[i][0] + t1_bytes[i][1]) / bw_hbm) for i, b in enumerate(base)]
    by_issue = {}
    for (issue_rel, access_op, kind, nbytes) in xfers:
        if nbytes <= 0:
            continue
        for p in range(periods):
            gi = max(0, p * n + issue_rel)
            ga = max(gi, p * n + access_op)
            if kind in ("W", "HW"):
                ga += staging   # the freed space is needed `staging` ops later (Tier 1 staging area)
            by_issue.setdefault(gi, []).append((ga, kind, nbytes))
    ready = {}
    free = {"R": 0.0, "W": 0.0, "HR": 0.0, "HW": 0.0}
    bw = {"R": bw_read, "W": bw_write, "HR": bw_host, "HW": bw_host}
    queue = {"R": "R", "W": "W", "HR": "R" if shared_link else "HR", "HW": "W" if shared_link else "HW"}
    t = 0.0
    ends = []
    last = periods * n - 1
    for g in range(periods * n):
        for (ga, kind, nbytes) in sorted(by_issue.get(g, ()), key=lambda x: x[0]):
            ga = min(ga, last)
            done = max(t, free[queue[kind]]) + nbytes / bw[kind]
            free[queue[kind]] = done
            if done > ready.get(ga, 0.0):
                ready[ga] = done
        t = max(t, ready.get(g, 0.0)) + dur[g % n]
        ends.append(t)
    return ends[-1] - ends[-1 - n]


def evaluate(exp, base, t1_bytes, xfers, bws, staging=0, bw_host=None):
    """bws: dict mode -> (read GB/s chip, write GB/s chip). Returns times and breakdown (seconds)."""
    bw_hbm = hbm_bandwidth(exp)
    shared = bool((exp.memory.get("host_memory") or {}).get("shared_link", True))

    def T(mode):
        r, w = bws[mode]
        return pipeline_time(base, t1_bytes, xfers, bw_hbm, (r or 1e-9) * 1e9, (w or 1e-9) * 1e9, staging=staging,
                             bw_host=bw_host, shared_link=shared)

    compute = sum(b["C"] for b in base)
    cn = sum(max(b["C"], b["N"]) for b in base)
    t_full = T("full")
    if "ideal" in bws:
        t_full = max(t_full, T("ideal"))   # the FTL overhead cannot be negative (run-to-run variation of MQSim)
    res = {"time": t_full, "compute": compute, "non_gemm": sum(b.get("NG", 0.0) for b in base),
           "inter_chip": cn - compute}
    if "ideal" in bws and "nogc" in bws:
        t_ideal, t_nogc = T("ideal"), T("nogc")
        t_ideal = min(t_ideal, t_full)
        t_nogc = min(t_nogc, t_ideal)
        res.update({"data_access": t_nogc - cn, "gc": t_ideal - t_nogc, "ftl": t_full - t_ideal,
                    "time_ideal_ftl": t_ideal, "time_no_gc": t_nogc})
    elif "ideal" in bws:
        t_ideal = min(T("ideal"), t_full)
        res.update({"data_access": t_ideal - cn, "gc": None, "ftl": t_full - t_ideal, "time_ideal_ftl": t_ideal})
    else:
        res.update({"data_access": t_full - cn, "gc": None, "ftl": None})
    return res


def hbm_only_time(exp, base):
    total = sum(max(b["C"], b["N"], b["M_hbm_only"]) for b in base)
    compute = sum(b["C"] for b in base)
    cn = sum(max(b["C"], b["N"]) for b in base)
    return {"time": total, "compute": compute, "non_gemm": sum(b.get("NG", 0.0) for b in base),
            "inter_chip": cn - compute, "data_access": total - cn, "gc": 0.0, "ftl": 0.0}
