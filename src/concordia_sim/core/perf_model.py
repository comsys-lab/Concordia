"""Steps 8-9: memory stall and end-to-end execution time.

Per operator i (all quantities in seconds):
  C_i  compute time (SCALE-Sim cycles / clock)
  M1_i Tier 1 (HBM) time   = Tier 1 bytes / HBM bandwidth          (analytical model)
  M2_i Tier 2 (SSD) time   = max(read bytes / BW_read, write bytes / BW_write)
                             (PCIe is full-duplex; BW = MQSim effective (span) bandwidth x SSDs per chip)
  N_i  inter-chip time     = ring all-reduce of the op output      (analytical model)
Compute, HBM, SSD (peer-to-peer DMA) and inter-chip transfers proceed in parallel with double buffering /
proactive prefetch, so  T_i = max(C_i, M1_i, M2_i, N_i)  and the memory stall of op i is T_i - max(C_i, N_i).

Breakdown (Fig. 4/5/16) with three MQSim runs of the same trace (full / ideal FTL / ideal FTL without GC):
  Compute    = sum C_i
  Inter-Chip = sum max(C_i, N_i) - C_i
  Data Access= T(no-GC ideal) - sum max(C_i, N_i)
  GC         = T(ideal) - T(no-GC ideal)
  FTL        = T(full) - T(ideal)
"""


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


def op_base_times(exp, window):
    """Compute, inter-chip and HBM-only memory time of every op; returns list of dicts."""
    clk = exp.clock_hz()
    bw = hbm_bandwidth(exp)
    out = []
    for op in window.ops:
        c = op.compute_cycles / clk
        op.t_compute = c
        n = allreduce_time(exp, op.collective_bytes)
        mem = sum(o.bytes for o in op.operands) / bw
        out.append({"C": c, "N": n, "M_hbm_only": mem})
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


def window_time(base, t1_bytes, t2_rw, bw_hbm, bw_read, bw_write):
    total = 0.0
    per_op = []
    for i, b in enumerate(base):
        m1 = (t1_bytes[i][0] + t1_bytes[i][1]) / bw_hbm
        r2, w2 = t2_rw[i]
        tr = r2 / bw_read if r2 > 0 else 0.0
        tw = w2 / bw_write if w2 > 0 else 0.0
        m2 = max(tr, tw)
        t = max(b["C"], b["N"], m1, m2)
        per_op.append(t)
        total += t
    return total, per_op


def evaluate(exp, base, t1_bytes, t2_rw, bws):
    """bws: dict mode -> (read GB/s chip, write GB/s chip). Returns times and breakdown (seconds)."""
    bw_hbm = hbm_bandwidth(exp)

    def T(mode):
        r, w = bws[mode]
        return window_time(base, t1_bytes, t2_rw, bw_hbm, (r or 1e-9) * 1e9, (w or 1e-9) * 1e9)[0]

    compute = sum(b["C"] for b in base)
    cn = sum(max(b["C"], b["N"]) for b in base)
    t_full = T("full")
    res = {"time": t_full, "compute": compute, "inter_chip": cn - compute}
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
    return {"time": total, "compute": compute, "inter_chip": cn - compute, "data_access": total - cn,
            "gc": 0.0, "ftl": 0.0}
