"""Steps 4-5: tiered memory simulation (Tier 1 = HBM, Tier 2 = flash) for one window.

Capacity: Tier 1 = tier1_ratio x off-chip capacity per chip. When only `layers_simulated` of the layers are
simulated, the Tier 1 share of the per-layer data is scaled accordingly, while shared activation buffers are
kept at full size:  C_sim = (C - staging - act) * L_sim / L + act, where staging is the Tier 1 staging area of
`placement.staging_layers` layers (default 1) used by the proactive migration.
"""
from .config import GB
from .placement.belady import BeladyPlacement

POLICIES = {"belady": BeladyPlacement}


def host_memory(exp):
    """Three-tier memory (Section 4.2): host memory between HBM and the SSDs, or None.

    system YAML `memory.host_memory: {ratio_to_tier1: k, bandwidth_gbps: b, shared_link: bool}`: the host memory available to one
    chip is k x the Tier 1 capacity; the SSD tier holds the rest of the off-chip capacity."""
    hm = exp.memory.get("host_memory") or {}
    k = float(hm.get("ratio_to_tier1") or 0)
    if k <= 0:
        return None
    return {"ratio_to_tier1": k, "ratio": k * exp.tier1_ratio, "bandwidth": float(hm["bandwidth_gbps"]) * 1e9}


def tier1_capacity(exp, window, aspace, extra_ratio=0.0):
    """Capacity (bytes) seen by the placement policy. extra_ratio > 0: Tier 1 plus the host memory tier."""
    if getattr(window, "tier1_capacity", 0):   # training: computed by the graph builder (train_graph)
        if extra_ratio:
            raise NotImplementedError("three-tier memory is modeled for inference windows only")
        return window.tier1_capacity
    total_cap = (exp.tier1_ratio + extra_ratio) * exp.memory["offchip_capacity_gb"] * GB
    act = sum(b.nbytes for b in aspace.blocks if b.layer < 0)
    scale = window.layers_simulated / window.layers_total
    # staging area for proactive migration (see perf_model): data of `staging_layers` layers that is in transit
    per_layer = sum(b.nbytes for b in aspace.blocks if b.layer >= 0) / max(window.layers_simulated, 1)
    staging = float(exp.exp.get("placement", {}).get("staging_layers", 1)) * per_layer
    if total_cap - staging > act:
        total_cap -= staging
    if total_cap <= act:
        return total_cap
    return (total_cap - act) * scale + act


def initial_location(aspace):
    # model parameters and the existing KV cache start in Tier 2 (warm-up replica brings the steady state);
    # activation buffers do not exist before they are written
    return ["T2" if b.kind in ("weight", "kv") else None for b in aspace.blocks]


def simulate(exp, window, aspace, per_op_accesses, extra_ratio=0.0):
    pcfg = exp.exp.get("placement", {})
    policy = POLICIES[pcfg.get("policy", "belady")](pcfg)
    cap = tier1_capacity(exp, window, aspace, extra_ratio)
    init = initial_location(aspace)
    t1_bytes, events, stats = policy.run(per_op_accesses, aspace.blocks, cap, init)
    nops = len(window.ops)
    # output writes of the ops that land in Tier 1 are hidden (perf_model.hide_output_writes): keep the traffic
    # for the statistics, but drop it from the Tier 1 bytes used for the timing
    t1_out_writes = sum(w for _, w in t1_bytes)
    t1_traffic = [list(x) for x in t1_bytes]
    if exp.sim.get("hide_output_write_cost", True):
        for row in t1_bytes:
            row[1] = 0.0
    # migrations also move data in/out of HBM: promotion writes HBM, demotion reads HBM
    for e in events:
        if e.copy != 1:
            continue
        if e.cause == "promotion" and e.kind == "read":
            t1_bytes[e.op][1] += e.nbytes
            t1_traffic[e.op][1] += e.nbytes
        elif e.cause == "demotion" and e.kind == "write":
            t1_bytes[e.op][0] += e.nbytes
            t1_traffic[e.op][0] += e.nbytes
    # access statistics (steady-state replica) for Fig. 3 / Fig. 15
    total_offchip = sum(a.nbytes for acc in per_op_accesses for a in acc)
    t2_hot = sum(e.nbytes for e in events if e.copy == 1 and e.kind in ("read", "write") and e.hot)
    t2_all = sum(e.nbytes for e in events if e.copy == 1 and e.kind in ("read", "write"))
    stats.update({
        "tier1_capacity_gb_simulated": cap / GB,
        "offchip_access_gb": total_offchip / GB,
        "tier2_access_gb": t2_all / GB,
        "tier2_hot_access_gb": t2_hot / GB,
        "tier1_access_gb": sum(a + b for a, b in t1_traffic) / GB,
        "tier1_output_write_gb": t1_out_writes / GB,
        "tier2_output_write_gb": sum(e.nbytes for e in events
                                     if e.copy == 1 and e.kind == "write" and e.cause == "direct") / GB,
        "output_write_cost_hidden": bool(exp.sim.get("hide_output_write_cost", True)),
        # Fig. 3: Tier 2 accesses to hot data among all off-chip memory accesses (Tier 1 + Tier 2, incl. migration)
        "tier2_hot_fraction_of_offchip": t2_hot / max(t2_all + sum(a + b for a, b in t1_traffic), 1),
    })
    return {"capacity": cap, "initial_location": init, "t1_bytes": t1_bytes, "events": events, "stats": stats,
            "nops": nops}


def split_three_tier(ts_fast, ts_slow):
    """Three-tier memory: Tier 1 (HBM) / host memory / SSD.

    ts_fast: placement with the Tier 1 capacity          -> every transfer into / out of Tier 1
    ts_slow: placement with Tier 1 + host memory capacity -> every transfer into / out of the SSD tier
    Belady's replacement is a stack algorithm, so the content of Tier 1 is a subset of the content of
    Tier 1 + host memory: a Tier 1 transfer either has a counterpart in ts_slow (the block comes from / goes to
    the SSD: peer-to-peer transfer between SSD and HBM) or it moves between Tier 1 and the host memory. SSD
    transfers without a Tier 1 counterpart move between the host memory and the SSD.

    Returns the Tier 1 <-> host memory transfers of the steady-state window as (issue_rel, access_op, 'HR' | 'HW',
    bytes): HR = host memory -> Tier 1 (promotion), HW = Tier 1 -> host memory (demotion).
    """
    def key(e):
        return (e.kind, e.block, e.access_op)
    ssd = {}
    for e in ts_slow["events"]:
        if e.copy == 1 and e.kind in ("read", "write"):
            ssd[key(e)] = ssd.get(key(e), 0) + 1
    host = []
    for e in ts_fast["events"]:
        if e.copy != 1 or e.kind not in ("read", "write"):
            continue
        if ssd.get(key(e), 0) > 0:
            ssd[key(e)] -= 1
            continue
        if e.cause == "direct" and e.kind == "write":
            continue   # output write of an op that lands in the host memory: hidden like the other output writes
        host.append((e.issue_rel, e.access_op, "HR" if e.kind == "read" else "HW", e.nbytes))
    return host
