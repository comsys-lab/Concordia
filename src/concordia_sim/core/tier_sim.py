"""Steps 4-5: tiered memory simulation (Tier 1 = HBM, Tier 2 = flash) for one window.

Capacity: Tier 1 = tier1_ratio x off-chip capacity per chip. When only `layers_simulated` of the layers are
simulated, the Tier 1 share of the per-layer data is scaled accordingly, while shared activation buffers are
kept at full size:  C_sim = (C - act) * L_sim / L + act.
"""
from .config import GB
from .placement.belady import BeladyPlacement

POLICIES = {"belady": BeladyPlacement}


def tier1_capacity(exp, window, aspace):
    total_cap = exp.tier1_ratio * exp.memory["offchip_capacity_gb"] * GB
    act = sum(b.nbytes for b in aspace.blocks if b.layer < 0)
    scale = window.layers_simulated / window.layers_total
    if total_cap <= act:
        return total_cap
    return (total_cap - act) * scale + act


def initial_location(aspace):
    # model parameters and the existing KV cache start in Tier 2 (warm-up replica brings the steady state);
    # activation buffers do not exist before they are written
    return ["T2" if b.kind in ("weight", "kv") else None for b in aspace.blocks]


def simulate(exp, window, aspace, per_op_accesses):
    pcfg = exp.exp.get("placement", {})
    policy = POLICIES[pcfg.get("policy", "belady")](pcfg)
    cap = tier1_capacity(exp, window, aspace)
    init = initial_location(aspace)
    t1_bytes, events, stats = policy.run(per_op_accesses, aspace.blocks, cap, init)
    nops = len(window.ops)
    # migrations also move data in/out of HBM: promotion writes HBM, demotion reads HBM
    for e in events:
        if e.copy != 1:
            continue
        if e.cause == "promotion" and e.kind == "read":
            t1_bytes[e.op][1] += e.nbytes
        elif e.cause == "demotion" and e.kind == "write":
            t1_bytes[e.op][0] += e.nbytes
    # access statistics (steady-state replica) for Fig. 3 / Fig. 15
    total_offchip = sum(a.nbytes for acc in per_op_accesses for a in acc)
    t2_hot = sum(e.nbytes for e in events if e.copy == 1 and e.kind in ("read", "write") and e.hot)
    t2_all = sum(e.nbytes for e in events if e.copy == 1 and e.kind in ("read", "write"))
    stats.update({
        "tier1_capacity_gb_simulated": cap / GB,
        "offchip_access_gb": total_offchip / GB,
        "tier2_access_gb": t2_all / GB,
        "tier2_hot_access_gb": t2_hot / GB,
        "tier1_access_gb": sum(a + b for a, b in t1_bytes) / GB,
        # Fig. 3: Tier 2 accesses to hot data among all off-chip memory accesses (Tier 1 + Tier 2, incl. migration)
        "tier2_hot_fraction_of_offchip": t2_hot / max(t2_all + sum(a + b for a, b in t1_bytes), 1),
    })
    return {"capacity": cap, "initial_location": init, "t1_bytes": t1_bytes, "events": events, "stats": stats,
            "nops": nops}
