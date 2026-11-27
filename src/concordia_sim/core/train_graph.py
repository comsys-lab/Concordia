"""LLM training -> per-chip operator graph of one training iteration (forward + backward of one micro-batch).

Workload (Table 3): every data-parallel replica processes global_batch / dp sequences of seq_len tokens per
iteration; the tensor-parallel group splits the attention heads and the FFN columns (Megatron-LM). Gradient
accumulation only changes how often the optimizer runs (once per `grad_accum` iterations); the optimizer step
(and its FP32 state) is not part of the simulated iteration.

Activation checkpointing (workload `phases.train.activation_checkpointing`, default true; not specified in
the paper): the forward pass keeps only the input of every layer (Xc_L, one shard of 1/tp per chip). The
backward pass of a layer restores the input, recomputes the forward pass of the layer and then runs the
backward ops, so the activations of a layer (r_*: Q/K/V, attention probabilities, attention output, FFN input,
FFN pre-activations and hidden activation) and their gradients (g_*) are working buffers shared by all layers.
Without checkpointing all activations of every layer are saved (several TB per chip for the Table 3 workloads,
far beyond the 216 GB of off-chip memory).
The backward pass of a linear layer Y = X W is two GEMMs: dX = dY W^T and dW = X^T dY; dW is accumulated into
the gradient buffer gW (same size as W).
MoE layers add the routed experts of the modeled chip (num_experts / ep whole experts) after the dense FFN.

Only `layers_simulated` layers are simulated (forward L0 .. Ln-1, then backward Ln-1 .. L0) and the time is
scaled to the full model. In the full model, the forward and backward pass of a layer are separated by all
later layers, so everything the layer leaves in Tier 1 is evicted in between. A zero-time `gap` op between
the two passes reproduces this: it fills Tier 1 with dead data (no Tier 2 traffic of its own).

Tier 1 capacity: the Tier 1 share beyond the working set of one layer (shared buffers + the data of the layer)
could hold data of other layers; only that part is scaled by layers_simulated / layers_total:
    C_sim = min(C, W) + max(0, C - W) * L_sim / L

Hot data (Section 2.3 / 3.2): data accessed more than `hotness_threshold` (5) times within a layer. An operand
that does not fit in the on-chip memory is re-fetched for every column fold of the GEMM (SCALE-Sim), so each
re-fetch counts as an access.
"""
from .config import GB, KB
from .model_graph import Op, Operand, Tensor, Window, is_moe_layer, moe_config, route_tokens

CAUSAL = 0.5   # executed / stored fraction of the attention matrix (causal mask)


def train_batch(exp):
    """Sequences per data-parallel replica and iteration."""
    ph = exp.workload["phases"]["train"]
    if ph.get("micro_batch"):
        return int(ph["micro_batch"])
    return max(1, int(ph["global_batch"]) // int(exp.workload["parallelism"].get("dp") or 1))


def _dims(exp):
    m = exp.model
    tp = int(exp.workload["parallelism"]["tp"])
    H, hd = m["hidden"], m["head_dim"]
    q_chip = max(1, m["num_q_heads"] // tp)
    kv_chip = max(1, m["num_kv_heads"] // tp)   # fewer KV heads than chips: the K/V projection is replicated
    ph = exp.workload["phases"]["train"]
    S = int(ph["seq_len"])
    B = train_batch(exp)
    return {"H": H, "hd": hd, "q": q_chip, "kv": kv_chip, "group": max(1, q_chip // kv_chip),
            "F": m["ffn_hidden"] // tp, "S": S, "B": B, "M": B * S,
            "n_qkv": (q_chip + 2 * kv_chip) * hd, "n_a": q_chip * hd}


def build_train_window(exp):
    d = _dims(exp)
    H, hd, F, S, B, M = d["H"], d["hd"], d["F"], d["S"], d["B"], d["M"]
    n_qkv, n_a = d["n_qkv"], d["n_a"]
    ab = exp.dtype_bytes("activation")
    wb = exp.dtype_bytes("weight")
    L_total = exp.model["num_layers"]
    L_sim = min(int(exp.sim.get("layers_simulated") or L_total), L_total)
    moe = moe_config(exp)
    Fe = moe["expert_ffn_hidden"] if moe else 0
    T = {}
    ops = []
    op_window = []

    def act(name, nbytes, layer=-1):
        T[name] = Tensor(name, "act", int(nbytes), layer)
        return name

    def weight(name, nbytes, layer):
        T[name] = Tensor(name, "weight", int(nbytes), layer)
        # gradient accumulation buffer: lives across iterations like the weight itself
        T["g" + name] = Tensor("g" + name, "weight", int(nbytes), layer)
        return name

    def add(op, win):
        ops.append(op)
        op_window.append(win)
        return op

    def gemm(name, layer, win, m, k, n, ifmap, filt, ofmap, coll=0, extra=()):
        return add(Op(name, layer, "gemm", M=m, K=k, N=n, roles={"ifmap": ifmap, "filter": filt, "ofmap": ofmap},
                      collective_bytes=coll, operands=[Operand(t, rw, int(nb)) for (t, rw, nb) in extra]), win)

    def raw(name, layer, win, operands, sub=(), count=1, causal=1.0, mkn=(0, 0, 0), access=None, coll=0):
        return add(Op(name, layer, "raw", M=mkn[0], K=mkn[1], N=mkn[2], count=count, causal=causal, sub=list(sub),
                      operands=[Operand(t, rw, int(nb)) for (t, rw, nb) in operands],
                      access_count=dict(access or {}), collective_bytes=coll), win)

    tp = int(exp.workload["parallelism"]["tp"])
    # ---- shared buffers: activations of the layer that is being executed and their gradients ----
    act_sizes = [("x", M * H * ab), ("qkv", M * n_qkv * ab), ("a", M * n_a * ab), ("xm", M * H * ab),
                 ("fgu", M * 2 * F * ab), ("fh", M * F * ab),
                 ("p", B * d["q"] * S * S * ab * CAUSAL)]   # attention probabilities (kept for the backward pass)

    def R(n, l):
        """Activation `n` of layer l: a buffer shared by all layers with checkpointing (the activations are
        recomputed in the backward pass), otherwise a tensor of the layer that lives until its backward pass."""
        return "r_" + n if ckpt else f"r_{n}_L{l}"

    ckpt = bool(exp.workload["phases"]["train"].get("activation_checkpointing", True))
    if ckpt:
        for n, nb in act_sizes:
            act("r_" + n, nb)
    else:
        for l in range(L_sim + 1):   # r_x_L{L_sim} = output of the last layer
            for n, nb in (act_sizes if l < L_sim else act_sizes[:1]):
                act(f"r_{n}_L{l}", nb, min(l, L_sim - 1))
    for n, nb in (("x", M * H), ("xm", M * H), ("fh", M * F), ("fgu", M * 2 * F), ("a", M * n_a),
                  ("qkv", M * n_qkv)):
        act("g_" + n, nb * ab)
    routed = {}
    if moe:
        for l in range(L_sim):
            if is_moe_layer(moe, l):
                routed[l] = route_tokens(exp, moe, l, M, 0)
        n_max = max([sum(r.values()) for r in routed.values()] or [1])
        act("t_moe", n_max * H * ab)
        if ckpt:
            act("r_egu", n_max * 2 * Fe * ab)
            act("r_eh", n_max * Fe * ab)
        else:
            for l in routed:
                act(f"r_egu_L{l}", sum(routed[l].values()) * 2 * Fe * ab, l)
                act(f"r_eh_L{l}", sum(routed[l].values()) * Fe * ab, l)
        act("g_eh", n_max * Fe * ab)
        act("g_egu", n_max * 2 * Fe * ab)

    # ---- per-layer tensors: weights, gradient buffers and the checkpoint of the layer input ----
    for l in range(L_sim):
        weight(f"Wqkv_L{l}", H * n_qkv * wb, l)
        weight(f"Wo_L{l}", n_a * H * wb, l)
        weight(f"Wgu_L{l}", H * 2 * F * wb, l)
        weight(f"Wd_L{l}", F * H * wb, l)
        if l in routed:
            for e in range(moe["experts_chip"]):   # experts that receive no token still occupy memory
                weight(f"Wegu_L{l}_E{e}", H * 2 * Fe * wb, l)
                weight(f"Wed_L{l}_E{e}", Fe * H * wb, l)
        # The layer input is the same on every chip of the tensor-parallel group (output of an all-reduce), so
        # every chip stores 1/tp of it (reduce-scatter layout) and the group all-gathers it for the backward pass.
        if ckpt:
            act(f"Xc_L{l}", M * H * ab / tp, l)

    att_sub = [(d["group"] * S, hd, S, 1.0), (d["group"] * S, S, hd, 1.0)]   # QK^T and PV per (sequence, KV head)
    att_mkn = (d["group"] * S, hd, S)
    coll = M * H * ab

    def forward_layer(l, w, keep):
        """Forward ops of layer l up to the FFN gate/up. keep: the attention probabilities are stored."""
        gemm(f"L{l}.qkv", l, w, M, H, n_qkv, R("x", l), f"Wqkv_L{l}", R("qkv", l))
        # scores = QK^T, softmax, PV (fused); with `keep` the probabilities are written out as well
        raw(f"L{l}.attn", l, w, [(R("qkv", l), "r", 2 * T[R("qkv", l)].size)] +
            ([(R("p", l), "w", T[R("p", l)].size)] if keep else []) + [(R("a", l), "w", T[R("a", l)].size)],
            sub=att_sub, count=B * d["kv"], causal=CAUSAL, mkn=att_mkn,
            access={R("p", l): 4} if keep else None)   # scores write, softmax read + write, PV read
        gemm(f"L{l}.o_proj", l, w, M, n_a, H, R("a", l), f"Wo_L{l}", R("xm", l), coll=coll)
        gemm(f"L{l}.ffn_gu", l, w, M, H, 2 * F, R("xm", l), f"Wgu_L{l}", R("fgu", l),
             extra=[(R("fh", l), "w", T[R("fh", l)].size)])
        if l in routed:
            n_tok = sum(routed[l].values())
            add(Op(f"L{l}.moe_gu", l, "multi", M=n_tok, K=H, N=2 * Fe,
                   operands=[Operand(R("eh", l), "w", n_tok * Fe * ab)],
                   sub=[{"M": n, "K": H, "N": 2 * Fe, "ifmap": R("xm", l), "filter": f"Wegu_L{l}_E{e}",
                         "ofmap": R("egu", l)} for e, n in routed[l].items()]), w)
            add(Op(f"L{l}.moe_down", l, "multi", M=n_tok, K=Fe, N=H, collective_bytes=coll,
                   sub=[{"M": n, "K": Fe, "N": H, "ifmap": R("eh", l), "filter": f"Wed_L{l}_E{e}",
                         "ofmap": "t_moe"} for e, n in routed[l].items()]), w)

    def saved_names(l):
        return ("qkv", "p", "a", "xm", "fgu", "fh") + (("egu", "eh") if l in routed else ())

    # ======================= forward =======================
    raw("embed", 0, 0, [(R("x", 0), "w", T[R("x", 0)].size)])
    for l in range(L_sim):
        w = l
        if ckpt:   # checkpoint of the layer input (one shard per chip)
            raw(f"L{l}.save_x", l, w, [("r_x", "r", T[f"Xc_L{l}"].size), (f"Xc_L{l}", "w", T[f"Xc_L{l}"].size)])
        forward_layer(l, w, keep=not ckpt)
        gemm(f"L{l}.ffn_down", l, w, M, F, H, R("fh", l), f"Wd_L{l}", R("x", l + 1), coll=coll)
    # ======================= gap (the other layers of the model) =======================
    # (not needed when the simulated layers already separate the two passes: `inter_pass_gap: false`, default when
    # all layers are simulated)
    use_gap = bool(exp.workload["phases"]["train"].get("inter_pass_gap", L_sim < L_total))
    gap_ops = (int(exp.exp.get("placement", {}).get("lookahead_ops", 4)) + 1) if use_gap else 0
    gap_first = len(ops)
    for i in range(gap_ops):
        raw(f"gap{i}", L_sim - 1, L_sim - 1, [])
    # ======================= backward =======================
    raw("loss", L_sim - 1, L_sim, [("g_x", "w", T["g_x"].size)])
    for l in range(L_sim - 1, -1, -1):
        w = L_sim + (L_sim - 1 - l)
        if ckpt:
            # restore the layer input (all-gather of the checkpoint shards) and recompute the forward pass
            raw(f"L{l}.load_x", l, w, [(f"Xc_L{l}", "r", T[f"Xc_L{l}"].size), (R("x", l), "w", T[R("x", l)].size)],
                coll=coll if tp > 1 else 0)
            forward_layer(l, w, keep=True)
        if l in routed:
            n_tok = sum(routed[l].values())
            add(Op(f"L{l}.bw_moe_down", l, "multi", M=n_tok, K=H, N=Fe,
                   sub=[{"M": n, "K": H, "N": Fe, "ifmap": "g_x", "filter": f"Wed_L{l}_E{e}", "ofmap": "g_eh"}
                        for e, n in routed[l].items()] +
                       [{"M": Fe, "K": n, "N": H, "ifmap": R("eh", l), "filter": "g_x", "ofmap": f"gWed_L{l}_E{e}",
                         "read": [(f"gWed_L{l}_E{e}", T[f"gWed_L{l}_E{e}"].size)]} for e, n in routed[l].items()]), w)
            raw(f"L{l}.bw_moe_silu", l, w, [("g_eh", "r", n_tok * Fe * ab), (R("egu", l), "r", n_tok * 2 * Fe * ab),
                                            ("g_egu", "w", n_tok * 2 * Fe * ab)])
            add(Op(f"L{l}.bw_moe_gu", l, "multi", M=n_tok, K=2 * Fe, N=H,
                   sub=[{"M": n, "K": 2 * Fe, "N": H, "ifmap": "g_egu", "filter": f"Wegu_L{l}_E{e}", "ofmap": "t_moe"}
                        for e, n in routed[l].items()] +
                       [{"M": H, "K": n, "N": 2 * Fe, "ifmap": R("xm", l), "filter": "g_egu",
                         "ofmap": f"gWegu_L{l}_E{e}", "read": [(f"gWegu_L{l}_E{e}", T[f"gWegu_L{l}_E{e}"].size)]}
                        for e, n in routed[l].items()]), w)
        # FFN down: Y = Fh Wd
        gemm(f"L{l}.bw_ffn_down_dx", l, w, M, H, F, "g_x", f"Wd_L{l}", "g_fh")
        gemm(f"L{l}.bw_ffn_down_dw", l, w, F, M, H, R("fh", l), "g_x", f"gWd_L{l}",
             extra=[(f"gWd_L{l}", "r", T[f"gWd_L{l}"].size)])
        # FFN gate/up: SiLU backward (reads the pre-activations), then the two GEMMs
        raw(f"L{l}.bw_silu", l, w, [("g_fh", "r", T["g_fh"].size), (R("fgu", l), "r", T[R("fgu", l)].size),
                                    ("g_fgu", "w", T["g_fgu"].size)])
        gemm(f"L{l}.bw_ffn_gu_dx", l, w, M, 2 * F, H, "g_fgu", f"Wgu_L{l}", "g_xm", coll=coll)
        gemm(f"L{l}.bw_ffn_gu_dw", l, w, H, M, 2 * F, R("xm", l), "g_fgu", f"gWgu_L{l}",
             extra=[(f"gWgu_L{l}", "r", T[f"gWgu_L{l}"].size)])
        # attention output projection
        gemm(f"L{l}.bw_o_proj_dx", l, w, M, H, n_a, "g_xm", f"Wo_L{l}", "g_a")
        gemm(f"L{l}.bw_o_proj_dw", l, w, n_a, M, H, R("a", l), "g_xm", f"gWo_L{l}",
             extra=[(f"gWo_L{l}", "r", T[f"gWo_L{l}"].size)])
        # attention: dV = P^T dA, dP = dA V^T, softmax backward, dQ = dS K, dK = dS^T Q
        raw(f"L{l}.bw_attn", l, w, [("g_a", "r", T["g_a"].size), (R("p", l), "r", 2 * T[R("p", l)].size),
                                    (R("qkv", l), "r", 2 * T[R("qkv", l)].size), ("g_qkv", "w", T["g_qkv"].size)],
            sub=[(m_, k_, n_, 2.0) for (m_, k_, n_, _) in att_sub], count=B * d["kv"], causal=CAUSAL, mkn=att_mkn,
            access={R("p", l): 4})   # dV read, dP / dS read + write, dQ / dK read
        # QKV projection
        gemm(f"L{l}.bw_qkv_dw", l, w, H, M, n_qkv, R("x", l), "g_qkv", f"gWqkv_L{l}",
             extra=[(f"gWqkv_L{l}", "r", T[f"gWqkv_L{l}"].size)])
        gemm(f"L{l}.bw_qkv_dx", l, w, M, n_qkv, H, "g_qkv", f"Wqkv_L{l}", "g_x", coll=coll,
             extra=[("g_xm", "r", T["g_xm"].size)])   # residual path

    # ---- Tier 1 capacity of the simulated part and the gap tensor ----
    cap_total = exp.tier1_ratio * exp.memory["offchip_capacity_gb"] * GB
    shared = sum(t.size for t in T.values() if t.layer < 0)
    per_layer = max(sum(t.size for t in T.values() if t.layer == l) for l in range(L_sim))
    ws = shared + per_layer
    cap = min(cap_total, ws) + max(0.0, cap_total - ws) * L_sim / L_total
    block = int(exp.sim.get("placement_unit_kb", 2048) * KB)
    if use_gap:
        gap_bytes = max(block, (int(cap) // block - 1) * block)
        act("gap", gap_bytes)
        ops[gap_first].operands = [Operand("gap", "w", 0)]   # fills Tier 1, no traffic of its own
    return Window(name="train", phase="train", context_len=S, tensors=T, ops=ops, layers_simulated=L_sim,
                  layers_total=L_total, op_window=op_window, tier1_capacity=float(cap))


def classify_hot(exp, window):
    """Mark the tensors that are accessed more than `hotness_threshold` times within a layer as hot.

    Must be called after ScaleSimRunner.annotate_window (the operand bytes include the re-fetches).
    Returns {tensor: max accesses within a layer}.
    """
    thr = int(exp.exp.get("concordia", {}).get("hotness_threshold", 5))
    counts = {}
    for op in window.ops:
        per_tensor = {}
        for o in op.operands:
            t = window.tensors[o.tensor]
            n = max(1, int(round(o.bytes / max(t.size, 1))))
            per_tensor[o.tensor] = per_tensor.get(o.tensor, 0) + n
        for name, n in op.access_count.items():
            per_tensor[name] = max(per_tensor.get(name, 0), n)
        for name, n in per_tensor.items():
            if name == "gap":
                continue
            k = (name, op.layer)
            counts[k] = counts.get(k, 0) + n
    best = {}
    for (name, _), n in counts.items():
        best[name] = max(best.get(name, 0), n)
    for name, t in window.tensors.items():
        t.hot = best.get(name, 0) > thr
    return best


def train_footprint_bytes(exp):
    """Off-chip memory footprint per chip of the full model (all layers) of one training iteration."""
    w = build_train_window(exp)
    per_layer = sum(t.size for t in w.tensors.values() if t.layer >= 0) / w.layers_simulated
    shared = sum(t.size for t in w.tensors.values() if t.layer < 0 and t.name != "gap")
    return per_layer * w.layers_total + shared
