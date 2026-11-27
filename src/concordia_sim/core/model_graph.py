"""LLM -> per-chip operator graph (GEMM/GEMV only) and tensor metadata.

Mixture-of-Experts models (model YAML `moe`): every `layer_step`-th layer has, in addition to the dense FFN
(the shared expert), `num_experts` routed experts. Each token is routed to `top_k` experts chosen uniformly at
random (Section 2.3: conservative assumption; the selection is re-drawn for every window). With expert
parallelism `ep` the experts are distributed over the chips (num_experts / ep whole experts per chip, not split
by tensor parallelism); the modeled chip holds experts 0 .. num_experts/ep - 1. The router GEMM (hidden x
num_experts) is negligible and not modeled.

Only GEMM/GEMV operations are modeled (non-GEMM ops such as softmax, norm, RoPE are ignored in both
compute time and traffic). Tensor parallelism follows Megatron-LM: QKV / FFN gate-up are column parallel,
attention output / FFN down are row parallel and followed by an all-reduce.

Attention is modeled as a fused (FlashAttention-like) kernel: the score/probability matrices stay on chip.
"""
from dataclasses import dataclass, field
from typing import List, Optional


@dataclass
class Tensor:
    name: str
    kind: str            # weight | kv | act
    size: int            # bytes
    layer: int = -1      # -1 for buffers shared by all layers (activations)
    hot: bool = False    # hot data according to runtime metadata (Section 3.2)
    # KV cache layout: regions of `region_bytes` (one per (sequence, kv head, K|V)), each holding up to
    # `region_tokens` tokens of `token_bytes` bytes.
    region_bytes: int = 0
    region_tokens: int = 0
    token_bytes: int = 0
    num_regions: int = 0
    va_base: int = 0     # assigned by AddressSpace


@dataclass
class Operand:
    tensor: str
    rw: str              # r | w
    bytes: int           # off-chip bytes transferred (including re-fetch)
    # accessed part of the tensor: None = whole tensor; ("kv_prefix", tokens) = first `tokens` tokens of every
    # KV region; ("kv_token", t) = token t of every KV region (append)
    part: Optional[tuple] = None


@dataclass
class Op:
    name: str
    layer: int
    kind: str                     # gemm | attn | moe (several expert GEMMs executed back-to-back) |
                                  # raw / multi (training, see train_graph)
    M: int
    K: int
    N: int
    count: int = 1                # identical GEMMs executed back-to-back
    causal: float = 1.0           # fraction of the attention GEMM work that is executed (causal mask)
    roles: dict = field(default_factory=dict)  # ifmap/filter/ofmap -> tensor name (GEMM)
    collective_bytes: int = 0     # all-reduce payload after this op
    sub: List[tuple] = field(default_factory=list)   # kind 'moe': (M, K, N, filter tensor) per used expert
    operands: List[Operand] = field(default_factory=list)
    # number of accesses of a tensor that the operands of this op stand for (default: derived from the operand
    # bytes, see train_graph.classify_hot)
    access_count: dict = field(default_factory=dict)
    compute_cycles: float = 0.0   # filled by scalesim_runner
    # filled by the performance model
    t_compute: float = 0.0


@dataclass
class Window:
    """A reservation window: one prefill request or one decode step (Section 3.3)."""
    name: str
    phase: str
    context_len: int
    tensors: dict
    ops: List[Op]
    layers_simulated: int
    layers_total: int
    op_window: Optional[list] = None   # reservation window of every op (training: one per layer and pass)
    tier1_capacity: float = 0.0        # > 0: Tier 1 capacity (bytes) to simulate (training, see train_graph)


def prefill_chunk(exp):
    """Chunked prefill: tokens per sequence processed per pass over the layers (None / 0 = whole prompt)."""
    ph = exp.workload["phases"].get("prefill", {})
    c = ph.get("chunk_tokens")
    if not c or c >= ph["input_len"]:
        return 0
    return int(c)


def prefill_chunks(exp):
    """Number of chunks of one prefill request (1 = monolithic)."""
    c = prefill_chunk(exp)
    return 1 if not c else -(-exp.workload["phases"]["prefill"]["input_len"] // c)


def moe_config(exp):
    """MoE description of the model or None: num_experts, top_k, expert_ffn_hidden, layer_step, per-chip experts."""
    moe = exp.model.get("moe")
    if not moe:
        return None
    ep = int(exp.workload["parallelism"].get("ep") or 1)
    c = {"num_experts": int(moe["num_experts"]), "top_k": int(moe.get("top_k", 1)),
         "expert_ffn_hidden": int(moe["expert_ffn_hidden"]), "layer_step": int(moe.get("layer_step", 1)), "ep": ep}
    if c["num_experts"] % ep:
        raise ValueError("num_experts must be divisible by the expert parallelism")
    c["experts_chip"] = c["num_experts"] // ep
    return c


def is_moe_layer(moe, layer):
    return bool(moe) and (layer % moe["layer_step"] == moe["layer_step"] - 1)


def expert_popularity(exp, moe, layer):
    """Selection probability of every expert of an MoE layer, or None for the uniform selection.

    workload `moe_routing: {distribution: zipf, exponent: s}` (Section 4.2, expert selection skewness): the
    expert of rank r is selected with probability proportional to r^-s. The popularity ranking is drawn
    independently for every layer (seed = [seed, layer]) and is the same in every window.
    """
    import numpy as np
    routing = exp.workload.get("moe_routing") or {}
    dist = routing.get("distribution", "uniform")
    if dist == "uniform":
        return None
    if dist != "zipf":
        raise ValueError(f"unknown moe_routing.distribution: {dist}")
    E = moe["num_experts"]
    p = 1.0 / np.arange(1, E + 1) ** float(routing.get("exponent", 1.2))
    p /= p.sum()
    rank_of = np.random.default_rng([int(exp.exp.get("seed", 1)), layer, 0x7a69]).permutation(E)
    return p[rank_of]


def route_tokens(exp, moe, layer, tokens, step):
    """Tokens routed to each expert of the modeled chip: {expert id: tokens}.

    Uniformly random selection by default; Zipfian with workload `moe_routing` (see expert_popularity)."""
    import numpy as np
    seed = int(exp.exp.get("seed", 1))
    rng = np.random.default_rng([seed, layer, int(step or 0)])
    E, k = moe["num_experts"], moe["top_k"]
    prob = expert_popularity(exp, moe, layer)
    if prob is not None:
        if k == 1:
            sel = rng.choice(E, size=tokens, p=prob)
        else:   # k distinct experts per token, weighted without replacement (Gumbel top-k)
            keys = np.log(prob)[None, :] + rng.gumbel(size=(tokens, E))
            sel = np.argsort(-keys, axis=1)[:, :k].ravel()
    elif k == 1:
        sel = rng.integers(0, E, size=tokens)
    else:
        sel = np.argsort(rng.random((tokens, E)), axis=1)[:, :k].ravel()
    cnt = np.bincount(sel, minlength=E)[:moe["experts_chip"]]
    return {int(e): int(n) for e, n in enumerate(cnt) if n > 0}


def _layer_tensors(exp, phase, layer, B, ctx_max):
    m = exp.model
    tp = exp.workload["parallelism"]["tp"]
    H, hd = m["hidden"], m["head_dim"]
    q_chip, kv_chip = m["num_q_heads"] // tp, m["num_kv_heads"] // tp
    F_chip = m["ffn_hidden"] // tp
    wb = exp.dtype_bytes("weight")
    kvb = exp.dtype_bytes("kv_cache")
    t = {}
    t[f"Wqkv_L{layer}"] = Tensor(f"Wqkv_L{layer}", "weight", H * (q_chip + 2 * kv_chip) * hd * wb, layer, hot=True)
    t[f"Wo_L{layer}"] = Tensor(f"Wo_L{layer}", "weight", q_chip * hd * H * wb, layer, hot=True)
    t[f"Wgu_L{layer}"] = Tensor(f"Wgu_L{layer}", "weight", H * 2 * F_chip * wb, layer, hot=True)
    t[f"Wd_L{layer}"] = Tensor(f"Wd_L{layer}", "weight", F_chip * H * wb, layer, hot=True)
    moe = moe_config(exp)
    if is_moe_layer(moe, layer):   # routed experts: whole experts on this chip (expert parallelism)
        Fe = moe["expert_ffn_hidden"]
        for e in range(moe["experts_chip"]):
            t[f"Wegu_L{layer}_E{e}"] = Tensor(f"Wegu_L{layer}_E{e}", "weight", H * 2 * Fe * wb, layer, hot=True)
            t[f"Wed_L{layer}_E{e}"] = Tensor(f"Wed_L{layer}_E{e}", "weight", Fe * H * wb, layer, hot=True)
    token_bytes = hd * kvb
    regions = B * kv_chip * 2  # (sequence, kv head, K|V)
    region_bytes = ctx_max * token_bytes
    # In inference decode, KV cache entries are hot (reused every decode step). In disaggregated prefill the
    # KV cache is produced once and shipped to the decode instance (not hot for the prefill instance), unless
    # the prompt is processed in chunks: then every chunk attends to the KV entries of the previous chunks.
    kv_hot = phase == "decode" or bool(prefill_chunk(exp))
    t[f"KV_L{layer}"] = Tensor(f"KV_L{layer}", "kv", regions * region_bytes, layer, hot=kv_hot,
                               region_bytes=region_bytes, region_tokens=ctx_max, token_bytes=token_bytes,
                               num_regions=regions)
    return t


def _act_tensors(exp, M):
    m = exp.model
    tp = exp.workload["parallelism"]["tp"]
    H, hd = m["hidden"], m["head_dim"]
    q_chip, kv_chip = m["num_q_heads"] // tp, m["num_kv_heads"] // tp
    F_chip = m["ffn_hidden"] // tp
    ab = exp.dtype_bytes("activation")
    moe = moe_config(exp)
    extra = {}
    if moe:   # expert FFN intermediate of the tokens routed to this chip (expected number of tokens)
        m_chip = max(1, -(-M * moe["top_k"] // moe["ep"]))
        extra["act_moe"] = Tensor("act_moe", "act", m_chip * moe["expert_ffn_hidden"] * ab)
    return {
        **extra,
        "act_x": Tensor("act_x", "act", M * H * ab),
        "act_q": Tensor("act_q", "act", M * q_chip * hd * ab),
        "act_attn": Tensor("act_attn", "act", M * q_chip * hd * ab),
        "act_o": Tensor("act_o", "act", M * H * ab),
        "act_ffn": Tensor("act_ffn", "act", M * F_chip * ab),
    }


def build_window(exp, phase, context_len=None, step=0):
    """Build the operator list of one reservation window.

    phase = 'prefill': one prefill request batch (batch x input_len tokens); with chunked prefill
                       (workload phases.prefill.chunk_tokens) one chunk: `step` = chunk index, the KV cache holds
                       step x chunk_tokens tokens before the chunk
    phase = 'decode' : one decode step, the KV cache holds `context_len` tokens before the step
    """
    m = exp.model
    wl = exp.workload
    tp = wl["parallelism"]["tp"]
    H, hd = m["hidden"], m["head_dim"]
    q_chip, kv_chip = m["num_q_heads"] // tp, m["num_kv_heads"] // tp
    group = q_chip // kv_chip
    F_chip = m["ffn_hidden"] // tp
    ab = exp.dtype_bytes("activation")
    kvb = exp.dtype_bytes("kv_cache")
    L_total = m["num_layers"]
    L_sim = int(exp.sim.get("layers_simulated") or L_total)
    L_sim = min(L_sim, L_total)

    ph = wl["phases"][phase]
    B = ph["batch"]
    chunk = prefill_chunk(exp) if phase == "prefill" else 0
    if phase == "prefill":
        ctx_max = ph["input_len"]
        if chunk:
            context_len = min(step * chunk, ctx_max - chunk)   # tokens already in the KV cache
            S = chunk
        else:
            context_len = 0
            S = ctx_max
        M = B * S
    else:
        S = 1
        M = B
        ctx_max = ph["input_len"] + ph["output_len"]
        if context_len is None:
            context_len = ph["input_len"] + step

    moe = moe_config(exp)
    tensors = {}
    ops = []
    tensors.update(_act_tensors(exp, M))
    for l in range(L_sim):
        lt = _layer_tensors(exp, phase, l, B, ctx_max)
        tensors.update(lt)
        kv = lt[f"KV_L{l}"]
        n_qkv = (q_chip + 2 * kv_chip) * hd
        # ---- QKV projection (+ write of the new K/V entries into the KV cache) ----
        op = Op(f"L{l}.qkv", l, "gemm", M=M, K=H, N=n_qkv,
                roles={"ifmap": "act_x", "filter": f"Wqkv_L{l}", "ofmap": "act_q"})
        if phase == "prefill":
            op.operands.append(Operand(kv.name, "w", B * S * kv_chip * 2 * hd * kvb,
                                       part=("kv_range", context_len, S)))
        else:
            op.operands.append(Operand(kv.name, "w", B * kv_chip * 2 * hd * kvb, part=("kv_token", context_len)))
        ops.append(op)
        # ---- attention (fused): per (sequence, kv head) QK^T and PV ----
        if phase == "prefill":
            Lq, Lk = S, context_len + S
            causal = (context_len + 0.5 * S) / Lk    # causal mask applies within the chunk only
        else:
            Lq, Lk = 1, context_len + 1
            causal = 1.0
        att = Op(f"L{l}.attn", l, "attn", M=group * Lq, K=hd, N=Lk, count=B * kv_chip, causal=causal)
        att.roles = {"q": "act_q", "kv": kv.name, "out": "act_attn"}
        ops.append(att)
        # ---- attention output projection + all-reduce ----
        ops.append(Op(f"L{l}.o_proj", l, "gemm", M=M, K=q_chip * hd, N=H,
                      roles={"ifmap": "act_attn", "filter": f"Wo_L{l}", "ofmap": "act_o"},
                      collective_bytes=M * H * ab))
        # ---- FFN gate/up (SiLU * up fused into the epilogue) ----
        ops.append(Op(f"L{l}.ffn_gu", l, "gemm", M=M, K=H, N=2 * F_chip,
                      roles={"ifmap": "act_o", "filter": f"Wgu_L{l}", "ofmap": "act_ffn"}))
        # ---- FFN down + all-reduce ----
        ops.append(Op(f"L{l}.ffn_down", l, "gemm", M=M, K=F_chip, N=H,
                      roles={"ifmap": "act_ffn", "filter": f"Wd_L{l}", "ofmap": "act_x"},
                      collective_bytes=M * H * ab))
        # ---- routed experts of an MoE layer (the dense FFN above is the shared expert) ----
        if is_moe_layer(moe, l):
            Fe = moe["expert_ffn_hidden"]
            routed = route_tokens(exp, moe, l, M, step if phase == "decode" else (step or 0))
            n_tok = sum(routed.values())
            ops.append(Op(f"L{l}.moe_gu", l, "moe", M=n_tok, K=H, N=2 * Fe,
                          roles={"ifmap": "act_o", "ofmap": "act_moe"},
                          sub=[(n, H, 2 * Fe, f"Wegu_L{l}_E{e}") for e, n in routed.items()]))
            # the expert outputs are exchanged between the chips of the expert-parallel group
            ops.append(Op(f"L{l}.moe_down", l, "moe", M=n_tok, K=Fe, N=H,
                          roles={"ifmap": "act_moe", "ofmap": "act_x"},
                          sub=[(n, Fe, H, f"Wed_L{l}_E{e}") for e, n in routed.items()],
                          collective_bytes=M * H * ab))
    if phase == "prefill":
        name = f"prefill_ctx{context_len}" if chunk else "prefill"
    else:
        name = f"decode_ctx{context_len}"
    return Window(name=name, phase=phase, context_len=(context_len + S) if phase == "prefill" else context_len, tensors=tensors, ops=ops,
                  layers_simulated=L_sim, layers_total=L_total)


def footprint_bytes(exp, phase, include_layers=None):
    """Off-chip memory footprint per chip of the full model (all layers) for the given phase."""
    w = build_window(exp, phase, step=exp.workload["phases"][phase].get("output_len", 0) if phase == "decode" else 0)
    per_layer = sum(t.size for t in w.tensors.values() if t.layer >= 0) / w.layers_simulated
    shared = sum(t.size for t in w.tensors.values() if t.layer < 0)
    L = include_layers or w.layers_total
    return per_layer * L + shared
