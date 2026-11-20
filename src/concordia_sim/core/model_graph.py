"""LLM -> per-chip operator graph (GEMM/GEMV only) and tensor metadata.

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
    kind: str                     # gemm | attn
    M: int
    K: int
    N: int
    count: int = 1                # identical GEMMs executed back-to-back
    causal: float = 1.0           # fraction of the attention GEMM work that is executed (causal mask)
    roles: dict = field(default_factory=dict)  # ifmap/filter/ofmap -> tensor name (GEMM)
    collective_bytes: int = 0     # all-reduce payload after this op
    operands: List[Operand] = field(default_factory=list)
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
    token_bytes = hd * kvb
    regions = B * kv_chip * 2  # (sequence, kv head, K|V)
    region_bytes = ctx_max * token_bytes
    # In inference decode, KV cache entries are hot (reused every decode step). In disaggregated prefill the
    # KV cache is produced once and shipped to the decode instance (not hot for the prefill instance).
    t[f"KV_L{layer}"] = Tensor(f"KV_L{layer}", "kv", regions * region_bytes, layer, hot=(phase == "decode"),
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
    return {
        "act_x": Tensor("act_x", "act", M * H * ab),
        "act_q": Tensor("act_q", "act", M * q_chip * hd * ab),
        "act_attn": Tensor("act_attn", "act", M * q_chip * hd * ab),
        "act_o": Tensor("act_o", "act", M * H * ab),
        "act_ffn": Tensor("act_ffn", "act", M * F_chip * ab),
    }


def build_window(exp, phase, context_len=None, step=0):
    """Build the operator list of one reservation window.

    phase = 'prefill': one prefill request batch (batch x input_len tokens)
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
    if phase == "prefill":
        S = ph["input_len"]
        M = B * S
        ctx_max = S
    else:
        S = 1
        M = B
        ctx_max = ph["input_len"] + ph["output_len"]
        if context_len is None:
            context_len = ph["input_len"] + step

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
            op.operands.append(Operand(kv.name, "w", B * S * kv_chip * 2 * hd * kvb, part=("kv_prefix", S)))
        else:
            op.operands.append(Operand(kv.name, "w", B * kv_chip * 2 * hd * kvb, part=("kv_token", context_len)))
        ops.append(op)
        # ---- attention (fused): per (sequence, kv head) QK^T and PV ----
        if phase == "prefill":
            Lq, Lk = S, S
            causal = 0.5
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
    name = f"{phase}" if phase == "prefill" else f"decode_ctx{context_len}"
    return Window(name=name, phase=phase, context_len=context_len or S, tensors=tensors, ops=ops,
                  layers_simulated=L_sim, layers_total=L_total)


def footprint_bytes(exp, phase, include_layers=None):
    """Off-chip memory footprint per chip of the full model (all layers) for the given phase."""
    w = build_window(exp, phase, step=exp.workload["phases"][phase].get("output_len", 0) if phase == "decode" else 0)
    per_layer = sum(t.size for t in w.tensors.values() if t.layer >= 0) / w.layers_simulated
    shared = sum(t.size for t in w.tensors.values() if t.layer < 0)
    L = include_layers or w.layers_total
    return per_layer * L + shared
