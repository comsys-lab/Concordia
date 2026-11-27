"""Analytical compute time of the non-GEMM operators (normalization, RoPE, softmax, activation, residual add).

SCALE-Sim only models the GEMM/GEMV operators. The element-wise operators of a transformer layer are assumed to
run on the same PE arrays: an operator that needs c multiply-accumulate-equivalent steps per element over a
rows x cols tensor takes the time of a (rows x c x cols) GEMM, i.e. the SCALE-Sim cycle equation with K = c:

    cycles = (2R + C + rows - 1) * ceil(c / R) * ceil(cols / pods / C)

The time is added to the compute time of the GEMM op that the operator is fused with:
    qkv      : RMSNorm of the layer input (M x H), RoPE of the projected Q/K (M x (q + kv heads) x head_dim)
    attn     : softmax over the attention scores (queries x keys per (sequence, KV head), causal part only)
    o_proj   : residual add (M x H)
    ffn_gu   : RMSNorm (M x H), SiLU(gate) * up (M x F)
    ffn_down : residual add (M x H)
    moe_gu   : SiLU(gate) * up per used expert;  moe_down : add to the shared expert output
steps_per_element: 1 for add/multiply and one step per result bit for the digit-recurrence operations (exp,
divide, reciprocal square root) -> 16 for BF16.
Configuration: accelerator.non_gemm in the system YAML ({enabled: false} or a missing section disables it).
"""
from .scalesim_runner import gemm_cycles, pod_config

DEFAULT_STEPS = {
    "rmsnorm": 3,      # square + accumulate, scale by the reciprocal RMS (one rsqrt per token is negligible)
    "rope": 4,         # 2 multiplies + 2 add/sub per element pair
    "softmax": 34,     # scale/mask + running max (2), exp (16; the sum is folded into this pass), divide (16)
    "silu_mul": 18,    # exp (16) for the sigmoid, 2 multiplies
    "residual": 1,
}


def config(exp):
    ng = exp.accel.get("non_gemm") or {}
    if not ng.get("enabled", False):
        return None
    steps = dict(DEFAULT_STEPS)
    steps.update(ng.get("steps_per_element") or {})
    return {"steps": steps, "pc": pod_config(exp)}


def op_operators(exp, op):
    """Non-GEMM operators fused with a GEMM op: list of (operator, rows, cols, repetitions)."""
    m = exp.model
    tp = exp.workload["parallelism"]["tp"]
    H, hd = m["hidden"], m["head_dim"]
    q_chip, kv_chip = m["num_q_heads"] // tp, m["num_kv_heads"] // tp
    F_chip = m["ffn_hidden"] // tp
    kind = op.name.split(".")[-1]
    if kind == "qkv":
        return [("rmsnorm", op.M, H, 1), ("rope", op.M, (q_chip + kv_chip) * hd, 1)]
    if kind == "attn":
        return [("softmax", op.M, op.N, op.count * op.causal)]
    if kind == "o_proj":
        return [("residual", op.M, H, 1)]
    if kind == "ffn_gu":
        return [("rmsnorm", op.M, H, 1), ("silu_mul", op.M, F_chip, 1)]
    if kind == "ffn_down":
        return [("residual", op.M, H, 1)]
    if kind == "moe_gu" and op.kind == "multi":   # training graph
        return [("silu_mul", g["M"], g["N"] // 2, 1) for g in op.sub]
    if kind == "moe_gu":      # one SiLU(gate) * up pass per used expert
        return [("silu_mul", m_e, n_e // 2, 1) for (m_e, _, n_e, _) in op.sub]
    if kind == "moe_down":    # sum of the routed expert output and the shared expert output
        return [("residual", op.M, H, 1)] if op.M else []
    # training, backward pass: the derivative of an element-wise operator costs about as much as the operator
    if kind == "bw_attn":
        return [("softmax", op.M, op.N, op.count * op.causal)]
    if kind == "bw_ffn_gu_dx":
        return [("silu_mul", op.M, F_chip, 1), ("rmsnorm", op.M, H, 1)]
    if kind == "bw_qkv_dx":
        return [("rmsnorm", op.M, H, 1), ("rope", op.M, (q_chip + kv_chip) * hd, 1)]
    if kind in ("bw_o_proj_dx", "bw_ffn_down_dx"):
        return [("residual", op.M, H, 1)]
    return []


def op_cycles(exp, op, cfg=None):
    cfg = cfg if cfg is not None else config(exp)
    if not cfg:
        return 0.0
    return sum(gemm_cycles(rows, cfg["steps"][name], cols, cfg["pc"]) * rep
               for name, rows, cols, rep in op_operators(exp, op))
