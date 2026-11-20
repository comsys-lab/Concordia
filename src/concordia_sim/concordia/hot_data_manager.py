"""Hot Data Manager (Section 3.2, Fig. 9).

Inference: hot data is identified from runtime-provided metadata (no access counting):
  * decode : model parameters and KV cache entries (reused at every decode step)
  * prefill (disaggregated serving): model parameters (reused across requests)
The model graph already tags tensors accordingly (Tensor.hot). `hotness_threshold` is used for the
Section 2 analysis (Fig. 3), where hot data = pages accessed more than 5 times in the reuse scope.

Tier 2 write upper bound per reservation window (Section 3.3): the first prefill request / decode step uses
the conventional path and records the number of hot pages written to Tier 2; subsequent windows reserve that
many LPNs (+ the KV cache growth estimated from runtime metadata).
"""


class HotDataManager:
    def __init__(self, cfg=None):
        cfg = cfg or {}
        self.threshold = int(cfg.get("hotness_threshold", 5))
        self.extra_units = int(cfg.get("upper_bound_margin_units", 0))
        self.recorded_hot_write_units = {}

    def is_hot(self, block_info):
        return bool(block_info.hot)

    def record_first_window(self, window_type, hot_write_units):
        self.recorded_hot_write_units[window_type] = hot_write_units

    def upper_bound(self, window_type, kv_growth_units=0):
        return self.recorded_hot_write_units.get(window_type, 0) + kv_growth_units + self.extra_units


def hot_access_counts(per_op_accesses, scope_of_op):
    """Count accesses of every block within its reuse scope (Section 2.3 definition)."""
    counts = {}
    for i, acc in enumerate(per_op_accesses):
        s = scope_of_op(i)
        for a in acc:
            k = (a.block, s)
            counts[k] = counts.get(k, 0) + 1
    return counts
