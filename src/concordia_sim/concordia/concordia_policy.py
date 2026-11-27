"""Concordia Tier 2 policy (Section 3): Concordia (contiguous=True) and Concordia-NC (contiguous=False).

* Hot data (model parameters / KV cache) written to Tier 2 uses reserved LPNs whose PPN allocation and
  mapping updates are pre-executed by a reservation command (RESERVE) at the beginning of the window.
* Reads of tracked hot data (written in a previous window, state TRACKED) carry PPNs and bypass the FTL
  translation (PPN-direct read). Reads of hot data written in the same window (state PENDING) use the
  conventional path.
* Promotion of tracked hot data releases the mapping; the invalidation is persisted together with the next
  reservation of the range (deferred TRIM).
* Cold data follows the conventional path (non-contiguous LPNs, per-page FTL operations).
"""
from ..core.lpn_alloc import ContiguousAllocator, RandomAllocator
from ..core.t2_policy_base import (Tier2Policy, READ_BYPASS, TRIM_DEFERRED, WRITE_STANDARD_RETURN_PPN)
from .cmd import CMD, PENDING, TRACKED
from .hot_data_manager import HotDataManager
from .t2_write_manager import T2WriteManager


class ConcordiaPolicy(Tier2Policy):
    name = "concordia"

    def __init__(self, exp, n_units, units_per_block, block_units_fn, contiguous=True, hot_units=0,
                 window_type="decode", seed=1):
        super().__init__(exp, n_units, units_per_block, block_units_fn, seed)
        self.contiguous = contiguous
        self.window_type = window_type
        self.name = "concordia" if contiguous else "concordia_nc"
        self.cmd = CMD()
        self.hdm = HotDataManager(exp.exp.get("concordia", {}))
        # The hot data region of the LPN space (Section 3.3 assigns a region of the extended LPN space to the
        # Hot Data Manager). Concordia-NC allocates hot data from the default (non-contiguous) allocator.
        hot_units = min(hot_units, n_units)
        if contiguous:
            self.hot_alloc = ContiguousAllocator(0, hot_units)
            self.cold_alloc = RandomAllocator(hot_units, n_units, seed)
        else:
            self.cold_alloc = RandomAllocator(0, n_units, seed)
            self.hot_alloc = self.cold_alloc
        self.twm = T2WriteManager(self.hot_alloc, contiguous)
        self.steady = False
        self.first_window_hot_units = 0

    # ----------------------------------------------------------------------------------
    def initial_alloc(self, block, hot):
        n = self.block_units(block)
        if hot:
            units = self.hot_alloc.alloc(n)
            self.cmd.track(block, units, TRACKED)
            return units
        return self.cold_alloc.alloc(n)

    def observe_first_window(self, events_copy0, blocks):
        # hot pages written to Tier 2 in every reservation window of the first (warm-up) trace window
        sub_of = getattr(self, "sub_of", lambda op: 0)
        per_sub = {}
        for e in events_copy0:
            if e.kind == "write" and e.cause == "demotion" and e.hot:
                s = sub_of(e.op)
                per_sub[s] = per_sub.get(s, 0) + self.block_units(e.block)
        self.first_window_hot_units = sum(per_sub.values())
        for s in range(getattr(self, "n_sub", 1)):
            self.hdm.record_first_window((self.window_type, s), per_sub.get(s, 0))

    def begin_window(self, sub=0):
        self.steady = True
        ub = self.hdm.upper_bound((self.window_type, sub))
        return self.twm.reserve((self.window_type, sub), ub, self.cmd)

    def alloc_write(self, block, hot, nunits):
        if hot:
            units, flags = self.twm.assign(nunits, self.steady)
            self.cmd.track(block, units, PENDING)
            return units, flags
        return self.cold_alloc.alloc(nunits), 0

    def overwrite_flags(self, block, hot):
        return WRITE_STANDARD_RETURN_PPN if hot else 0

    def read_flags(self, block, hot, written_in_this_window):
        if hot and not written_in_this_window:
            return READ_BYPASS
        return 0

    def trim_flags(self, block, hot):
        return TRIM_DEFERRED if hot else 0

    def release(self, block, hot, units):
        if hot:
            self.cmd.release(block)
            # released ranges return to the free range list and are reused by the next reservation
            self.hot_alloc.free(units)
        else:
            self.cold_alloc.free(units)

    def stats(self):
        s = dict(self.twm.stats)
        s["first_window_hot_write_units"] = self.first_window_hot_units
        s["cmd_max_tracked_blocks"] = self.cmd.max_tracked
        return s
