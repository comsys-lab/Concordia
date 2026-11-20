"""Section 2 baseline: conventional flash-based tiered memory.

Every Tier 2 access goes through the conventional FTL path (per-page translation and mapping update).
lpn_alloc = default    : Tier 2 PAs (= LPNs) come from the host page frame allocator of an aged system
                         (non-contiguous LPNs, Fig. 6 'Default')
lpn_alloc = contiguous : contiguous LPNs are allocated to all migrated pages (Fig. 6 'Contiguous')
"""
from ..core.lpn_alloc import ContiguousAllocator, RandomAllocator
from ..core.t2_policy_base import Tier2Policy


class ConventionalPolicy(Tier2Policy):
    name = "conventional"

    def __init__(self, exp, n_units, units_per_block, block_units_fn, lpn_alloc="default", seed=1):
        super().__init__(exp, n_units, units_per_block, block_units_fn, seed)
        self.lpn_alloc = lpn_alloc
        if lpn_alloc == "contiguous":
            self.alloc = ContiguousAllocator(0, n_units)
        else:
            self.alloc = RandomAllocator(0, n_units, seed)
        self.name = f"conventional-{lpn_alloc}"

    def initial_alloc(self, block, hot):
        return self.alloc.alloc(self.block_units(block))

    def alloc_write(self, block, hot, nunits):
        return self.alloc.alloc(nunits), 0

    def release(self, block, hot, units):
        self.alloc.free(units)
