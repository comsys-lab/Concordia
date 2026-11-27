"""Tier 2 address/command policy interface.

A Tier2Policy decides which LPNs a Tier 2 write uses and which (extended) NVMe command each Tier 2 access
becomes. The baseline (Section 2) and Concordia (Section 3/4) only differ in this policy; the rest of the
pipeline (SCALE-Sim, tier simulation, MQSim, performance model) is shared.

Commands produced by a policy: Cmd(kind, units, flags)
  kind : R (read) | W (write) | T (trim) | RSV (reservation)
  flags: see src/mqsim/src/ssd/Concordia_Ext.h
"""
from dataclasses import dataclass, field
from typing import List

READ_BYPASS = 0x1
WRITE_STANDARD_RETURN_PPN = 0x1
WRITE_RESERVATION = 0x2
WRITE_PREEXECUTED = 0x3
TRIM_DEFERRED = 0x1


@dataclass
class Cmd:
    kind: str
    units: List[int]
    flags: int = 0
    hot: bool = False
    cause: str = ""
    nbytes: float = 0.0


class Tier2Policy:
    name = "base"

    def __init__(self, exp, n_units, units_per_block, block_units_fn, seed=1):
        self.exp = exp
        self.n_units = n_units
        self.units_per_block = units_per_block
        self.block_units = block_units_fn  # block id -> number of LPN units of the block
        self.seed = seed

    # ---- life cycle ----
    def initial_alloc(self, block, hot):
        """LPNs of a block that resides in Tier 2 at the beginning (before the warm-up window)."""
        raise NotImplementedError

    def observe_first_window(self, events_copy0, blocks):
        """Called with the events of the first (warm-up) window."""

    def set_subwindows(self, sub_of, n_sub):
        """Reservation windows of the trace window: sub_of(op index) -> window id, n_sub windows."""
        self.sub_of = sub_of
        self.n_sub = n_sub

    def begin_window(self, sub=0):
        """Commands issued at the beginning of reservation window `sub` of the steady-state window."""
        return []

    def alloc_write(self, block, hot, nunits):
        """LPNs + flags of a Tier 2 write of a block that needs a new location (demotion)."""
        raise NotImplementedError

    def read_flags(self, block, hot, written_in_this_window):
        return 0

    def overwrite_flags(self, block, hot):
        return 0

    def trim_flags(self, block, hot):
        return 0

    def release(self, block, hot, units):
        """LPNs released by a trim (promotion / deallocation)."""

    def stats(self):
        return {}
