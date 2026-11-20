"""Concordia Metadata Directory (CMD), Section 3.2-3.3, Fig. 11.

PPN Tracking Partition : VPN -> (PPN, state) for hot data in Tier 2 (state: PENDING, TRACKED, LOCKED_GC)
Reservation Partition  : one entry per reservation window type (prefill / decode in inference, one per layer in
                         training): Tier 2 write upper bound, start/end/next LPN; plus a free range list.
In the simulator the PPN itself is not known on the host side (it is managed inside MQSim), so entries track
the LPN units of each hot block and their state.
"""
from dataclasses import dataclass, field
from typing import Dict, List

PENDING, TRACKED, LOCKED_GC = "PENDING", "TRACKED", "LOCKED_GC"


@dataclass
class ReservationEntry:
    upper_bound: int = 0
    start_lpn: int = -1
    end_lpn: int = -1
    next_lpn: int = -1
    units: List[int] = field(default_factory=list)  # reserved units (contiguous for Concordia)
    cursor: int = 0

    def remaining(self):
        return len(self.units) - self.cursor

    def take(self, n):
        out = self.units[self.cursor:self.cursor + n]
        self.cursor += len(out)
        self.next_lpn = self.units[self.cursor] if self.cursor < len(self.units) else self.end_lpn
        return out


class CMD:
    def __init__(self):
        self.ppn_tracking: Dict[int, dict] = {}         # block -> {"units": [...], "state": ...}
        self.reservation: Dict[str, ReservationEntry] = {}
        self.free_ranges = []
        self.max_tracked = 0

    def track(self, block, units, state):
        self.ppn_tracking[block] = {"units": list(units), "state": state}
        self.max_tracked = max(self.max_tracked, len(self.ppn_tracking))

    def set_state(self, block, state):
        if block in self.ppn_tracking:
            self.ppn_tracking[block]["state"] = state

    def state(self, block):
        e = self.ppn_tracking.get(block)
        return e["state"] if e else None

    def release(self, block):
        self.ppn_tracking.pop(block, None)
