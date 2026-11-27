"""T2 Write Manager (Section 3.3): reservation commands and LPN assignment for Tier 2 writes of hot data.

contiguous=True  (Concordia)   : one reservation per window over a contiguous LPN range (per-range
                                 pre-execution); hot writes take the next LPN of the range.
contiguous=False (Concordia-NC): the same number of LPNs is reserved, but the LPNs are non-contiguous and
                                 pre-executed per page.
Misprediction: if the hot writes exceed the reserved range, the manager keeps assigning (contiguous) LPNs
beyond the range with standard writes (no pre-execution). Unused reserved LPNs are carried over to the next
window (MQSim keeps them reserved across replays).
"""
from ..core.t2_policy_base import Cmd, WRITE_PREEXECUTED, WRITE_STANDARD_RETURN_PPN
from .cmd import ReservationEntry


class T2WriteManager:
    def __init__(self, hot_alloc, contiguous):
        self.hot_alloc = hot_alloc
        self.contiguous = contiguous
        self.entry = None
        self.stats = {"reserved_units": 0, "preexec_units": 0, "overflow_units": 0, "standard_units": 0}

    def reserve(self, window_type, upper_bound_units, cmd):
        # reserved LPNs that the previous reservation window did not use are carried over
        carry = self.entry.units[self.entry.cursor:] if self.entry is not None else []
        new_units = max(0, upper_bound_units - len(carry))
        units = self.hot_alloc.alloc(new_units) if new_units > 0 else []
        e = ReservationEntry(upper_bound=upper_bound_units, units=carry + units)
        if carry:
            e.start_lpn, e.end_lpn, e.next_lpn = e.units[0], e.units[-1] + 1, e.units[0]
            cmd.reservation[window_type] = e
            self.entry = e
            self.stats["reserved_units"] += len(units)
            return [Cmd("RSV", units, 0, hot=True, cause="reservation")] if units else []
        if units:
            e.start_lpn, e.end_lpn, e.next_lpn = units[0], units[-1] + 1, units[0]
        cmd.reservation[window_type] = e
        self.entry = e
        self.stats["reserved_units"] += len(units)
        return [Cmd("RSV", units, 0, hot=True, cause="reservation")] if units else []

    def assign(self, nunits, steady):
        """LPNs + write flags for a hot Tier 2 write of `nunits` units."""
        if not steady or self.entry is None:
            self.stats["standard_units"] += nunits
            return self.hot_alloc.alloc(nunits), WRITE_STANDARD_RETURN_PPN
        take = self.entry.take(min(nunits, self.entry.remaining()))
        if len(take) == nunits:
            self.stats["preexec_units"] += nunits
            return take, WRITE_PREEXECUTED
        # misprediction: more hot writes than the upper bound
        extra = self.hot_alloc.alloc(nunits - len(take))
        self.stats["overflow_units"] += nunits - len(take)
        self.stats["preexec_units"] += len(take)
        # a request mixes pre-executed and standard pages: the extended write command applies per page,
        # MQSim decides per LPN whether the mapping was pre-executed, so the PREEXECUTED flag is still correct
        return take + extra, WRITE_PREEXECUTED
