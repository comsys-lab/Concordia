"""Steps 5-6: Tier 2 events -> LPN-level commands (via a Tier2Policy) -> MQSim (extended) trace.

Steady-state consistency: the MQSim trace of one window is replayed many times. A block promoted in the window
was demoted in the previous window, so its promotion reads the LPNs that the *same* window assigns to its
demotion (periodic wrap-around). Reads of blocks that were (re)written earlier in the same window target those
LPNs and are PENDING for Concordia (no PPN-direct read).

Tier 2 is striped over `ssd_per_chip` SSDs in units of `stripe_kb`; only SSD 0 is simulated (symmetry) and its
bandwidth is multiplied by the number of SSDs.
"""
import gzip
import math
import os
from dataclasses import dataclass

from .config import KB
from .lpn_alloc import ranges_of

SECTOR = 512


@dataclass
class TimedCmd:
    t: float          # ns
    kind: str         # R | W | T | RSV
    units: list
    flags: int
    hot: bool
    cause: str
    op: int
    nbytes: float
    access_op: int = 0   # op that needs the data (promotion) / the freed Tier 1 space (demotion)
    issue_rel: int = 0   # unclamped issue op (negative = issued in the previous window)


class TraceBuilder:
    def __init__(self, exp, aspace, policy, unit_bytes):
        self.exp = exp
        self.aspace = aspace
        self.policy = policy
        self.unit_bytes = unit_bytes
        t2 = exp.tier2
        self.n_ssd = int(t2["ssd_per_chip"])
        self.stripe_units = max(1, int(t2.get("stripe_kb", 128) * KB // unit_bytes))
        self.max_req_units = max(1, int(t2.get("max_request_kb", 128) * KB // unit_bytes))
        self.sectors_per_unit = unit_bytes // SECTOR

    def block_units(self, b):
        return max(1, math.ceil(self.aspace.blocks[b].nbytes / self.unit_bytes))

    # ------------------------------------------------------------------
    def build(self, events, initial_location, timeline, op_window=None):
        """events: T2Event list (copies 0 and 1). Returns list of TimedCmd for the steady-state window.

        op_window: reservation window of every op (training: one per layer and pass). None = the whole trace
        window is one reservation window (inference: one prefill request / decode step).
        """
        pol = self.policy
        sub_of = (lambda op: op_window[op]) if op_window else (lambda op: 0)
        n_sub = (max(op_window) + 1) if op_window else 1
        sub_start = {}
        for i in range(len(timeline)):
            sub_start.setdefault(sub_of(i), timeline[i][0])
        pol.set_subwindows(sub_of, n_sub)
        blocks = self.aspace.blocks
        lpn = {}
        for b, loc in enumerate(initial_location):
            if loc == "T2":
                lpn[b] = pol.initial_alloc(b, blocks[b].hot)

        ev0 = [e for e in events if e.copy == 0]
        ev1 = [e for e in events if e.copy == 1]
        # ---- warm-up window: keep the LPN state consistent (allocation / release) ----
        for e in ev0:
            if e.kind == "write" and e.cause == "demotion":
                old = lpn.get(e.block)
                if old:
                    pol.release(e.block, e.hot, old)
                units, _ = pol.alloc_write(e.block, e.hot, self.block_units(e.block))
                lpn[e.block] = units
            elif e.kind == "write" and e.block not in lpn:
                lpn[e.block], _ = pol.alloc_write(e.block, e.hot, self.block_units(e.block))
            elif e.kind == "trim" and e.block in lpn:
                pol.release(e.block, e.hot, lpn.pop(e.block))
        pol.observe_first_window(ev0, blocks)

        # ---- steady-state window ----
        cmds = []
        cur_sub = -1

        def enter_sub(target):
            nonlocal cur_sub
            while cur_sub < target:   # reservation at the beginning of every reservation window
                cur_sub += 1
                for c in pol.begin_window(cur_sub):
                    cmds.append(TimedCmd(sub_start.get(cur_sub, 0.0), c.kind, c.units, c.flags, True, c.cause, 0, 0.0))

        enter_sub(0)
        ev1_sorted = sorted(enumerate(ev1), key=lambda x: (x[1].op, x[0]))
        # pass A: allocate LPNs of all demotion writes of the window
        demote_lpn = {}            # event index -> (units, flags)
        last_demote_units = {}     # block -> units of its last demotion in this window
        first_demote_pos = {}
        mapped = set(lpn)          # blocks that have Tier 2 LPNs at this point of the window
        for pos, (k, e) in enumerate(ev1_sorted):
            enter_sub(sub_of(e.op))
            if e.kind == "write" and (e.cause == "demotion" or e.block not in lpn and e.block not in last_demote_units
                                      or e.block in last_demote_units and e.block not in mapped):
                # demotion, or a direct write to a block without a Tier 2 location (never written, or released
                # by a promotion earlier in this window)
                units, flags = pol.alloc_write(e.block, e.hot, self.block_units(e.block))
                demote_lpn[k] = (units, flags)
                last_demote_units[e.block] = units
                first_demote_pos.setdefault(e.block, pos)
                mapped.add(e.block)
            elif e.kind == "trim":
                mapped.discard(e.block)
        # spread the events of an op uniformly over its (stall-free) execution interval
        per_op_count, per_op_seen = {}, {}
        for _, e in ev1_sorted:
            per_op_count[e.op] = per_op_count.get(e.op, 0) + 1
        # pass B: emit commands in order
        written_in_window = set()
        cur = {}  # block -> current units within the window
        released = set()
        sub_b = 0
        for pos, (k, e) in enumerate(ev1_sorted):
            b = e.block
            if sub_of(e.op) != sub_b:   # a new reservation window: the earlier writes are tracked by now
                sub_b = sub_of(e.op)
                written_in_window = set()
            if b in cur:
                units = cur[b]
            elif b in last_demote_units and first_demote_pos[b] >= pos:
                units = last_demote_units[b]          # periodic: written by the previous window
            else:
                units = lpn.get(b)
            j = per_op_seen.get(e.op, 0)
            per_op_seen[e.op] = j + 1
            s0, s1 = timeline[e.op]
            t = s0 + (s1 - s0) * j / per_op_count[e.op]
            if e.kind == "write":
                if k in demote_lpn:
                    units, flags = demote_lpn[k]
                    cur[b] = units
                    written_in_window.add(b)
                    cmds.append(TimedCmd(t, "W", units, flags, e.hot, e.cause, e.op, e.nbytes, e.access_op, e.issue_rel))
                else:  # partial overwrite (direct write) of an existing Tier 2 block
                    n = min(len(units), max(1, math.ceil(e.nbytes / self.unit_bytes)))
                    cmds.append(TimedCmd(t, "W", units[:n], pol.overwrite_flags(b, e.hot), e.hot, e.cause, e.op, e.nbytes,
                                         e.access_op, e.issue_rel))
            elif e.kind == "read":
                if units is None:
                    continue
                n = min(len(units), max(1, math.ceil(e.nbytes / self.unit_bytes)))
                flags = pol.read_flags(b, e.hot, b in written_in_window)
                cmds.append(TimedCmd(t, "R", units[:n], flags, e.hot, e.cause, e.op, e.nbytes, e.access_op, e.issue_rel))
            elif e.kind == "trim":
                if units is None:
                    continue
                cmds.append(TimedCmd(t, "T", units, pol.trim_flags(b, e.hot), e.hot, e.cause, e.op, 0.0))
                cur.pop(b, None)
                if b not in released:
                    released.add(b)
        cmds.sort(key=lambda c: c.t)
        return cmds

    # ------------------------------------------------------------------
    def ssd_local(self, u):
        su = self.stripe_units
        ssd = (u // su) % self.n_ssd
        local = (u // (su * self.n_ssd)) * su + (u % su)
        return ssd, local

    def write_mqsim_trace(self, cmds, path, ssd_id=0):
        """Write the trace of one SSD. Returns per-SSD statistics."""
        type_code = {"W": 0, "R": 1, "T": 2, "RSV": 3}
        lines = []
        nreq = {"R": 0, "W": 0, "T": 0, "RSV": 0}
        nbytes = {"R": 0, "W": 0}
        for c in cmds:
            locs = [l for (s, l) in (self.ssd_local(u) for u in c.units) if s == ssd_id]
            if not locs:
                continue
            maxu = self.max_req_units if c.kind in ("R", "W") else 1 << 30
            for start, cnt in ranges_of(locs):
                while cnt > 0:
                    n = min(cnt, maxu)
                    lines.append((int(c.t), start * self.sectors_per_unit, n * self.sectors_per_unit,
                                  type_code[c.kind], c.flags))
                    nreq[c.kind] += 1
                    if c.kind in nbytes:
                        nbytes[c.kind] += n * self.unit_bytes
                    start += n
                    cnt -= n
        lines.sort(key=lambda x: x[0])
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w") as f:
            for (t, lba, size, typ, flags) in lines:
                f.write(f"{t} 0 {lba} {size} {typ} {flags}\n")
        return {"requests": nreq, "bytes": nbytes, "lines": len(lines),
                "window_ns": lines[-1][0] if lines else 0}

    def write_event_csv(self, cmds, path):
        with gzip.open(path, "wt") as f:
            f.write("t_ns,op,kind,flags,hot,cause,bytes,first_unit,units\n")
            for c in cmds:
                f.write(f"{c.t:.0f},{c.op},{c.kind},{c.flags},{int(c.hot)},{c.cause},{c.nbytes:.0f},{c.units[0] if c.units else -1},{len(c.units)}\n")
