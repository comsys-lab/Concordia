"""Oracle data placement: Belady's replacement + proactive promotion/demotion (Section 2.1 / 2.3).

The window (one decode step or one prefill request) is periodic, so the access sequence is replicated three
times: replica 0 warms up the Tier 1 content, replica 1 is the steady state that is reported and replayed in
MQSim, replica 2 only provides the future (next-use distances) for replica 1.

access_mode:
  promote_on_access (default): the accelerator computes from Tier 1; a Tier 2 block is promoted before it is
      used. When Tier 1 is full, the resident block with the farthest next use is demoted (Belady). Blocks whose
      next access fully overwrites them (dead data) are dropped without a write-back.
  direct: a Tier 2 block is promoted only if its next use is nearer than that of the Belady victim; otherwise it
      is accessed directly in Tier 2 (horizontally-tiered memory, accelerator accesses both tiers).
shadow_copy (default read_only): read-only data (model parameters) keeps its Tier 2 copy when it is promoted, so
      its demotion drops the Tier 1 copy without a Tier 2 write (clean eviction). Writable data (KV cache,
      activations) is migrated exclusively: promotion releases the Tier 2 copy, demotion writes it back.
      'none' migrates everything exclusively.
Proactive migration: promotions (and the demotions that make room for them) are issued `lookahead_ops` ops
before the access; a demotion is never issued before the last use of the victim.
"""
import heapq
import math

from .base import PlacementPolicy, T2Event

INF = float("inf")


class BeladyPlacement(PlacementPolicy):
    name = "belady"

    def run(self, per_op_accesses, blocks, capacity_bytes, initial_location):
        mode = self.cfg.get("access_mode", "promote_on_access")
        L = int(self.cfg.get("lookahead_ops", 4))
        shadow_mode = self.cfg.get("shadow_copy", "read_only")
        shadowed = [shadow_mode == "read_only" and b.kind == "weight" and initial_location[i] == "T2"
                    for i, b in enumerate(blocks)]
        nops = len(per_op_accesses)
        copies = 3
        nblk = len(blocks)
        bsize = [b.nbytes for b in blocks]

        # ---- future knowledge: for every block, the global op indices where it is accessed ----
        uses = [[] for _ in range(nblk)]
        overwrite_at = {}  # (block, global op) -> the access fully overwrites the block before reading it
        for c in range(copies):
            for i, acc in enumerate(per_op_accesses):
                g = c * nops + i
                seen = set()
                for a in acc:
                    if a.block not in seen:
                        uses[a.block].append(g)
                        seen.add(a.block)
                        overwrite_at[(a.block, g)] = a.full_write
                    elif a.rw == "r":
                        overwrite_at[(a.block, g)] = False
        ptr = [0] * nblk

        def next_use(b, g):
            u = uses[b]
            p = ptr[b]
            while p < len(u) and u[p] <= g:
                p += 1
            ptr[b] = p
            return u[p] if p < len(u) else INF

        def is_dead_after(b, g):
            nu = next_use(b, g)
            return nu == INF or overwrite_at.get((b, nu), False)

        loc = list(initial_location)       # 'T1' | 'T2' | None
        last_use = [-1] * nblk
        heap = []                          # (-next_use, block, version)
        version = [0] * nblk
        resident_nu = {}
        used = 0.0
        events = []
        t1_bytes = [[0.0, 0.0] for _ in range(nops)]  # copy-1 [read, write]
        stats = {"promotions": 0, "demotions": 0, "dropped": 0, "clean_demotions": 0, "direct_reads": 0,
                 "direct_writes": 0}

        def push(b, nu):
            version[b] += 1
            resident_nu[b] = nu
            heapq.heappush(heap, (-nu, b, version[b]))

        def record(copy, g_issue, kind, b, nbytes, cause, g_access):
            if copy < 0 or copy > 1:
                return
            op = g_issue - copy * nops
            op = min(max(op, 0), nops - 1)
            events.append(T2Event(copy, op, kind, b, nbytes, cause, blocks[b].hot, g_access - copy * nops,
                                  g_issue - copy * nops))

        held = []   # heap entries of pinned blocks set aside for the rest of the current op (see release_held)

        def release_held():
            for h in held:
                heapq.heappush(heap, h)
            del held[:]

        def evict_one(pinned, g, copy):
            nonlocal used
            victim = None
            while heap:
                negnu, b, ver = heapq.heappop(heap)
                if ver != version[b] or loc[b] != "T1":
                    continue
                if b in pinned:
                    # the pinned set does not change within an op: keep the entry out of the heap until the op
                    # ends instead of re-inserting it after every eviction (same victims, far fewer heap operations)
                    held.append((negnu, b, ver))
                    continue
                victim = b
                break
            if victim is None:
                return None
            loc[victim] = "T2"
            used -= bsize[victim]
            resident_nu.pop(victim, None)
            if shadowed[victim]:
                if copy == 1:
                    stats["clean_demotions"] += 1   # the Tier 2 copy is still valid: no write-back
            elif is_dead_after(victim, g):
                loc[victim] = None
                if copy == 1:
                    stats["dropped"] += 1
            else:
                issue = max(last_use[victim] + 1, g - L)
                issue = min(issue, g)
                record(copy, issue, "write", victim, bsize[victim], "demotion", g)
                if copy == 1:
                    stats["demotions"] += 1
            return victim

        def farthest_resident():
            release_held()
            while heap:
                negnu, b, ver = heap[0]
                if ver != version[b] or loc[b] != "T1":
                    heapq.heappop(heap)
                    continue
                return -negnu
            return -1

        for c in range(2):
            for i, acc in enumerate(per_op_accesses):
                g = c * nops + i
                pinned = {a.block for a in acc}
                for a in acc:
                    b = a.block
                    nu_after = next_use(b, g)
                    if loc[b] == "T1":
                        pass
                    else:
                        need = bsize[b]
                        bring = True
                        if mode == "direct" and loc[b] == "T2" and used + need > capacity_bytes:
                            bring = nu_after < farthest_resident()
                        if bring:
                            while used + need > capacity_bytes:
                                if evict_one(pinned, g, c) is None:
                                    bring = False
                                    break
                        if bring:
                            if loc[b] == "T2":
                                if a.full_write:
                                    record(c, g, "trim", b, 0, "release", g)  # old copy is overwritten
                                else:
                                    issue = max(g - L, 0 if c == 0 else g - L)
                                    record(c, issue, "read", b, bsize[b], "promotion", g)
                                    if not shadowed[b]:
                                        record(c, issue, "trim", b, 0, "release", g)
                                    if c == 1:
                                        stats["promotions"] += 1
                            loc[b] = "T1"
                            used += need
                        else:
                            # direct Tier 2 access (no space or Belady decides to bypass Tier 1)
                            if loc[b] is None:
                                loc[b] = "T2"
                            kind = "read" if a.rw == "r" else "write"
                            record(c, g, kind, b, a.nbytes, "direct", g)
                            if c == 1:
                                stats["direct_reads" if a.rw == "r" else "direct_writes"] += 1
                            last_use[b] = g
                            continue
                    if c == 1:
                        t1_bytes[i][0 if a.rw == "r" else 1] += a.nbytes
                    last_use[b] = g
                    push(b, nu_after)
                release_held()
        stats["t1_capacity_bytes"] = capacity_bytes
        return t1_bytes, events, stats
