"""Section 4 prior work: UTD (Unified Translation and Data placement = FlatFlash + DeepTM), idealized.

* Data placement: the same near-oracle placement as every other architecture (DeepTM substitute).
* Reads (FlatFlash unified address translation): the host page table points to the flash page, so every Tier 2
  read carries the PPN and skips the FTL translation in the SSD (PPN-direct read for all data, hot or not).
* Writes: the FTL is offloaded to the host, which updates the mapping per page and writes it to the flash
  translation pages on the critical path (conventional write path, no reservation / pre-execution).
* LPNs are non-contiguous (host page frame allocator of an aged system).
Host-side FTL processing (optional, system YAML `memory.tier2.host_ftl`): the FTL threads of the host serve all
SSDs of the host, so the FTL processing time of the UTD runs is scaled by the number of SSDs that share them
(core/mqsim_runner.py: host_ftl_scale -> MQSim FTL_Processing_Scale). It is off by default, because the paper gives
neither the number of host FTL threads nor the number of accelerators per host; the device-side FTL processing
cost of the conventional write path is then used.
"""
from ..core.t2_policy_base import READ_BYPASS
from .conventional_policy import ConventionalPolicy


class UTDPolicy(ConventionalPolicy):
    name = "utd"

    def __init__(self, exp, n_units, units_per_block, block_units_fn, seed=1):
        super().__init__(exp, n_units, units_per_block, block_units_fn, "default", seed)
        self.name = "utd"

    def read_flags(self, block, hot, written_in_this_window):
        return READ_BYPASS
