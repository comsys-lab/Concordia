# Concordia

## About

Concordia is a flash-based tiered memory system for Large Language Model (LLM) workloads that removes Flash Translation Layer (FTL) overhead from the critical path. Concordia combines HBM as the fast tier (Tier 1) with SSD as the slow tier (Tier 2).

LLM workloads exhibit repeated off-chip memory accesses with long reuse intervals in both training and inference. With limited fast tier capacity, the system evicts such hot data before reuse, incurring frequent slow tier accesses and heavy FTL overhead. Moreover, mapping updates for non-contiguous logical page numbers (LPNs) increase accesses to flash-resident translation pages. Concordia mitigates FTL overhead with three techniques:

- **Contiguous LPN allocation.** Concordia reserves contiguous LPN ranges for hot data written to the slow tier. The contiguous LPN allocation reduces flash accesses for mapping updates during slow tier writes and data promotion.
- **Range-based FTL pre-execution.** For slow tier writes, Concordia pre-executes physical page allocation and mapping updates for the reserved ranges, removing these operations from the critical path.
- **FTL bypassing.** For slow tier reads, Concordia bypasses FTL address translation by directly supplying physical page numbers (PPNs) to the SSD.

## Concordia Overview
The figure below shows an overview of Concordia.

<p align="center">
    <img src="docs/concordia_overview.png" width="800"/>
</p>


## Requirements

- Python 3 (tested with 3.12), `numpy`, `pyyaml`
- A C++ compiler (g++) and `make` (to build MQSim)

```bash
pip install numpy pyyaml
pip install -r src/scalesim/requirements.txt
```

SCALE-Sim v2 and MQSim are included under `src/`, so they do not need to be installed separately.

## Input

Each experiment is set by YAML files in `input_files/concordia_config/`:

- `System Configuration` (`system/`): accelerator chip (PE arrays, on-chip SRAM, clock), HBM capacity and bandwidth, number of SSDs, interconnect.
- `Model Configuration` (`models/`): number of layers, hidden size, attention / K/V heads, FFN size, and mixture-of-experts settings.
- `Workload Configuration` (`workloads/`): training or inference, parallelism (DP / TP / PP / EP), number of chips, data types, batch size, and sequence lengths.
- `SSD Configuration` (`input_files/mqsim_config/`): MQSim device models (Samsung 990 Pro, PM1743, Micron 9650 MAX, and others).
- `Experiment Configuration` (`experiments/`): combines the files above and sets the Tier 1 capacity ratio, the architectures to compare, and the simulation options.

Bundled workloads:

| Model | Inference | Training |
|---|---|---|
| Qwen 2.5 32B | `qwen25_32b_infer.yaml` | `qwen25_32b_train.yaml` |
| Qwen 2.5 72B | `qwen25_72b_infer.yaml` | `qwen25_72b_train.yaml` |
| Llama 3.1 405B | `llama31_405b_infer.yaml` | `llama31_405b_train.yaml` |
| Llama 4 400B (MoE) | `llama4_400b_infer.yaml` | `llama4_400b_train.yaml` |

## Output

Results are written to `output_files/`:

```
output_files/
├── scalesim_results/<exp>/   # per-GEMM cycles and DRAM traffic
├── mqsim_results/<exp>/      # per-SSD latency, effective bandwidth, flash transaction statistics
└── total_results/<exp>/
    ├── summary.csv           # final results
    └── results.json          # final results plus all intermediate metrics
```

- `Execution Time`: prefill time (TTFT), one decode step (TPOT), or one training iteration, also normalized to the HBM-only system.
- `Time Breakdown`: computation, data access, inter-chip communication, garbage collection (GC), and FTL overhead.
- `SSD Statistics`: Tier 2 read / write bandwidth, plus flash transaction counts for user data, mapping updates, and GC.

## Quick Start

All commands run from `src/`.

```bash
cd src

# 1. Build MQSim (once)
cd mqsim && make -j16 && cd ..

# 2. Smoke test: Llama 3.1 405B, 2 layers, 1 decode step (about 30 seconds)
python3 -m concordia_sim.run run llama31_405b_infer_quick.yaml
cat ../output_files/total_results/llama31_405b_infer_quick/summary.csv

# 3. Full experiments (Tier 1 = 12.5% of off-chip memory)
python3 -m concordia_sim.run run llama31_405b_infer.yaml
python3 -m concordia_sim.run run llama31_405b_train.yaml

# Sweep the Tier 1 capacity ratio for selected architectures
python3 -m concordia_sim.run run llama31_405b_infer.yaml \
    --tier1 0.5 0.375 0.25 0.125 0.05 --archs hbm_only baseline concordia
```

Compared architectures:

| arch | Description |
|---|---|
| `hbm_only` | All data in HBM (normalization baseline) |
| `baseline` | Conventional SSD, non-contiguous LPNs |
| `utd` | Prior work (UTD) |
| `concordia_nc` | Concordia without contiguous LPN ranges |
| `concordia` | Concordia |
| `ideal` | Concordia with zero FTL cost |

All options, configuration fields, output columns, and expected run times are listed in [docs/USAGE.md](docs/USAGE.md). The simulator's internals are described in [src/concordia_sim/README.md](src/concordia_sim/README.md).

