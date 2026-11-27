# Concordia: Detailed Usage

A system-level simulator for evaluating LLM inference performance on flash-based tiered memory (Tier 1 HBM + Tier 2 SSD).
It simulates the accelerator with [SCALE-Sim](https://github.com/scalesim-project/scale-sim-v2) and the SSDs with an extended version of [MQSim](https://github.com/CMU-SAFARI/MQSim), then combines the two to report TTFT, TPOT, and a stall breakdown.

The bundled experiments run prefill and decode of Llama 3.1 405B (four TPU-style accelerator chips), Qwen 2.5 32B / 72B and Llama 4 400B (MoE, two chips each). A new model needs only a model, a workload (parallelism and number of chips) and an experiment YAML. Training experiments (`*_train.yaml`, one training iteration on the TPU 8t-style chip) and the UTD prior work (`utd` architecture) are included; see `src/concordia_sim/README.md`.

## Requirements

- Python 3 (tested with 3.12), `numpy`, `pyyaml`
- A C++ compiler (g++) and `make`

```bash
pip install numpy pyyaml
pip install -r src/scalesim/requirements.txt
```

SCALE-Sim is included in `src/scalesim`, so it does not need to be installed separately.

## Quick start

```bash
# 1. Build MQSim (once)
cd src/mqsim && make -j16 && cd ..

# 2. Run the smoke-test experiment (2 layers, 1 decode step, about 30 seconds)
python3 -m concordia_sim.run run llama31_405b_infer_quick.yaml

# 3. Check the results
cat ../output_files/total_results/llama31_405b_infer_quick/summary.csv
```

All commands below are run from `src/`.

## Usage

### Running an experiment

```bash
python3 -m concordia_sim.run run <experiment.yaml> [options]
```

`<experiment.yaml>` is a file name in `input_files/concordia_config/experiments/`.

| Option | Description |
|---|---|
| `--archs A [B ...]` | Architectures to run (default: `archs` in the experiment file) |
| `--phases prefill decode` | Phases to run |
| `--tier1 R [R ...]` | Sweep the Tier 1 capacity ratio (fraction of total off-chip memory) |
| `--force` | Ignore cached MQSim results and rerun |

Examples:

```bash
# Default experiment: Tier 1 = 12.5%, 8 layers, prefill + decode
python3 -m concordia_sim.run run llama31_405b_infer.yaml

# Tier 1 ratio sweep
python3 -m concordia_sim.run run llama31_405b_infer.yaml \
    --tier1 0.5 0.375 0.25 0.125 0.05 --archs hbm_only baseline baseline_contig ideal
```

### Reproducing the paper figures

```bash
# Section 2: Fig. 3, 5, 6
python3 -m concordia_sim.experiments.sec2_motivation [experiment.yaml]

# Section 4: Fig. 13 (training), Fig. 14 (TPOT / TTFT), effective Tier 2 bandwidth; --sweep: Fig. 15, 16
python3 -m concordia_sim.experiments.sec4_evaluation [experiment.yaml ...] [--all] [--sweep]

# Fig. 1 (cost / execution time tradeoff) and Table 4 (cost and power at HBM-only performance)
python3 -m concordia_sim.experiments.memory_cost --fig1   [--train T.yaml] [--infer I.yaml] [--ratios ...]
python3 -m concordia_sim.experiments.memory_cost --table4 [--train T.yaml] [--infer I.yaml] [--ratios ...]

# Section 4.2 sensitivity studies of the decode phase
python3 -m concordia_sim.experiments.sensitivity --seq-len    [lengths ...]   # Fig. 17: input sequence length
python3 -m concordia_sim.experiments.sensitivity --three-tier [ratios ...]    # Table 5: host memory tier
python3 -m concordia_sim.experiments.sensitivity --skew [--seeds 1 2 3 4 5]   # expert selection skewness (Llama 4)
```

| Script | Output (`output_files/total_results/`) | Notes |
|---|---|---|
| `sec4_evaluation` | `sec4_evaluation.csv` | Architectures `hbm_only`, `utd`, `concordia_nc`, `concordia`, `ideal`. One row per (experiment, Tier 1 ratio, metric, architecture), plus `GEOMEAN` rows when several experiments are given. `--all` runs the eight workloads of Table 3. Columns `access_tier1`, `access_tier2_ftl_exposed`, `access_tier2_ftl_mitigated` give Fig. 15; `norm_compute` ... `norm_ftl` give Fig. 16. |
| `memory_cost --fig1` | `fig1_memory_cost.csv` | Section 2 baseline at HBM ratios of 75 / 50 / 25 / 10 / 5 %: execution time normalized to HBM-only and cost per GB. |
| `memory_cost --table4` | `table4_cost_power.csv` | Smallest Tier 1 ratio of `utd` and `concordia` within 3 % of the HBM-only performance (grid sweep, linear interpolation between grid points), with cost per GB and power per chip. |
| `sensitivity --seq-len` | `fig17_sequence_length.csv` | Input lengths 64K to 1M tokens, output 8K. Tier 1 keeps its default capacity; only Tier 2 grows. |
| `sensitivity --three-tier` | `table5_three_tier.csv` | Host memory of 0x to 3x the Tier 1 capacity between HBM and the SSDs. |
| `sensitivity --skew` | `expert_skew.csv` | Zipfian expert selection (exponent 1.2), mean over the seeds, next to the uniform selection. |

`sensitivity` accepts `--exp E.yaml`, `--steps s0 s1 ...` (decode steps to simulate) and `--layers n`; all scripts accept
`--force`. Inference performance in `memory_cost` is the end-to-end latency of a request (TTFT + output tokens x TPOT).
The long input sequences of `--seq-len` scale the Tier 2 traffic of a decode step with the sequence length, and with
it the MQSim run time (about 16x at 1M tokens); use `--steps` and `--layers` to shorten a run.

### Validating against SCALE-Sim

To keep runs fast, large GEMMs are computed with an analytical model (`scalesim.backend: auto`). The following command compares the analytical model against SCALE-Sim:

```bash
python3 -m concordia_sim.run validate-scalesim llama31_405b_infer.yaml
```

## Architectures

| arch | Description |
|---|---|
| `hbm_only` | All data in HBM. Used as the normalization baseline |
| `baseline` | Conventional SSD, non-contiguous LPN allocation |
| `baseline_contig` | Conventional SSD, contiguous LPN allocation |
| `ideal` | Same trace as `concordia` (contiguous LPNs), zero FTL cost |
| `concordia_nc` | Concordia, non-contiguous LPNs, per-page pre-execution |
| `concordia` | Concordia, contiguous LPN ranges, per-range pre-execution |

## Configuration

An experiment file combines a model, a system, and a workload file and sets the simulation options. To evaluate a new model or system, add a YAML file to the corresponding directory and reference it from an experiment file.

```
input_files/concordia_config/
├── experiments/   # experiment files (example below)
├── models/        # number of layers, hidden size, number of heads, FFN size
├── system/        # PE arrays, on-chip SRAM, HBM bandwidth, SSD count and MQSim config, interconnect
└── workloads/     # parallelism, dtypes, per-phase batch size and sequence length
```

```yaml
name: llama31_405b_infer
system: system/tpu8i_infer.yaml
model: models/llama3.1_405b.yaml
workload: workloads/llama31_infer.yaml

tier1_ratio: 0.125                 # Tier 1 capacity ratio
phases: [prefill, decode]
archs: [hbm_only, baseline, baseline_contig, ideal, concordia_nc, concordia]

simulation:
  layers_simulated: 8              # simulate a subset of the identical layers and scale to the full model (use >= 8)
  placement_unit_kb: 2048          # Tier 1 <-> Tier 2 migration unit

scalesim: {backend: auto}          # auto | scalesim | analytical
placement:
  policy: belady
  access_mode: promote_on_access
  lookahead_ops: 4                 # proactive promotion / demotion distance (ops)
  shadow_copy: none                # every block lives in one tier (read_only: weights keep their Tier 2 copy)
  staging_layers: 1                # Tier 1 staging area for proactive migration

mqsim:
  modes: [full, ideal, nogc]       # GC and FTL costs are separated by comparing modes
  parallel: 16                     # number of concurrent MQSim processes
  steady_state: {window: 5, tolerance: 0.05, report_runs: 5, max_replays: 15}
```

The SSD model is selected with `memory.tier2.mqsim_config` in the system file, from the XML files in `input_files/mqsim_config/` (Samsung 990 Pro, PM1743, Micron 9650 MAX, and others).

### Optional system and workload settings

| Setting | File | Meaning |
|---|---|---|
| `memory.host_memory: {ratio_to_tier1, bandwidth_gbps, shared_link}` | system | Three-tier memory (Table 5): host memory of `ratio_to_tier1` x the Tier 1 capacity between HBM and the SSDs (0 = two tiers, default). The SSD tier holds the rest of the off-chip capacity. Transfers between HBM and the host memory are timed with `bandwidth_gbps` (63 = host-side PCIe 5.0 x16, an assumption). With `shared_link: true` (default) they share the accelerator-side PCIe link with the SSD data, so transfers of one direction are served one after another; `false` gives the host memory a separate link. Inference only. |
| `memory.tier2.host_ftl: {enabled, host_cores, accelerators_per_host}` | system | Host-side FTL of `utd`: the FTL threads of the host serve all SSDs of the host, so the FTL processing time of the UTD runs is scaled by (accelerators x SSDs per accelerator x device FTL cores) / `host_cores`. Off by default (the device-side FTL processing cost is used); the paper gives no values for it. |
| `memory.tier2.capacity_gb` | system | Explicit Tier 2 capacity per chip, independent of the Tier 1 ratio (used by `sensitivity --seq-len`). |
| `memory.cost_per_gb`, `memory.power_w` | system | Cost ($15 / $0.3 per GB of HBM / SSD) and peak power (30 W per HBM stack, 20 W per SSD) used by `memory_cost`. |
| `moe_routing: {distribution: zipf, exponent: 1.2}` | workload | Zipfian expert selection of an MoE model with an independent expert popularity per layer (default: uniformly random). |
| `Tracked_GC_Sync_Latency` | SSD XML | Coherence-aware page relocation (Section 3.5): a GC that relocates PPN-tracked pages erases the block only after two host handshakes of this many ns (5,000). 0 disables it. |

Three-tier memory runs the placement policy twice, with the Tier 1 capacity and with the capacity of Tier 1 plus the host
memory. The first run gives the transfers into and out of HBM, the second one the SSD traffic. Belady's replacement is a
stack algorithm, so a transfer of the first run that has no counterpart in the second one moves between HBM and the host
memory.

### Run time

The default experiment (`llama31_405b_infer.yaml`) runs MQSim 12 times per window (about 50 minutes in total with chunked prefill, 13 windows with 16 parallel processes). To make it faster:

- Lower `simulation.layers_simulated`
- Sample fewer decode steps with `workload_overrides.phases.decode.sample_steps`
- Lower `mqsim.steady_state.max_replays`
- Raise `mqsim.parallel` to match your CPU core count

## Output

```
output_files/
├── scalesim_results/<exp>/   # per-GEMM cycles and DRAM traffic
├── mqsim_results/<exp>/      # per-SSD latency, effective bandwidth, flash transaction statistics
└── total_results/<exp>/
    ├── summary.csv           # final results
    └── results.json          # final results plus all intermediate metrics
```

`summary.csv` has one row per (window, phase, tier1_ratio, arch). The main columns are:

| Column | Meaning |
|---|---|
| `time_s` | Execution time of the window (prefill or one decode step) |
| `normalized_to_hbm_only` | Execution time relative to `hbm_only` |
| `compute_s`, `data_access_s`, `inter_chip_s`, `gc_s`, `ftl_s` | Execution time breakdown |
| `non_gemm_s` | Part of `compute_s` spent in non-GEMM operators (0 unless `accelerator.non_gemm.enabled`) |
| `t2_read_bw_gbps`, `t2_write_bw_gbps` | Tier 2 bandwidth per chip used for the timing (bytes / time with outstanding requests) |
| `t2_*_bw_accum_gbps` | Tier 2 effective bandwidth as bytes / accumulated request latency |
| `flash_user_*`, `flash_mapping_writes`, `flash_gc_*` | Flash transaction counts |
| `steady_state_reached` | Whether the MQSim replays reached steady state |

## Directory layout

```
concordia/
├── input_files/         # configuration files, plus topologies and traces generated at run time
├── output_files/        # simulation results
└── src/
    ├── concordia_sim/   # the simulator (Python)
    ├── scalesim/        # SCALE-Sim v2
    └── mqsim/           # MQSim (Concordia extension: src/ssd/Concordia_Ext.{h,cpp})
```

The internal pipeline and the MQSim extensions are described in [src/concordia_sim/README.md](../src/concordia_sim/README.md).

## License

`src/scalesim` and `src/mqsim` are distributed under their own projects' licenses ([src/mqsim/LICENSE](../src/mqsim/LICENSE), [src/scalesim/README.md](../src/scalesim/README.md)).
