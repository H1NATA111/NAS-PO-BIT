# Training

## Reported setup

| Setting | Qwen3-VL-8B | Qwen3-VL-32B |
|---|---:|---:|
| GPUs | 8 × NVIDIA H100 80 GB HBM3 (driver reports M402) | 16 × H100 80 GB |
| Nodes | 1 | 2 × 8 GPU |
| Rollout tensor parallelism | 1 | 8 |
| Rollouts per prompt | 8 | 8 |
| Rollout batch size | 384 | 384 |
| Actor global batch size | 128 | 128 |
| Experience micro-batch | 8 per GPU | 8 per GPU |
| Update micro-batch | 4 per GPU | 4 per GPU |
| Prompt / response limit | 4096 / 256 | 4096 / 256 |
| Training steps | 202 | 202 |
| Random seed | 1 | 1 |

Shared settings:

- image pixels: 200,704 to 1,003,520;
- sampling: temperature 1.0, top-p 0.99;
- AdamW bf16, learning rate \(10^{-6}\), weight decay \(10^{-2}\),
  betas \((0.9,0.999)\), maximum gradient norm 1.0;
- PPO/DAPO clipping: 0.20 lower and 0.28 upper;
- online group filtering: mean accuracy in \((0.01,0.99)\);
- reference-policy KL disabled; and
- entropy penalty coefficient 0.12.

The detailed, archived software and hardware record for the released GRPO +
NAS-PO 8B checkpoint is in [Training Environment](TRAINING_ENVIRONMENT.md).

NAS-PO settings:

| Parameter | Value |
|---|---:|
| NAS-AS minimum scale \(\beta_{\min}\) | 0.9 |
| Excess-mass transform | square root |
| Coverage exponent | 1.0 |
| Attention summary / divergence | \(q/\rho\) / JSD |
| AAC branch weights | 1.0 / 1.0 |
| AAC target ratio | 0.3 |
| AAC coefficient range | [0, 10] |
| Visual-mass floor | per-batch quantile |
| Dropped quantile | 0.25 |
| Negative attention margin | disabled |

## Experiment launchers

Every released experiment has one shell file containing its effective
configuration:

| Optimizer | 8B, one node | 32B, two nodes |
|---|---|---|
| GRPO | `examples/configs/train_grpo_8b.sh` | `examples/configs/train_grpo_32b_multinode.sh` |
| DAPO | `examples/configs/train_dapo_8b.sh` | `examples/configs/train_dapo_32b_multinode.sh` |
| GSPO | `examples/configs/train_gspo_8b.sh` | `examples/configs/train_gspo_32b_multinode.sh` |

DAPO changes the advantage estimator to `dapo`. GSPO uses the
`gspo_token` loss, sequence-level averaging and clipping bounds
\(3\times10^{-4}\) / \(4\times10^{-4}\), matching the source experiments.

Audit any command without importing the model stack:

```bash
bash examples/configs/train_grpo_8b.sh --dry-run
```

Additional arguments are forwarded as OmegaConf overrides.

## Single-node 8B

```bash
bash examples/configs/train_grpo_8b.sh
```

The launchers default to the prepared repositories downloaded under
`data/NASPO_ViRL39K_train/data` and `data/NASPO_MMK12_test/data`.
Alternative shared paths and logging settings can be supplied through the
environment:

```bash
MODEL_PATH=/shared/models/Qwen3-VL-8B-Instruct \
DATA_ROOT=/shared/data \
OUTPUT_DIR=/shared/checkpoints/naspo-grpo-8b \
WANDB_MODE=offline \
N_GPUS_PER_NODE=8 \
bash examples/configs/train_grpo_8b.sh
```

`TRAIN_DATA` and `VAL_DATA` can independently override the two derived
`DATA_ROOT` paths, including with the prepared Hugging Face dataset IDs.

In-training validation uses only MMK12 monitoring data. The research-only
feature that evaluated every saved checkpoint on the complete final benchmark
is not part of this release.

## Multi-node 32B

The reported 32B configuration uses two nodes with eight H100 GPUs per node.
Run the wrapper on both allocated nodes. It expects:

- `RANK`: node rank, with 0 as the Ray head;
- `WORLD_SIZE`: number of nodes;
- `MASTER_ADDR` and `MASTER_PORT`;
- `RESOURCE_GPU`: GPUs available on each node.

For example, with `10.0.0.1` as the reachable address of node 0:

```bash
# Node 0
RANK=0 WORLD_SIZE=2 MASTER_ADDR=10.0.0.1 MASTER_PORT=6379 RESOURCE_GPU=8 \
MODEL_PATH=/shared/models/Qwen3-VL-32B-Instruct \
DATA_ROOT=/shared/data \
OUTPUT_DIR=/shared/checkpoints/naspo-grpo-32b \
bash examples/configs/launch_multinode.sh \
  examples/configs/train_grpo_32b_multinode.sh

# Node 1, started concurrently
RANK=1 WORLD_SIZE=2 MASTER_ADDR=10.0.0.1 MASTER_PORT=6379 RESOURCE_GPU=8 \
MODEL_PATH=/shared/models/Qwen3-VL-32B-Instruct \
DATA_ROOT=/shared/data \
OUTPUT_DIR=/shared/checkpoints/naspo-grpo-32b \
bash examples/configs/launch_multinode.sh \
  examples/configs/train_grpo_32b_multinode.sh
```

Use a free `MASTER_PORT` and replace `MASTER_ADDR` with the head node's
reachable IP. The checkout, model, data, and output paths must resolve
consistently on both nodes; shared storage is recommended. Substitute
`train_dapo_32b_multinode.sh` or `train_gspo_32b_multinode.sh` for the other
reported optimizer variants.

The 32B launchers use rollout tensor parallelism 8, mini-rollout batch 128,
vLLM GPU memory utilization 0.85 and 8,192 maximum batched tokens. The head
waits for all expected GPUs to join before starting the trainer.

## Checkpoints and resume

By default checkpoints are written under:

```text
checkpoints/<project_name>/<experiment_name>/global_step_<N>/
```

Use `OUTPUT_DIR` to set a shared location. Existing checkpoints in that
location are detected automatically by the trainer.

Training checkpoints contain FSDP shards. Merge an actor checkpoint into its
Hugging Face subdirectory with:

```bash
python scripts/model_merger.py \
  --local_dir /shared/checkpoints/naspo-grpo-8b/global_step_202/actor
```

The actor directory must contain the FSDP model shards and the
`huggingface/` configuration/tokenizer files produced during checkpointing.
The merge is CPU-memory intensive.

## Engineering checks versus reproduction

Reducing batch size, rollout count, response budget, image resolution, GPU
count or model scale is useful for initialization and backward-pass smoke
tests. It does not reproduce the paper trajectory. A paper-scale reproduction
should preserve the shell configuration and reported topology.

The configured seed is 1. Distributed generation, FSDP collectives and GPU
kernels may still introduce nondeterminism. Training curves in the paper are
descriptive single-run trajectories rather than across-seed variance claims.
