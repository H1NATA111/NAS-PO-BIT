# Reported training environment: GRPO + NAS-PO, Qwen3-VL-8B

This document records the environment and effective configuration of the
released [`NAS-PO-GRPO-Qwen3-VL-8B`](https://huggingface.co/ANke121/NAS-PO-GRPO-Qwen3-VL-8B)
checkpoint. It is intentionally scoped to this reference run; it is not a
claim that every model in the NAS-PO model zoo was trained on identical
hardware.

The record was recovered from the run's archived Weights & Biases metadata,
resolved configuration, and package snapshot. Internal host names, paths, IP
addresses, and GPU UUIDs are deliberately omitted from this public document.
The run started at **2026-04-21 15:24:27 UTC** and produced the checkpoint at
step 202 used for the released 8B GRPO model.

## What is and is not recorded

The archived metadata captures the operating-system kernel string, GNU libc
version, Python, CUDA runtime, GPU inventory, CPU/RAM counts, and a complete
Python package snapshot. It **does not contain `/etc/os-release` or an NVIDIA
driver version**. Consequently, an Ubuntu release number and driver version
are not asserted here. The Linux kernel's `generic` suffix is insufficient to
identify a distribution release rigorously.

| Item | Recorded value |
|---|---|
| Operating system | `Linux-6.8.0-54-generic-x86_64-with-glibc2.35` |
| Distribution release | Not captured; do not infer an Ubuntu version from the kernel string |
| Python | CPython 3.12.11 |
| CUDA runtime | 12.8 |
| NVIDIA driver | Not captured |
| Host CPU | 96 physical / 192 logical CPUs; CPU model not captured |
| Host RAM | 2,159,573,327,872 bytes (about 1.96 TiB) |
| Root filesystem visible to the run | 100 GiB; this is not a measurement of shared data/checkpoint storage |

## Accelerator topology

| Item | Recorded value |
|---|---|
| Nodes | 1 |
| GPUs | 8 × NVIDIA H100 80 GB HBM3 (reported by the driver as `NVIDIA M402 80GB HBM3`) |
| GPU architecture | Hopper |
| Memory per GPU | 85,520,809,984 bytes (about 79.65 GiB) |
| Aggregate GPU memory | about 637.2 GiB |
| Rollout tensor parallelism | 1 |
| Actor distributed strategy | FSDP full sharding, bf16 |

`NVIDIA M402 80GB HBM3` is the exact device string recorded by the original
run's driver metadata; it denotes the NVIDIA H100 80 GB HBM3 accelerator used
for this run. Both names are retained here so the public description and the
archived system record can be matched directly.

## Software stack

The compact, installable package record is maintained in
[`requirements/reproducibility.txt`](../requirements/reproducibility.txt).
The table below lists the training-critical versions from the archived package
snapshot.

| Component | Version |
|---|---:|
| Python | 3.12.11 |
| CUDA runtime | 12.8 |
| PyTorch / torchvision / torchaudio | 2.8.0 / 0.23.0 / 2.8.0 |
| Triton | 3.4.0 |
| FlashAttention | 2.8.3 |
| Transformers | 4.57.1 |
| vLLM | 0.11.0 |
| Ray | 2.53.0 |
| Accelerate | 1.11.0 |
| Datasets | 4.0.0 |
| Qwen VL Utils | 0.0.14 |
| MathRuler / pylatexenc | 0.1.0 / 2.10 |
| Weights & Biases | 0.24.2 |

The package snapshot also records the CUDA Python components
`nvidia-cublas-cu12==12.8.4.1`, `nvidia-cudnn-cu12==9.10.2.21`, and
`nvidia-nccl-cu12==2.27.3`. The released install instructions are in
[Installation](INSTALLATION.md); they target the same core stack while
allowing FlashAttention to be rebuilt against the reproducer's host GLIBC and
CUDA toolchain.

## Data, model, and execution

| Setting | Recorded value |
|---|---|
| Base policy | `Qwen/Qwen3-VL-8B-Instruct` |
| Training set | NASPO ViRL39K training release (38,870 multimodal reasoning examples) |
| In-training validation | NASPO MMK12 monitoring release |
| Prompt template | `examples/format_prompt/math_nothink_new.jinja` |
| Reward | Rule-based MathRuler answer verifier; no format reward |
| Random seed | 1 |
| Training steps | 202 |
| Actor global batch size | 128 |
| Rollout batch size | 384 |
| Validation batch size | 512 |
| Rollouts per prompt | 8 |
| Maximum prompt / response length | 4096 / 256 tokens |
| Image pixel range | 200,704 to 1,003,520 |
| Validation / checkpoint frequency | Every 10 steps |
| Saved checkpoints retained by the original run | 3 |

### Policy optimization and rollout

| Setting | Recorded value |
|---|---|
| Optimizer | AdamW bf16 |
| Learning rate | 1e-6 |
| Betas | (0.9, 0.999) |
| Weight decay | 0.01 |
| Maximum gradient norm | 1.0 |
| Actor experience / update micro-batch | 8 / 4 per GPU |
| Gradient checkpointing | Enabled |
| Actor parameter / optimizer offload | Enabled |
| Actor compilation | Enabled |
| Rollout precision | bf16 |
| Sampling | temperature 1.0, top-p 0.99, top-k -1 |
| Rollout GPU-memory utilization | 0.90 |
| Maximum batched rollout tokens | 12,289 |
| Online group filtering | Accuracy strictly between 0.01 and 0.99 |
| Reference-policy KL | Disabled |
| Entropy penalty | Enabled, coefficient 0.12 |
| PPO clipping | 0.20 lower / 0.28 upper |

The archived configuration contains `use_kl_loss: true` alongside the global
gate `disable_kl: true`. The latter disables the reference-policy KL term;
the public launcher explicitly sets `use_kl_loss=false` to make this inactive
setting unambiguous.

### NAS-PO configuration

| Component | Recorded value |
|---|---|
| Advantage estimator | GRPO |
| NAS-AS | Enabled (`ral_as`) |
| NAS-AS minimum scale | 0.9 |
| Excess-mass transform | Square root |
| Coverage exponent | 1.0 |
| AAC | Enabled |
| Attention token mask | Response tokens |
| Attention factorization / divergence | `q/rho` / Jensen–Shannon divergence |
| AAC coefficient mode | Adaptive |
| AAC target ratio | 0.3 |
| AAC coefficient range | [0, 10] |
| Visual-mass / conditional-routing weights | 1.0 / 1.0 |
| Positive-routing weight mode | Fixed |
| Negative attention margin | Disabled |
| Visual-mass floor | Per-batch quantile over response tokens |
| Dropped quantile | 0.25 |

## Reproducing the public configuration

The path-portable reproduction launcher is
[`examples/configs/train_grpo_8b.sh`](../examples/configs/train_grpo_8b.sh).
It exposes paths through environment variables and removes research-only
full-benchmark checkpoint evaluation. Its effective configuration can be
audited without loading model weights:

```bash
bash examples/configs/train_grpo_8b.sh --dry-run
```

For a paper-scale run, supply one node with eight compatible 80 GB Hopper
GPUs and retain the launcher's batch sizes, rollout count, image range,
response limit, and 202-step schedule. The documented package setup and
host-compatibility guidance are in [Installation](INSTALLATION.md), while
the complete launcher matrix is in [Training](TRAINING.md).

The release launcher performs an initial validation pass for operational
checking; the archived reference run had `val_before_train: false`. This
changes only validation logging before step 0, not the optimization schedule
or the final checkpoint at step 202.

## Result associated with this checkpoint

The released model obtains **68.04 overall mean Accuracy@8** over the eight
evaluation configurations reported in the paper. Accuracy@8 is the mean of
eight independently sampled binary response accuracies per item, rather than
pass@8. See the [main README](../README.md#main-results) and
[NASPO-Eval](../NASPO-Eval/README.md) for the benchmark protocol.
