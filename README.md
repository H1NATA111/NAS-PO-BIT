<div align="center">

# NAS-PO

### Native Attention-Strategy Policy Optimization for Vision-Language Models

[![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.8-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![Qwen3-VL](https://img.shields.io/badge/Backbone-Qwen3--VL-7B61FF)](https://huggingface.co/Qwen)
[![License](https://img.shields.io/badge/Code%20License-Apache--2.0-green.svg)](LICENSE)

**[Method](docs/METHOD.md)** · **[Installation](docs/INSTALLATION.md)** ·
**[Data](docs/DATA.md)** · **[Training](docs/TRAINING.md)** ·
**[Training Environment](docs/TRAINING_ENVIRONMENT.md)** ·
**[Evaluation](NASPO-Eval/README.md)** · **[Models](#model-zoo)**

</div>

<p align="center">
  <img src="assets/naspo_method.png" width="96%" alt="NAS-PO method overview">
</p>

## Overview

Reinforcement learning with verifiable rewards (RLVR) normally assigns the
same outcome-derived credit to every generated token, regardless of whether
that token actually depends on the image. Existing perception-aware methods
often estimate visual reliance through perturbed or masked-image rollouts.
These indirect proxies require additional branches and measure sensitivity to
corruption rather than the visual evidence used by the policy.

**NAS-PO** instead uses the model's native final-layer attention as an
intrinsic, reward-anchored and token-aligned routing signal. It factorizes the
visual component of attention into:

- a **visual-mass policy** \(q\), describing *whether and how much* the model
  attends to the image; and
- a **conditional visual policy** \(\rho\), describing *where* attention is
  routed among visual tokens.

Two complementary objectives operate on this factorization. **NAS-AS**
reshapes trajectory advantages according to visual engagement while
preserving the average update scale. **AAC** consolidates visual allocation
and routing only on successful, positive-advantage trajectories; failed
trajectories remain ordinary negative policy-gradient examples and are never
treated as negative attention targets.

NAS-PO requires no corrupted-image rollouts and no additional reward calls.
It can be combined with GRPO, DAPO and GSPO without changing the verifier.

## Main results

All numbers are mean response **Accuracy@8 (%)**, not pass@8. Each item is
sampled eight times with temperature 1.0 and top-p 0.99, each response is
scored by rule-based exact match, and the eight binary outcomes are averaged.
Group and overall results are unweighted means over the displayed
configurations.

| Model | General avg. | Vision-dependent avg. | Overall |
|---|---:|---:|---:|
| Qwen3-VL-8B-Instruct | 42.13 | 29.14 | 37.26 |
| + DAPO | 70.51 | 54.93 | 64.67 |
| **+ DAPO & NAS-PO** | **73.96** | **57.89** | **67.94** |
| + GSPO | 70.52 | 54.94 | 64.68 |
| **+ GSPO & NAS-PO** | **72.54** | **57.44** | **66.88** |
| + GRPO | 69.10 | 54.26 | 63.54 |
| **+ GRPO & NAS-PO** | **73.86** | **58.33** | **68.04** |
| Qwen3-VL-32B-Instruct | 53.12 | 35.92 | 46.67 |
| + GRPO | 74.87 | 60.89 | 69.63 |
| **+ GRPO & NAS-PO** | **80.70** | **64.57** | **74.65** |

NAS-PO improves GRPO by **4.50 absolute / 7.08% relative** at 8B and
**5.02 absolute / 7.21% relative** at 32B. At 8B, NAS-AS alone reaches 66.59
and AAC alone reaches 67.30, while their combination reaches 68.04.

<details>
<summary><b>Per-benchmark results for GRPO and GRPO + NAS-PO</b></summary>

| Scale | Method | MMK12 | Geo3K | MathVerse | MathVista | We-Math | MMMU-Pro | MathVerse_V | LogicVista | Overall |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 8B | GRPO | 68.50 | 55.57 | 72.89 | 71.76 | 76.78 | 40.78 | 69.18 | 52.83 | 63.54 |
| 8B | **GRPO + NAS-PO** | **77.49** | **60.13** | **78.36** | **75.24** | **78.09** | **43.78** | **75.61** | **55.60** | **68.04** |
| 32B | GRPO | 80.66 | 64.26 | 77.70 | 71.86 | 79.89 | 49.41 | 74.66 | 58.61 | 69.63 |
| 32B | **GRPO + NAS-PO** | **89.43** | **69.89** | **82.02** | **79.26** | **82.91** | **52.35** | **79.00** | **62.37** | **74.65** |

</details>

Visual-Routing Sensitivity (VRS) further tests whether highly attended image
regions are visually load-bearing. At a 15% patch-drop ratio, NAS-PO obtains
31.43% overall VRS, compared with 13.48% for GRPO.

<p align="center">
  <img src="assets/visual_reliance_sensitivity.png" width="96%" alt="Visual-Routing Sensitivity results">
</p>

## Quick start

### 1. Install

The verified software stack uses Python 3.12, CUDA 12.8, PyTorch 2.8.0,
Transformers 4.57.1, vLLM 0.11.0, Ray 2.53.0 and FlashAttention 2.8.3.

```bash
conda create -n naspo python=3.12 -y
conda activate naspo

python -m pip install --upgrade pip setuptools wheel packaging ninja
python -m pip install \
  torch==2.8.0 torchvision==0.23.0 torchaudio==2.8.0 \
  --index-url https://download.pytorch.org/whl/cu128

cd NAS-PO
python -m pip install -r requirements/runtime.txt
python -m pip install -e . --no-deps
python -m pip install flash-attn==2.8.3 --no-build-isolation
```

Run the import check before training:

```bash
python - <<'PY'
import flash_attn, mathruler, pylatexenc, ray, torch, transformers, vllm
print("torch:", torch.__version__, "CUDA:", torch.version.cuda)
print("flash-attn:", flash_attn.__version__)
print("transformers:", transformers.__version__, "vLLM:", vllm.__version__)
print("GPU:", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "not visible")
PY
```

If `flash_attn` reports `GLIBC_2.32 not found`, the downloaded extension was
built on a newer Linux system. Rebuild it locally; do not upgrade the host
GLIBC in place. The exact recovery commands, including the A100/A6000/H100
architecture settings, are in [Installation](docs/INSTALLATION.md). The
runtime requirements explicitly include `pylatexenc==2.10`, which is required
by `mathruler`.

### 2. Get the base model and data

The release follows a three-repository data layout: one training set, one
lightweight monitoring set, and one complete evaluation benchmark:

| Purpose | Original source | Prepared NAS-PO release |
|---|---|---|
| RLVR training | [TIGER-Lab/ViRL39K](https://huggingface.co/datasets/TIGER-Lab/ViRL39K) | [`ANke121/NASPO_ViRL39K_train`](https://huggingface.co/datasets/ANke121/NASPO_ViRL39K_train) |
| In-training monitoring | [FanqingM/MMK12](https://huggingface.co/datasets/FanqingM/MMK12) | [`ANke121/NASPO_MMK12_test`](https://huggingface.co/datasets/ANke121/NASPO_MMK12_test) |
| Final evaluation | Seven public benchmarks listed in [Data](docs/DATA.md#final-evaluation-benchmark) | [`ANke121/NASPO_eval`](https://huggingface.co/datasets/ANke121/NASPO_eval) |

The launchers resolve Qwen3-VL from the Hugging Face Hub by default and read
the two training-time datasets from `data/`. From the repository root, the
following commands create the exact default layout:

```bash
hf download ANke121/NASPO_ViRL39K_train --repo-type dataset \
  --local-dir data/NASPO_ViRL39K_train
hf download ANke121/NASPO_MMK12_test --repo-type dataset \
  --local-dir data/NASPO_MMK12_test
```

For an offline cluster, also materialize the selected base model:

```bash
hf download Qwen/Qwen3-VL-8B-Instruct \
  --local-dir models/Qwen3-VL-8B-Instruct
```

Use [Qwen3-VL-32B-Instruct](https://huggingface.co/Qwen/Qwen3-VL-32B-Instruct)
for the 32B launchers. Pass the downloaded directory through
`MODEL_PATH=models/Qwen3-VL-8B-Instruct` (or its 32B counterpart) when
training offline. See [Data](docs/DATA.md) for schemas, row-count checks, all
official benchmark sources, image extraction and alternative shared-data
layouts.

### 3. Train

Each reported optimizer/scale combination has one self-contained shell
launcher. The GRPO + NAS-PO 8B reference checkpoint was trained on one node
with 8 NVIDIA H100 80 GB HBM3 GPUs (reported by the driver as M402); the
reported 32B run uses two nodes with 8 H100 GPUs per node.

```bash
# GRPO + NAS-PO, Qwen3-VL-8B
bash examples/configs/train_grpo_8b.sh

# Print and audit the full effective command without loading a model
bash examples/configs/train_grpo_8b.sh --dry-run
```

Paths can be overridden without editing the launcher:

```bash
MODEL_PATH=/shared/models/Qwen3-VL-8B-Instruct \
DATA_ROOT=/shared/data \
OUTPUT_DIR=/shared/checkpoints/naspo-grpo-8b \
bash examples/configs/train_grpo_8b.sh
```

`DATA_ROOT` must contain
`NASPO_ViRL39K_train/data/*.parquet` and
`NASPO_MMK12_test/data/*.parquet`. `TRAIN_DATA` and `VAL_DATA` may be used
for independent path overrides or set to the two prepared Hugging Face
repository IDs for direct online loading.

The reported 32B experiment uses **2 nodes × 8 H100 GPUs**. Run
`launch_multinode.sh` on both nodes with the same `WORLD_SIZE`,
`MASTER_ADDR`, `MASTER_PORT`, and storage paths; only `RANK` differs. For
example, if the head node is reachable at `10.0.0.1`:

```bash
# Node 0 (Ray head)
RANK=0 WORLD_SIZE=2 MASTER_ADDR=10.0.0.1 MASTER_PORT=6379 RESOURCE_GPU=8 \
MODEL_PATH=/shared/models/Qwen3-VL-32B-Instruct \
DATA_ROOT=/shared/data \
OUTPUT_DIR=/shared/checkpoints/naspo-grpo-32b \
bash examples/configs/launch_multinode.sh \
  examples/configs/train_grpo_32b_multinode.sh

# Node 1 (run concurrently)
RANK=1 WORLD_SIZE=2 MASTER_ADDR=10.0.0.1 MASTER_PORT=6379 RESOURCE_GPU=8 \
MODEL_PATH=/shared/models/Qwen3-VL-32B-Instruct \
DATA_ROOT=/shared/data \
OUTPUT_DIR=/shared/checkpoints/naspo-grpo-32b \
bash examples/configs/launch_multinode.sh \
  examples/configs/train_grpo_32b_multinode.sh
```

Replace `10.0.0.1` with the head node's reachable IP and choose a free port.
The repository, model, data, and checkpoint paths must resolve consistently
on both nodes; a shared filesystem is recommended. For the other optimizers,
replace the final script with `train_dapo_32b_multinode.sh` or
`train_gspo_32b_multinode.sh`. The effective 32B command can be inspected
without starting Ray:

```bash
bash examples/configs/train_grpo_32b_multinode.sh --dry-run
```

| Optimizer | 8B launcher | 32B launcher |
|---|---|---|
| GRPO | `train_grpo_8b.sh` | `train_grpo_32b_multinode.sh` |
| DAPO | `train_dapo_8b.sh` | `train_dapo_32b_multinode.sh` |
| GSPO | `train_gspo_8b.sh` | `train_gspo_32b_multinode.sh` |

All files are under [`examples/configs`](examples/configs). Multi-node
launching, complete hyperparameters and checkpoint merging are documented in
[Training](docs/TRAINING.md). The full hardware, operating-system, software,
and run-configuration record for the released 8B GRPO checkpoint is in
[Training Environment](docs/TRAINING_ENVIRONMENT.md).

### 4. Evaluate

`NASPO-Eval` retains the stable evaluation architecture used in our
experiments: LLaMA-Factory preprocessing/templates, vLLM generation and the
same `mathruler` rule-based scorer. Only public paths, the Qwen3-VL entry,
paper datasets and paper sampling settings are configured for this release.

```bash
# Install the bundled evaluation framework into the same environment
python -m pip install -e ./NASPO-Eval

cd NASPO-Eval

# Download and extract all eight paper evaluation configurations
bash naspo_eval/preprocess/preprocess_all.sh

# Infer all configurations with a local path or Hugging Face repository
MODEL=ANke121/NAS-PO-GRPO-Qwen3-VL-8B \
CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 \
bash naspo_eval/run_infer_all.sh

# Rule-based Accuracy@8 scoring
bash naspo_eval/run_eval.sh \
  --dir infer_outputs/NAS-PO-GRPO-Qwen3-VL-8B
```

See the standalone [NASPO-Eval README](NASPO-Eval/README.md) for single-dataset
commands, data layout, 32B inference and metric aggregation.

## Model zoo

| Policy optimizer | Qwen3-VL-8B | Qwen3-VL-32B |
|---|---|---|
| GRPO | [NAS-PO-GRPO-Qwen3-VL-8B](https://huggingface.co/ANke121/NAS-PO-GRPO-Qwen3-VL-8B) | [NAS-PO-GRPO-Qwen3-VL-32B](https://huggingface.co/ANke121/NAS-PO-GRPO-Qwen3-VL-32B) |
| DAPO | [NAS-PO-DAPO-Qwen3-VL-8B](https://huggingface.co/ANke121/NAS-PO-DAPO-Qwen3-VL-8B) | [NAS-PO-DAPO-Qwen3-VL-32B](https://huggingface.co/ANke121/NAS-PO-DAPO-Qwen3-VL-32B) |
| GSPO | [NAS-PO-GSPO-Qwen3-VL-8B](https://huggingface.co/ANke121/NAS-PO-GSPO-Qwen3-VL-8B) | [NAS-PO-GSPO-Qwen3-VL-32B](https://huggingface.co/ANke121/NAS-PO-GSPO-Qwen3-VL-32B) |

The paper reports full results for all three 8B optimizers and GRPO at 32B.
The 32B DAPO/GSPO checkpoints are provided without assigning unpublished
scores.

## Repository structure

```text
assets/                  paper figures used by this README
docs/                    method, installation, data and training guides
examples/configs/        six paper-aligned experiment launchers
examples/format_prompt/  ViRL39K reasoning prompt
examples/reward_function rule-based training verifier
NASPO-Eval/              LLaMA-Factory/vLLM evaluation stack
scripts/                 FSDP checkpoint conversion
verl/                    distributed RLVR and NAS-PO implementation
```

## Acknowledgements

This codebase builds on [EasyR1](https://github.com/hiyouga/EasyR1) and
[veRL](https://github.com/volcengine/verl). We used the public
[PAPO](https://github.com/MikeWangWZHL/PAPO) release as a reference for
organizing the ViRL39K/MMK12 files and evaluation workflow; the datasets and
benchmarks themselves are credited to their original creators in
[Data](docs/DATA.md). The standalone evaluator retains components from
[LLaMA-Factory](https://github.com/hiyouga/LLaMA-Factory). We thank the
[Qwen3-VL](https://github.com/QwenLM/Qwen3-VL),
[vLLM](https://github.com/vllm-project/vllm), Hugging Face and upstream
benchmark contributors.

## Citation

Citation information will be added after the anonymous review period.

<!-- BibTeX intentionally omitted during double-blind review. -->

## License

The code is released under the [Apache License 2.0](LICENSE). Bundled or
derived components retain their original copyright notices. Base models,
training data and evaluation benchmarks remain subject to their respective
upstream licenses and terms; see [NOTICE](NOTICE).
