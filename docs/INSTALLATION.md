# Installation and troubleshooting

## Verified environment

The release has been import-checked with:

| Component | Version |
|---|---:|
| Python | 3.12 |
| CUDA toolkit/runtime | 12.8 |
| PyTorch / torchvision / torchaudio | 2.8.0 / 0.23.0 / 2.8.0 |
| Transformers | 4.57.1 |
| vLLM | 0.11.0 |
| Ray | 2.53.0 |
| FlashAttention | 2.8.3 |
| Datasets | 4.0.0 |
| Qwen VL Utils | 0.0.14 |
| mathruler / pylatexenc | 0.1.0 / 2.10 |

The GRPO + NAS-PO 8B reference checkpoint used eight NVIDIA H100
80 GB HBM3 GPUs (reported as M402 by the driver metadata). The reported 32B
configuration also uses H100 80 GB GPUs. Other Ampere or Hopper GPUs can be
used for initialization and engineering checks, but changing GPU count,
batching or model scale changes the experiment. See
[Training Environment](TRAINING_ENVIRONMENT.md) for the archived 8B hardware
and software record.

These versions were reconstructed from the recorded experiment environment,
the packages imported by the released source, and an import check in the
working NAS-PO environment. `requirements/runtime.txt` therefore lists the
direct runtime dependencies needed by this repository, while
`requirements/reproducibility.txt` records the core versions of the reported
stack.

## Clean environment

```bash
conda create -n naspo python=3.12 -y
conda activate naspo

python -m pip install --upgrade pip setuptools wheel packaging ninja

python -m pip install \
  torch==2.8.0 torchvision==0.23.0 torchaudio==2.8.0 \
  --index-url https://download.pytorch.org/whl/cu128

cd /path/to/NAS-PO
python -m pip install -r requirements/runtime.txt
python -m pip install -e . --no-deps
```

The exact direct package record is in
[`requirements/reproducibility.txt`](../requirements/reproducibility.txt).
It is a reproducibility record, not a universal lock file for every driver
and operating system.

## FlashAttention

First try the standard installation:

```bash
python -m pip install flash-attn==2.8.3 --no-build-isolation
python -c "import flash_attn; print(flash_attn.__version__)"
```

### Fix `GLIBC_2.32 not found`

This error means that pip installed a CUDA extension built against a newer
Linux GLIBC than the host provides. It is not a NAS-PO or GPU-model error.
Rebuild the extension on the current host:

```bash
python -m pip uninstall -y flash-attn

# This toolkit must contain nvcc and match torch.version.cuda.
export CUDA_HOME=/usr/local/cuda-12.8
export PATH="${CUDA_HOME}/bin:${PATH}"
export LD_LIBRARY_PATH="${CUDA_HOME}/lib64:${LD_LIBRARY_PATH:-}"

python -c "import torch; print('PyTorch CUDA:', torch.version.cuda)"
"${CUDA_HOME}/bin/nvcc" --version

# FlashAttention 2.8.3 uses the sm_80 kernel family for Ampere
# (A100, RTX A6000, RTX 3090) and sm_90 for Hopper (H100/H800).
export FLASH_ATTN_CUDA_ARCHS=80   # use 90 on H100/H800
export FLASH_ATTENTION_FORCE_BUILD=TRUE
export MAX_JOBS=4
export NVCC_THREADS=2

python -m pip install --force-reinstall --no-cache-dir --no-deps \
  flash-attn==2.8.3 --no-build-isolation

python -c "import flash_attn; print('FlashAttention:', flash_attn.__version__)"
```

An RTX A6000 or RTX 3090 has hardware compute capability 8.6, but
FlashAttention 2.8.3's build selector intentionally compiles its Ampere
kernel family with `FLASH_ATTN_CUDA_ARCHS=80`; `86` is not a selector offered
by that release. H100/H800 uses `90`.

Do not point `CUDA_HOME` at an older system CUDA installation merely because
it is first on `PATH`. A common failure is PyTorch built for CUDA 12.8 while
`nvcc --version` resolves to CUDA 10 or 11.

### Diagnose the loaded extension

```bash
python - <<'PY'
import flash_attn_2_cuda
print(flash_attn_2_cuda.__file__)
PY

ldd "$(python -c 'import flash_attn_2_cuda; print(flash_attn_2_cuda.__file__)')" \
  | grep 'not found' || true
```

## `pylatexenc` is required

`mathruler` imports `pylatexenc` at reward-worker startup. If Ray reports
`No module named 'pylatexenc'`, install the pinned package in the same Python
environment used to start Ray:

```bash
python -m pip install pylatexenc==2.10
python -c "from mathruler.grader import grade_answer; import pylatexenc; print('ok')"
```

After repairing an environment, stop stale Ray workers before retrying:

```bash
ray stop --force
```

## Evaluation dependencies

`NASPO-Eval` retains the LLaMA-Factory-based evaluator used in the
experiments. Install its bundled package after the training environment:

```bash
python -m pip install -e ./NASPO-Eval
```

This adds the LLaMA-Factory data/template dependencies from
`NASPO-Eval/pyproject.toml` while retaining the already installed PyTorch,
Transformers and vLLM versions. The evaluation package intentionally omits
the unused upstream web UI/API dependencies, which can otherwise replace
vLLM's server stack with incompatible versions.
`NASPO-Eval/requirements.txt` and `NASPO-Eval/requirements-upstream.txt`
preserve the original evaluator snapshot for provenance; their older
Qwen2.5-era pins should not replace the verified Qwen3-VL stack above.

## Verification levels

```bash
# Package and CUDA-extension imports
python - <<'PY'
import flash_attn, mathruler, pylatexenc, ray, torch, transformers, vllm
print(torch.__version__, torch.version.cuda)
print(transformers.__version__, vllm.__version__, flash_attn.__version__)
PY

# Construct all six commands without loading weights
for script in examples/configs/train_*.sh; do
  bash "$script" --dry-run >/dev/null
done

# Syntax checks
python -m compileall -q verl examples scripts NASPO-Eval/naspo_eval
```

A full functional smoke test additionally requires a compatible Qwen3-VL
checkpoint and GPUs. Reduced batches or a smaller model are appropriate for
initialization tests, but their metrics are not paper reproduction results.
