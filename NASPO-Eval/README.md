# NASPO-Eval

Paper-aligned inference and rule-based evaluation for NAS-PO.

This directory intentionally retains the evaluation architecture used in the
experiments:

- the bundled **LLaMA-Factory** data loader, multimodal templates and Qwen3-VL
  preprocessing under `src/llamafactory/`;
- **vLLM** batched multimodal generation in `naspo_eval/run_infer.py`;
- the NAS-PO benchmark acquisition and local-data layout; and
- **mathruler** boxed-answer extraction and exact-match grading.


## 1. Environment

The easiest route is to reuse the NAS-PO training environment:

```bash
cd /path/to/NAS-PO
conda activate naspo

# Installs the bundled LLaMA-Factory package and its data/template dependencies.
python -m pip install -e ./NASPO-Eval

python - <<'PY'
import mathruler, pylatexenc, transformers, vllm
import llamafactory
print("transformers:", transformers.__version__)
print("vLLM:", vllm.__version__)
print("LLaMA-Factory import: ok")
PY
```

The verified Qwen3-VL stack is Python 3.12, PyTorch 2.8.0, Transformers
4.57.1 and vLLM 0.11.0. The root
[`requirements/runtime.txt`](../requirements/runtime.txt) includes
`mathruler==0.1.0` and its required `pylatexenc==2.10`.



## 2. Prepare the benchmark

Download and extract all eight reported configurations:

```bash
cd /path/to/NAS-PO/NASPO-Eval
bash naspo_eval/preprocess/preprocess_all.sh
```

The default source is the prepared
[`ANke121/NASPO_eval`](https://huggingface.co/datasets/ANke121/NASPO_eval)
Hugging Face dataset repository. Set `REPO_ID` to another mirror when needed.
The original source and attribution for every included benchmark are listed
in the root [Data guide](../docs/DATA.md#final-evaluation-benchmark);
MathVerse_V is a configuration of MathVerse rather than a separate source.
The command creates:

```text
data/
├── dataset_info.json
├── naspo/      # ShareGPT JSON
└── images/     # extracted benchmark images
```

To prepare one split with the original command:

```bash
SPLIT_NAME=NASPO_MMK12 \
bash naspo_eval/preprocess/preprocess.sh
```

| Reported name | Inference dataset key | Upstream split |
|---|---|---|
| MMK12 | `NASPO_MMK12` | `NASPO_MMK12` |
| Geo3K | `hiyouga_geometry3k` | `hiyouga_geometry3k` |
| MathVerse | `AI4Math_MathVerse` | `AI4Math_MathVerse` |
| MathVista | `AI4Math_MathVista` | `AI4Math_MathVista` |
| We-Math | `We-Math_We-Math` | `We_Math` |
| MMMU-Pro | `MMMU_MMMU_Pro` | `MMMU_MMMU_Pro` |
| MathVerse_V | `AI4Math_MathVerse_vision_dependent` | `AI4Math_MathVerse_vision_dependent` |
| LogicVista | `lscpku_LogicVista` | `lscpku_LogicVista` |

## 3. Inference

### One configuration

```bash
MODEL=/path/to/NAS-PO-GRPO-Qwen3-VL-8B \
DATASET=NASPO_MMK12 \
CUDA_VISIBLE_DEVICES=0 \
bash naspo_eval/run_infer.sh
```

The default output is:

```text
infer_outputs/NAS-PO-GRPO-Qwen3-VL-8B/NASPO_MMK12.jsonl
```

`MODEL` may be a Hugging Face repository or a local merged checkpoint.
`SAVE_PATH`, `DATA_DIR`, `BATCH_SIZE` and `MODEL_NAME` are also overridable.

### Complete benchmark

```bash
MODEL=/path/to/NAS-PO-GRPO-Qwen3-VL-8B \
CUDA_VISIBLE_DEVICES=0 \
bash naspo_eval/run_infer_all.sh
```

The original evaluator sets tensor parallelism to the number of visible GPUs.
For an 8B model, expose one GPU when it fits. For a 32B checkpoint, expose the
desired tensor-parallel group:

```bash
MODEL=/path/to/NAS-PO-GRPO-Qwen3-VL-32B \
CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 \
BATCH_SIZE=32 \
bash naspo_eval/run_infer_all.sh
```

Model weights will be released after AAAI 2027. Set `MODEL` to the local
path of your trained checkpoint.

## 4. Rule-based scoring

Score one prediction file:

```bash
bash naspo_eval/run_eval.sh \
  --file infer_outputs/NAS-PO-GRPO-Qwen3-VL-8B/NASPO_MMK12.jsonl
```

Score every JSONL under one model directory:

```bash
bash naspo_eval/run_eval.sh \
  --dir infer_outputs/NAS-PO-GRPO-Qwen3-VL-8B \
  --output-dir eval_results/NAS-PO-GRPO-Qwen3-VL-8B
```

Aggregate the latest result for each configuration:

```bash
python naspo_eval/summarize_results.py \
  --result-dir eval_results/NAS-PO-GRPO-Qwen3-VL-8B \
  --output eval_results/NAS-PO-GRPO-Qwen3-VL-8B/summary.json
```

The summary reports the unweighted five-configuration general mean, the
unweighted three-configuration vision-dependent mean and the unweighted
eight-configuration overall mean.

## Metric definition

The reported metric is **mean response Accuracy@8**:

1. sample eight responses independently for each item;
2. extract the boxed answer from each response;
3. compare each response with the ground truth using the rule-based verifier;
4. average the eight binary outcomes for the item; and
5. average items within each configuration.

This is not pass@8. Free-form items that cannot be checked by the rule-based
verifier are excluded by the prepared benchmark.

## Common issues

- `No module named pylatexenc`: run
  `python -m pip install pylatexenc==2.10` in the active environment.
- Dataset JSON not found: run from the `NASPO-Eval` directory or keep
  `DATA_DIR=data`; verify `data/naspo/*.json`.
- Image not found: confirm that preprocessing produced `data/images/` and
  that the process working directory is `NASPO-Eval` (the shell launchers
  handle this automatically).
- CUDA out of memory: reduce `BATCH_SIZE`; this does not change generation
  semantics.
- 32B cannot fit: expose more GPUs. The original evaluator derives tensor
  parallelism from `CUDA_VISIBLE_DEVICES`.

## Acknowledgements and license

This evaluator uses the public
[PAPO-Eval](https://github.com/MikeWangWZHL/PAPO) release as a reference for
data organization and workflow, while the individual benchmarks remain
credited to their original creators. It retains the
[LLaMA-Factory](https://github.com/hiyouga/LLaMA-Factory) inference
architecture and is licensed under Apache-2.0; see [LICENSE](LICENSE).
