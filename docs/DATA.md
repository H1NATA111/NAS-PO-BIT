# Data

NAS-PO uses ViRL39K for RLVR training, MMK12 for lightweight in-training
monitoring, and eight configurations derived from seven out-of-domain
benchmarks for final evaluation. Dataset files are not stored in the source
repository.

## Training and monitoring data

| Purpose | Original source | Prepared NAS-PO release | Expected rows |
|---|---|---|---:|
| RLVR training | [TIGER-Lab/ViRL39K](https://huggingface.co/datasets/TIGER-Lab/ViRL39K) | [`ANke121/NASPO_ViRL39K_train`](https://huggingface.co/datasets/ANke121/NASPO_ViRL39K_train) | 38,870 |
| Optional monitoring | [FanqingM/MMK12](https://huggingface.co/datasets/FanqingM/MMK12) | [`ANke121/NASPO_MMK12_test`](https://huggingface.co/datasets/ANke121/NASPO_MMK12_test) | 2,000 |

The prepared datasets expose the fields consumed by the trainer:

- `problem`: question text, including an `<image>` placeholder when needed;
- `images`: a list of decoded images or image records; and
- `answer`: verifier ground truth.

MMK12 is used only for in-training monitoring. The final model comparison is
performed with the independent evaluation suite; training does not evaluate
every checkpoint on the complete benchmark.

### Hugging Face loading

The prepared releases can be loaded directly with `datasets`:

```bash
python - <<'PY'
from datasets import load_dataset

train = load_dataset("ANke121/NASPO_ViRL39K_train", split="train")
val = load_dataset("ANke121/NASPO_MMK12_test", split="train")
print("train:", len(train), "validation:", len(val))
assert len(train) == 38870
assert len(val) == 2000
PY
```

### Launcher-ready local layout

From the NAS-PO repository root, download the two repositories into the
locations used by all six launchers:

```bash
hf download ANke121/NASPO_ViRL39K_train --repo-type dataset \
  --local-dir data/NASPO_ViRL39K_train
hf download ANke121/NASPO_MMK12_test --repo-type dataset \
  --local-dir data/NASPO_MMK12_test
```

The resulting structure is:

```text
data/
├── NASPO_ViRL39K_train/
│   └── data/
│       ├── train-00000-of-00006.parquet
│       └── ...
└── NASPO_MMK12_test/
    └── data/
        └── train-00000-of-00001.parquet
```

Training can then start without a data-path override:

```bash
bash examples/configs/train_grpo_8b.sh
```

For a shared cluster filesystem, point `DATA_ROOT` at the directory containing
the two downloaded dataset repositories:

```bash
DATA_ROOT=/shared/data \
bash examples/configs/train_grpo_8b.sh
```

The effective paths are
`$DATA_ROOT/NASPO_ViRL39K_train/data` and
`$DATA_ROOT/NASPO_MMK12_test/data`. `TRAIN_DATA` and `VAL_DATA` remain
available as independent overrides. They may also be set to
`ANke121/NASPO_ViRL39K_train` and `ANke121/NASPO_MMK12_test` for direct
online loading.

The loader accepts a local parquet/JSON/CSV file, a directory of homogeneous
shards, a dataset saved with `Dataset.save_to_disk`, or a Hugging Face dataset
repository ID.

### Integrity check

Check the local row counts before allocating GPUs:

```bash
python - <<'PY'
from datasets import load_dataset
from pathlib import Path

train_files = sorted(Path("data/NASPO_ViRL39K_train/data").glob("*.parquet"))
val_files = sorted(Path("data/NASPO_MMK12_test/data").glob("*.parquet"))
assert train_files, "Training parquet shards were not found."
assert val_files, "Monitoring parquet shards were not found."

train = load_dataset("parquet", data_files=[str(p) for p in train_files], split="train")
val = load_dataset("parquet", data_files=[str(p) for p in val_files], split="train")
print("train:", len(train), "validation:", len(val))
assert len(train) == 38870, "The training download is incomplete."
assert len(val) == 2000, "The MMK12 download is incomplete."
PY
```

## Final evaluation benchmark

The paper reports eight configurations derived from seven benchmarks. They
are distributed together in
[`ANke121/NASPO_eval`](https://huggingface.co/datasets/ANke121/NASPO_eval).

| Group | Display name | NAS-PO split | Prepared rows | Original source |
|---|---|---|---:|---|
| General | MMK12 | `NASPO_MMK12` | 2,000 | [FanqingM/MMK12](https://huggingface.co/datasets/FanqingM/MMK12) |
| General | Geo3K | `hiyouga_geometry3k` | 601 | [InterGPS/Geometry3K](https://github.com/lupantech/InterGPS) ([HF mirror](https://huggingface.co/datasets/hiyouga/geometry3k)) |
| General | MathVerse | `AI4Math_MathVerse` | 2,180 | [AI4Math/MathVerse](https://huggingface.co/datasets/AI4Math/MathVerse) |
| General | MathVista | `AI4Math_MathVista` | 1,000 | [AI4Math/MathVista](https://huggingface.co/datasets/AI4Math/MathVista) |
| General | We-Math | `We_Math` | 1,740 | [We-Math/We-Math](https://huggingface.co/datasets/We-Math/We-Math) |
| Vision-dependent | MMMU-Pro | `MMMU_MMMU_Pro` | 1,730 | [MMMU/MMMU_Pro](https://huggingface.co/datasets/MMMU/MMMU_Pro) |
| Vision-dependent | MathVerse_V | `AI4Math_MathVerse_vision_dependent` | 1,308 | MathVerse vision-dependent configuration |
| Vision-dependent | LogicVista | `lscpku_LogicVista` | 447 | [lscpku/LogicVista](https://huggingface.co/datasets/lscpku/LogicVista) |

MathVerse_V is a vision-dependent configuration derived from the same
MathVerse benchmark; it is not a separate source dataset.
MathVista and MathVerse instances without rule-verifiable answers are
excluded. No additional research-only benchmark is included in the public
eight-configuration launcher.

## Evaluation preprocessing

From the repository root:

```bash
python -m pip install -e ./NASPO-Eval
cd NASPO-Eval
bash naspo_eval/preprocess/preprocess_all.sh
```

This command obtains all eight configurations and their image archives from
[`ANke121/NASPO_eval`](https://huggingface.co/datasets/ANke121/NASPO_eval);
users do not need to download the seven upstream datasets separately.

Override the prepared dataset repository when using a mirror:

```bash
REPO_ID=your-namespace/NASPO_eval \
bash naspo_eval/preprocess/preprocess_all.sh
```

The stable preprocessing workflow is retained:

1. each named Hugging Face split is converted to ShareGPT-style JSON under
   `NASPO-Eval/data/naspo/`;
2. the corresponding image archive is downloaded;
3. archives are extracted under `NASPO-Eval/data/images/`; and
4. `data/dataset_info.json` maps the eight dataset keys to the local JSON
   files for LLaMA-Factory.

Expected layout:

```text
NASPO-Eval/data/
├── dataset_info.json
├── naspo/
│   ├── NASPO_MMK12.json
│   ├── AI4Math_MathVerse.json
│   └── ...
└── images/
    ├── NASPO_MMK12_test/
    ├── AI4Math_MathVerse/
    └── ...
```

Upstream datasets and images retain their own licenses and terms. Consult the
linked source cards before redistribution.
