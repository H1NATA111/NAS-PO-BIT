# Local training data

Place or link the prepared datasets here:

```text
data/
├── NASPO_ViRL39K_train/
│   └── data/*.parquet
└── NASPO_MMK12_test/
    └── data/*.parquet
```

Create this layout directly from Hugging Face:

```bash
hf download ANke121/NASPO_ViRL39K_train --repo-type dataset \
  --local-dir data/NASPO_ViRL39K_train
hf download ANke121/NASPO_MMK12_test --repo-type dataset \
  --local-dir data/NASPO_MMK12_test
```

All six training launchers use these local parquet directories by default.
Set `DATA_ROOT` when the two dataset repositories live elsewhere, or override
`TRAIN_DATA` and `VAL_DATA` independently. Dataset sources, schemas and
integrity checks are documented in [`../docs/DATA.md`](../docs/DATA.md).
