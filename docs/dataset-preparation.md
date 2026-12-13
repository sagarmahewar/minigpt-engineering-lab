# Dataset Preparation (Phase 1)

## Dataset choice

- Dataset: `roneneldan/TinyStories` (Hugging Face Datasets)
- Purpose: initial small-language-model corpus for local experiments and educational training runs
- Builder-reported split sizes:
  - train: 2,119,719 rows
  - validation: 21,990 rows
- Builder-reported download size: 1,000,775,442 bytes
- Builder-reported dataset size: 1,930,726,793 bytes

## What this phase script does

- Loads TinyStories from Hugging Face Datasets
- Uses existing train/validation splits when available
- Optionally limits split size for quick local experiments
- Applies conservative normalization (whitespace collapse only)
- Exports plain text corpora:
  - `train.txt`
  - `validation.txt`
- Writes dataset metadata JSON with:
  - license as reported by dataset builder
  - row counts
  - text length statistics
  - sample rows
  - config snapshot

## Configuration source

`configs/phase1_data_config.json`

Editable settings include:

- dataset name and text field
- random seed
- sequence length and batch size placeholders for next phase
- train/validation row limits
- output directories

## Reproducible command

```bash
python scripts/prepare_dataset.py --config configs/phase1_data_config.json
```

## Notes

### License note

- `load_dataset_builder(...).info.license` returns an empty string for this dataset.
- The Hugging Face dataset page metadata contains a `cdla-sharing-1.0` license URL.
- Before broader sharing or redistribution workflows, verify the license terms directly from the dataset page and repository.

### Latest run summary (actual output)

- Config: `configs/phase1_data_config.json`
- Train limit: 50,000 (4 empty rows removed during preprocessing => 49,996 exported)
- Validation limit: 5,000 (no empty rows removed)
- Exported files:
  - `data/processed/tinystories_phase1/train.txt` (~42 MB)
  - `data/processed/tinystories_phase1/validation.txt` (~4.2 MB)
  - `data/processed/tinystories_phase1/dataset_metadata.json`
- Character-length stats:
  - train: min=57, max=4149, mean=887.87
  - validation: min=252, max=3991, mean=871.89
- Approximate whitespace-token stats:
  - train: min=12, max=858, mean=174.72
  - validation: min=53, max=840, mean=171.70
