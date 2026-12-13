# Phase 1 Learning Notes

## Environment observations (recorded)

- Date: 2026-12-10
- Host OS: Darwin 27.2.0 (arm64)
- CPU: Apple M5 Max
- Memory: 64 GiB
- Disk free near project root: ~1.7 TiB
- Python detected:
  - `/opt/homebrew/opt/python@3.15/bin/python3.15` (3.15.2)
  - `/opt/homebrew/bin/python3.11` (3.11.18)

At this point in setup, required ML/data packages were not installed yet in the checked interpreters.

After creating `.venv` with Python 3.11 and installing requirements:

- torch: 2.15.0
- datasets: 4.8.5
- tokenizers: 0.23.3
- numpy: 2.4.6
- matplotlib: 3.11.2
- pytest: 8.4.2
- MPS built: true
- MPS available: true

## Why Python 3.11 for this project setup

PyTorch and ecosystem wheels are typically available and stable on 3.11 for Apple Silicon; this reduces setup friction for local MPS training.

## Phase 1 implementation notes

- Keep preprocessing simple and explicit.
- Avoid heavy normalization so corpus meaning is preserved.
- Export text corpus now to simplify tokenizer training in the next phase.
- Remove empty-text rows after normalization to avoid blank training lines.
