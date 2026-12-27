# Spectral Learning Network (SLN)

Automatic modulation classification (AMC) from raw I/Q samples.
Datasets: RadioML 2016.10a and 2016.10b.

> **Status: under rebuild.** The original Keras prototype now lives in [`legacy/`](legacy/).
> The project is being turned into a reproducible PyTorch benchmark.
> Its goal is to answer one question: *is the custom SLN model better or worse than standard AMC models?*

## Why the rebuild
The prototype reached ~68% test accuracy, but only for SNR > 0 dB and with the **true SNR as an input**.
That number can't be compared with published results.
The new protocol fixes this:
- full SNR range (−20…18 dB)
- one shared stratified split
- 5 seeds, with confidence intervals
- literature baselines trained with the same recipe

## Quick start
```bash
uv sync --extra cu128 --extra serve   # GPU; use --extra cpu without CUDA
uv run pytest
```

## Roadmap
- [x] Day 1: scaffold, tooling, CI
- [x] Day 2: data pipeline
- [x] Day 3: training and evaluation engine
- [x] Day 4: port SLN (reproduction run pending)
- [x] Days 5–7: baselines, SNR estimators, SLN-v2 (code written, not yet run)
- [ ] Days 8–10: benchmark, ablations, statistics
- [ ] Day 11: API, ONNX, Docker
- [ ] Day 12: demo, technical report, v1.0.0

## Data
RadioML datasets are © DeepSig, licensed CC BY-NC-SA 4.0. They are **not** included in this repo.
Download them from <https://www.deepsig.ai/datasets>.

## License
Code: MIT.
