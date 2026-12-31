# Spectral Learning Network (SLN)

Automatic modulation classification (AMC) from raw I/Q samples.
Datasets: RadioML 2016.10a and 2016.10b.

> **Status: under rebuild.** The original Keras prototype now lives in [`legacy/`](legacy/).
> The project is being turned into a reproducible PyTorch benchmark.
> Its goal is to answer one question: *is the custom SLN model better or worse than standard AMC models?*
> **Answer so far:** the original SLN scores below every baseline tested. The redesigned SLN-v2 is
> close to the best ones. See [Results](#results).

## Why the rebuild
The prototype reached ~68% test accuracy, but only for SNR > 0 dB and with the **true SNR as an input**.
That number can't be compared with published results.
The new protocol fixes this:
- full SNR range (−20…18 dB)
- one shared stratified split
- 5 seeds, with confidence intervals
- literature baselines trained with the same recipe

## Results
RadioML 2016.10a, test accuracy over all SNRs (−20…18 dB), mean ± 95% CI over 5 seeds:

| Model | All SNRs (%) | SNR ≥ 0 dB (%) | Parameters |
|---|---|---|---|
| CLDNN | 61.6 ± 0.2 | 90.3 | 87k |
| MCLDNN | 60.5 ± 0.3 | 88.8 | 406k |
| **SLN-v2** | 60.3 ± 1.0 | 89.3 | 113k |
| LSTM-AP | 58.9 ± 2.5 | 87.0 | 201k |
| ResNet | 58.6 ± 1.2 | 86.9 | 105k |
| VT-CNN2 | 54.7 ± 0.3 | 81.2 | 2.83M |
| Cumulants + boosted trees | 52.1 ± 0.2 | 81.4 | – |
| **SLN (original)** | 49.4 ± 0.3 | 72.4 | 537k |

![Accuracy by SNR](reports/figures/benchmark_acc_vs_snr.png)

SLN-v2 ablations (full tables in [`reports/tables`](reports/tables)):
- Per-channel z-score input costs 11.0 points, and a flatten head costs 4.3 points.
- The true SNR as an input adds 5.2 points, but a real receiver does not know it.
- Estimated SNR (M2M4 or learned) and raw input show no significant difference from SLN-v2.

The prototype setup (SNR > 0 dB, true SNR as input) reproduces at 68.0% (1 seed).

Caveats:
- Some seeds never learn to separate QAM16 from QAM64 (2 of 5 for LSTM-AP), which widens the intervals.
- The training schedule and the dropout type in MCLDNN and ResNet were changed after a first full
  run. Both were chosen on validation loss, but that first run's test scores had already been seen.
- `train_seconds` in the tables is inflated: the two suites ran at the same time on one GPU.

## Quick start
```bash
uv sync --extra cu128 --extra serve   # GPU; use --extra cpu without CUDA
uv run sln gpu       # shows the device training will use
uv run pytest
```

Training uses the GPU automatically when CUDA is available. Add `-s train.device=cuda` to fail
instead of falling back to the CPU. The dataset is kept in GPU memory; if it does not fit, use
`-s train.device_cache=false`.

## Reproduce the benchmark
Request the archive from DeepSig (see [Data](#data)) and save it in `data/raw/`, then:
```bash
uv run sln download                 # extracts data/raw/RML2016.10a.tar.bz2
uv run sln convert
uv run sln train configs/experiments/smoke.yaml          # 1% of the data, 1 epoch
uv run sln train configs/experiments/legacy_repro.yaml   # the original prototype setup
uv run sln bench configs/suites/benchmark.yaml           # 8 models x 5 seeds, resumable
uv run sln bench configs/suites/ablations.yaml
uv run sln report configs/suites/benchmark.yaml          # writes reports/tables and reports/figures
uv run sln report configs/suites/ablations.yaml
```
The report compares each run with the suite's reference model using Welch tests over seeds,
with Holm correction for multiple comparisons.

## Use a trained model
```bash
RUN=runs/benchmark/sln_v2/2016.10a/sln_v2-snr_none/seed0
uv run sln export $RUN              # model.onnx, checked against PyTorch
uv run sln serve $RUN               # HTTP API; interactive docs at http://127.0.0.1:8000/docs
uv run --extra cu128 --extra demo sln demo $RUN
docker build -t sln . && docker run -p 8000:8000 -v "$PWD/$RUN:/model:ro" sln
```
`POST /predict` takes `{"frames": [<2x128 I/Q>, ...]}`, plus `"snr_db": [...]` for models trained
with the true SNR as input.

## Roadmap
- [x] Day 1: scaffold, tooling, CI
- [x] Day 2: data pipeline
- [x] Day 3: training and evaluation engine
- [x] Day 4: port SLN (prototype result reproduced: 68.0%)
- [x] Days 5–7: baselines, SNR estimators, SLN-v2
- [x] Days 8–10: benchmark, ablation and statistics code
- [x] Day 11: API, ONNX, Docker (image not built yet)
- [x] Day 12: demo
- [x] Run the benchmark and ablations on RadioML 2016.10a
- [ ] Write the technical report, v1.0.0

## Data
RadioML datasets are © DeepSig, licensed CC BY-NC-SA 4.0. They are **not** included in this repo.
DeepSig asks for contact details first: <https://opendata.deepsig.io/datasets/2016.10/RML2016.10a.tar.bz2>.

## License
Code: MIT.
