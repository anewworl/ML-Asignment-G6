# ML-Asignment-G6 — Topic 6: Probabilistic forecasting and uncertainty quantification

Machine Learning and Applications (HCMUT). Team: **Phan Văn Nguyên Khánh** (2470883, leader) and
**Nguyễn Nhật Tân** (2470892). Proposal: [docs/Topic6_Proposal_ML.pdf](docs/Topic6_Proposal_ML.pdf).

We reproduce **DeepAR** (Salinas, Flunkert, Gasthaus & Januschowski, *DeepAR: Probabilistic forecasting
with autoregressive recurrent networks*, IJF 2020, https://doi.org/10.1016/j.ijforecast.2019.07.001,
arXiv https://arxiv.org/abs/1704.04110) on the Electricity and Traffic benchmarks, compare it with
seasonal naive, linear and LightGBM quantile regression, add split conformal / CQR intervals, and study
ACI / EnbPI under distribution shift.

| Assignment step | Where |
|---|---|
| 3. Literature review & core maths | [docs/LITERATURE.md](docs/LITERATURE.md) |
| 4. Baselines + progress report | `scripts/run_baselines.py`, [docs/PROGRESS_REPORT.md](docs/PROGRESS_REPORT.md) |
| 5. Reproduction + ablations | `scripts/run_deepar.py`, `scripts/run_conformal.py`, [results/tables/](results/tables/) |
| 6. Extension (distribution shift) | `scripts/run_shift.py`, [results/tables/shift.md](results/tables/shift.md) |
| Results and discussion | [docs/RESULTS.md](docs/RESULTS.md) |
| Experiment log, protocol and search spaces | [docs/EXPERIMENTS.md](docs/EXPERIMENTS.md) |
| Final presentation | [Slides/Final.pptx](Slides/Final.pptx), video below |

## Presentation video

[![Watch the presentation on YouTube](https://img.youtube.com/vi/bGSiwtTXDcU/maxresdefault.jpg)](https://youtu.be/bGSiwtTXDcU)

YouTube: https://youtu.be/bGSiwtTXDcU · Google Drive backup:
https://drive.google.com/file/d/1J-owE4soVuzCmM8WxwP64FJjWtDtRMta/view?usp=drive_link

The video file itself (`Slides/presentation_clip.mp4`, 108 MB) is not in the repository because GitHub
rejects files over 100 MB; use the links above.

## Data

| Dataset | Source | Series | Frequency | Test period |
|---|---|---|---|---|
| Electricity | UCI ElectricityLoadDiagrams20112014, https://archive.ics.uci.edu/dataset/321/electricityloaddiagrams20112014 | 370 | hourly | 2014-09-01, 7 × 24 h |
| Traffic | UCI PEMS-SF, https://archive.ics.uci.edu/dataset/204/pems+sf | 963 | hourly | 2008-06-15, 7 × 24 h |

We use the hourly versions packaged by GluonTS (https://github.com/awslabs/gluonts) as
`electricity_nips` / `traffic_nips`, the same versions and test windows as the DeepAR paper. They are
downloaded automatically from
https://github.com/mbohlkeschneider/gluon-ts/tree/mv_release/datasets on first use.

Chronological split (no shuffling): `train | tune 7 d | calib 14 d | test 7 d`. *tune* is used for
early stopping and model selection, *calib* for conformal calibration, *test* for the final numbers
(7 rolling 24-hour-ahead forecasts, as in the paper).

## Install

```bash
py -3.12 -m venv .venv
.venv\Scripts\activate
pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cu124
pip install -r requirements.txt
pip install -e .            # installs src/t6 as the package `t6` (editable), used by every script
pip install -r requirements-extra.txt   # only for scripts/run_extra_models.py (AutoETS, Chronos-2)
```

## Reproduce everything

```bash
python src/t6/data.py                                         # download + describe the splits
python scripts/explore_data.py                                # data figures (figures/eda_*.png), results/tables/eda.md
python scripts/run_baselines.py --config configs/baselines.yaml
python scripts/run_deepar.py --config configs/deepar_main.yaml
python scripts/run_deepar.py --config configs/deepar_ablation.yaml
python scripts/run_conformal.py
python scripts/run_shift.py
python scripts/summarize.py                                   # tables in results/tables, figures in figures/
```

Hardware used: laptop with NVIDIA GeForce RTX 3050 Ti Laptop GPU (4 GB), Windows 11, Python 3.12,
PyTorch 2.6 (CUDA 12.4). Training time and parameter counts are stored in every
`results/metrics/<dataset>/<model>_s<seed>.json`.

## Tests

```bash
pip install pytest
pytest -q
```

The tests run on a small synthetic panel, so they need no download and no GPU. They check that the
splits are chronological, contiguous and of the documented length; that no baseline feature or
seasonal naive forecast uses values at or after the forecast origin; that the scale factor is computed
on the training split only; and that the metrics match known answers (the pinball loss is minimised
by the quantile, rho_0.5 = ND, CRPS matches the closed form for a Gaussian forecast). GitHub Actions
runs them on every push (`.github/workflows/tests.yml`).

## Repository layout

```
configs/            one YAML config per experiment
src/t6/data.py      download, dense (T, N) matrix, chronological splits
src/t6/baselines.py seasonal naive, linear QR, LightGBM QR, tabular features
src/t6/deepar.py    DeepAR in PyTorch (Gaussian / Student-t / negative binomial)
src/t6/conformal.py split conformal, CQR, ACI, EnbPI-style sliding window
src/t6/metrics.py   rho-risk, CRPS, PICP, width, ND, NRMSE
scripts/            experiment entry points, explore_data.py (EDA), summarize.py
tests/              pytest suite on synthetic data (splits, leakage, metrics, EDA)
results/metrics/    per-run JSON / CSV metrics (committed)
results/tables/     Markdown tables used in the report
figures/            report figures
docs/               proposal, literature review, progress report, experiment notes
```

## Credits and what we wrote

All code in `src/` and `scripts/` was written by the team for this project, with help from an AI
coding assistant (Claude, Anthropic), declared in the report as required by §4.4 of the assignment.
No code was copied from public repositories. The DeepAR implementation follows the paper and was
checked against the design of the GluonTS PyTorch DeepAR
(https://github.com/awslabs/gluonts/tree/dev/src/gluonts/torch/model/deepar). Libraries:
PyTorch (https://pytorch.org), LightGBM (https://github.com/microsoft/LightGBM), NumPy, pandas,
scikit-learn, Matplotlib. Conformal methods are implemented from the papers cited in
`src/t6/conformal.py` rather than with MAPIE (https://github.com/scikit-learn-contrib/MAPIE), because
our scores are pooled across series and horizons, which MAPIE does not support directly.
