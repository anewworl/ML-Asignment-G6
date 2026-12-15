# Submission guide — Group 6, Topic 6: Probabilistic forecasting and uncertainty quantification

Machine Learning and Applications (HCMUT). Team: Phan Văn Nguyên Khánh (2470883, leader) and
Nguyễn Nhật Tân (2470892). Presentation format: **option B, recorded video**.

## The three deliverables (assignment §5.1)

| Deliverable | File in this folder | Also online |
|---|---|---|
| 1. Full report (PDF, LaTeX) | `report/main.pdf` (source `report/main.tex`, figures in `figures/`) | — |
| 2. Video presentation + slides | `Slides/presentation_clip.mp4`, `Slides/Final.pptx` | YouTube https://youtu.be/bGSiwtTXDcU · Drive https://drive.google.com/file/d/1J-owE4soVuzCmM8WxwP64FJjWtDtRMta/view?usp=drive_link |
| 3. Source code with README | `README.md`, `src/`, `scripts/`, `configs/` | GitHub https://github.com/anewworl/ML-Asignment-G6 |

The report follows the required structure: Introduction, Methods, Experiments (with ablations),
Extension (conformal prediction under distribution shift, the improvement part), Conclusion and
limitations, References, and appendices with additional experiments, task allocation and contribution
(%), declaration of AI tool use, and reproducibility notes.

## What is in the folder

| Path | Contents |
|---|---|
| `report/` | Final report, `main.pdf` |
| `report_week3/` | Week-3 progress report (baseline results) |
| `Slides/` | Final slide deck and the recorded presentation video |
| `docs/` | Proposal (`Topic6_Proposal_ML.pdf`), assignment brief, literature review, progress report, results and experiment log |
| `src/t6/` | Our Python package: data pipeline, baselines, DeepAR, PatchTST, conformal methods, metrics |
| `scripts/` | One script per experiment (baselines, DeepAR, conformal, shift, rolling evaluation, extra models) |
| `configs/` | One YAML config per experiment |
| `results/` | Metrics, tables and logs from our runs (checkpoints and forecasts are not included; they are regenerated) |
| `figures/` | All figures used in the report and slides |
| `tests/` | Unit tests (pytest), also run by GitHub Actions (`.github/workflows/tests.yml`) |
| `requirements.txt`, `requirements-extra.txt`, `pyproject.toml` | Python dependencies |

## How to run

See `README.md` for full install and reproduce steps. In short (Python 3.12):

```bash
py -3.12 -m venv .venv
.venv\Scripts\activate
pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cu124
pip install -r requirements.txt
pip install -e .
python scripts/run_baselines.py --config configs/baselines.yaml
python scripts/run_deepar.py --config configs/deepar_main.yaml
```

The Electricity and Traffic datasets (UCI, packaged by GluonTS) download automatically on first run:
https://archive.ics.uci.edu/dataset/321/electricityloaddiagrams20112014 and
https://archive.ics.uci.edu/dataset/204/pems+sf.
