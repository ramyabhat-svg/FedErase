# FedErase Frontend — Client-Level Federated Unlearning in Healthcare Networks

Interactive Streamlit + Plotly demo of the five-hospital workflow:
**Federated Training → Hospital Withdrawal → Unlearning → Verification**, plus an explorer for your real experiment CSVs.

This directory is **frontend only**. It imports your research file and reads your CSVs; it never modifies them.

## Setup

```bash
# put this folder next to federase_v2.py and your CSVs, e.g.
#   FE2/
#     federase_v2.py
#     run_cal2_rec2.csv
#     federase_frontend/      <- this folder
cd federase_frontend
python -m pip install -r requirements.txt          # dashboard + CSV explorer + visual simulation
python -m pip install -r requirements-live.txt     # ONLY for live execution (torch, medmnist, scikit-learn, scipy)
python -m streamlit run app.py
```

Use `python -m pip` / `python -m streamlit` so the packages go into the same interpreter that runs the app.
The app looks for `../federase_v2.py` (then `../federase_v3.py`, `./federase_v2.py`) and for CSVs in `..`, `.` and `./results`.
Override both under **Sidebar → Paths**, or upload a CSV directly on the Results pages.

## What is connected to real execution

| Part | Status | How |
|---|---|---|
| FedAvg training rounds | **Live** | `fedavg(clients, 1, ...)` is called once per round so progress can be shown |
| Per-round accuracy / ASR, update norms, contribution weights | **Live** | computed from the real model and the real logged history |
| Fine-tuning, gradient ascent, FedEraser-style, full retraining | **Live** | your `finetune`, `grad_ascent`, `federaser`, `fedavg` |
| Verification of a live run | **Live** | `acc`, `asr`, plus agreement/JS with the same formulas as the experiment script (single seed) |
| Hospital network animation | **Visual** | always an illustration of the phases |
| Hospital withdrawal | Frontend logic | the chosen hospital is excluded from every correction call |
| Results Explorer, CSV verification | **CSV** | actual files; one configuration and one distribution at a time |
| Visual simulation mode | **Visual only** | no model, no metrics, nothing stored as a result |

`run()` in the research file builds its data setup inline, so `core/bridge.py` mirrors that block (partition → 80/20 split → backdoor planted in one hospital) and then calls your functions.
Live numbers will therefore not reproduce a CSV row exactly: rounds are run one at a time with an advanced seed, and default rounds/epochs are smaller. CSVs are the authoritative multi-seed results.

## Honesty rules built in

* The FedEraser-style method is labelled **simplified, not the canonical paper algorithm**.
* If a CSV contains repeated `(seed, dist, method)` rows (stacked configurations) the app warns instead of averaging them. A `run` column is treated as separate configurations selected one at a time.
* Missing columns are hidden, not filled. Std is blank when a method has one seed.
* Agreement/JS reference is auto-detected per file (the method that scores 1.000 against itself) and displayed.
* Live full-retraining reference is always trained first; the "Full retraining" method option is an independent second retrain (noise-floor check).
* If the withdrawn hospital is not the backdoor-probe hospital, the app warns that ASR is expected to stay high.
* No numbers are generated for visual simulation.

## Layout

```
app.py              pages, state, guided workflow
core/results.py     CSV discovery, validation, aggregation
core/viz.py         Plotly: hospital network, bars with seeds, trade-offs, live curves
core/bridge.py      safe import of the research file + live helpers
.streamlit/config.toml   dark theme
```

## Troubleshooting

* **"Live execution is unavailable"** — PyTorch/medmnist missing in the interpreter running Streamlit, or the research file was not found (set the path in the sidebar).
* **Slow live runs** — reduce rounds/epochs on the Training page; GPU is used automatically when available.
* **Dataset download** — the first live run downloads PneumoniaMNIST through `medmnist`; use "Synthetic smoke-test" to try the workflow offline.
