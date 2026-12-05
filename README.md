# FedErase — Client-Level Federated Unlearning in Healthcare Networks

Five simulated hospitals train a shared pneumonia classifier **without sharing patient data**. Then one hospital withdraws.
Deleting its records is not enough, because the shared model has already learned from them. **FedErase** studies how to remove a
withdrawn hospital's influence from the global model — and, just as important, how to *verify* that it is actually gone.

This repository contains:

1. **The experiments** (`federase_v2.py`) — federated training, four unlearning methods, and a backdoor-based forgetting test, run over multiple seeds.
2. **Real results** (CSV files) — mean ± std over seeds for IID and Non-IID hospital splits.
3. **An interactive demo** (`federase_frontend/`) — a Streamlit app that trains the five-hospital network live, withdraws a hospital, unlearns, and verifies.

---

## Contents

- [The problem](#the-problem)
- [Approach](#approach)
- [Repository structure](#repository-structure)
- [Quick start](#quick-start)
- [Running the demo (step by step)](#running-the-demo-step-by-step)
- [Reproducing the experiments](#reproducing-the-experiments)
- [Results](#results)
- [Glossary](#glossary)
- [Frontend features](#frontend-features)
- [Limitations](#limitations)
- [Troubleshooting](#troubleshooting)
- [Git hygiene](#git-hygiene)
- [References](#references)

---

## The problem

Hospitals can collaborate through **federated learning (FL)**: each trains on its own patients and only sends model updates to a server, which averages them (FedAvg).
Privacy rules (for example, the right to erasure) mean a hospital may later withdraw. But:

> Deleting a hospital's records does **not** remove what the global model learned from them.

The naive fix is to retrain from scratch without that hospital, which is exact but expensive. The research question is whether cheaper methods can remove a client's influence,
and how we can measure whether they did.

## Approach

```mermaid
flowchart LR
    A[5 hospitals<br/>train locally] --> B[Server<br/>FedAvg]
    B --> C[Original<br/>global model]
    C --> D{Hospital A<br/>withdraws}
    D --> E[Unlearning<br/>methods]
    D --> F[Full retraining<br/>reference]
    E --> G[Verification<br/>backdoor ASR, agreement, JS]
    F --> G
```

**Setting.** PneumoniaMNIST (binary chest X-ray, 28×28, about 4.7k training images and 624 test images) is split across five hospitals A–E,
either IID or Non-IID (label-skewed with a Dirichlet split). A small CNN is trained with FedAvg.

**Forgetting probe (backdoor).** Plain membership inference was near chance for this model size, so it cannot show forgetting.
Instead, a small white 3×3 trigger patch is stamped on a fraction of Hospital A's images (default 50%) and those images are relabelled to a fixed target class.
The model learns "patch → target". **Backdoor ASR** (attack success rate) then measures how much of Hospital A's planted influence is still in a model.
A model that never saw Hospital A should have a low ASR.

**Methods compared** (every one is an implemented function in `federase_v2.py`):

| Method | What it does |
|---|---|
| Original FedAvg | The trained model that included Hospital A. |
| Full retraining (reference) | FedAvg from scratch on the four remaining hospitals. The gold standard, and the slowest. |
| Fine-tuning | Continue FedAvg from the original model on the remaining hospitals only. No explicit removal. |
| Gradient ascent | Hospital A runs bounded gradient *ascent* on its own data, then the remaining hospitals run recovery rounds. |
| FedEraser-style | Replays the logged updates of the remaining hospitals, re-estimating each direction with short calibration training and keeping the logged update size. **A simplified implementation inspired by FedEraser, not the canonical paper algorithm.** |
| Retrain, 2nd seed | A second independent retrain. It shows how far two honest retrains differ from each other (the noise floor). |

**Metrics.** Clean test accuracy, backdoor ASR, Hospital A audit accuracy, clean and triggered prediction agreement with the retrained model, JS divergence, runtime, plus a LiRA-style membership attack (reported as a negative result).

---

## Repository structure

```
.
├── federase_v2.py                 # research code: data split, FedAvg, 4 unlearning methods, metrics, CLI
├── run_cal2_rec2.csv              # BEST run: FedEraser calibration epochs 2, recovery divisor 2, stride 1
├── run_s2_c2.csv                  # stride 2 / calibration epochs 2 run (speed vs forgetting)
├── federase_v2_results.csv        # default output file of the script (overwritten by runs without --out)
├── README.md                      # this file
├── .gitignore
└── federase_frontend/             # interactive demo (frontend only; never modifies the research code or CSVs)
    ├── app.py                     # Streamlit pages, state, guided workflow
    ├── requirements.txt           # core dashboard dependencies
    ├── requirements-live.txt      # + torch, medmnist, scikit-learn, scipy for live execution
    ├── README.md                  # frontend-specific notes
    ├── .streamlit/config.toml     # dark theme
    └── core/
        ├── bridge.py              # safe import of federase_v2.py and live-run helpers
        ├── results.py             # CSV discovery, validation and aggregation
        └── viz.py                 # Plotly figures (hospital network, charts)
```

**CSV columns.** `seed`, `dist` (`iid` / `noniid`), `method`, then metrics such as `test_acc`, `asr`, `A_audit_acc`, `agree_clean`, `agree_trig`, `js_clean`, `js_trig`, `mia_auc`, `tpr_at_1fpr`, `time_s`.
Each CSV is **one experiment configuration**; the configuration is encoded in its file name. The app never merges files.

---

## Quick start

**Requirements:** Python 3.10 or newer, about 2 GB free disk (PyTorch), internet on the first run (the dataset downloads automatically).

```bash
# 1. get the code
git clone <your-repo-url>
cd <repo-folder>

# 2. create an isolated environment (recommended)
python -m venv .venv
# Windows (cmd / PowerShell):
.venv\Scripts\activate
# macOS / Linux:
# source .venv/bin/activate

# 3. install everything needed for the live demo
python -m pip install -r federase_frontend/requirements-live.txt

# 4. launch the demo
cd federase_frontend
python -m streamlit run app.py
```

Streamlit opens **http://localhost:8501**. Always use `python -m pip` and `python -m streamlit` so packages install into the same Python that runs the app.

Only want the results dashboard and the animation (no training)? Install `requirements.txt` instead; Live mode is then unavailable and the app falls back to the visual simulation.

---

## Running the demo (step by step)

### Before you present
1. Do a **full dry run on the same laptop** and watch the timings. On a CPU the live flow takes a few minutes.
2. The first live run downloads PneumoniaMNIST. Do this beforehand so the demo does not depend on the network.
3. Use **one browser tab and do not refresh it**. A refresh clears the trained model from the session.
4. Keep the Results Explorer ready as a fallback; it works without training.

### Recommended settings

| Where | Setting | Value |
|---|---|---|
| Sidebar | Execution mode | **Live execution (real model)** |
| Training | FedAvg rounds | **15** (20 if you have time) |
| Training | Local epochs | **2** |
| Training | Backdoor fraction | **0.5** |
| Training | Data distribution | **IID** (Non-IID was unstable in the experiments) |
| Training | Backdoor-probe hospital | **A** |
| Training | Seed | **0** |
| Training | Dataset | **PneumoniaMNIST** |
| Withdrawal | Hospital to withdraw | **A** (it carries the backdoor) |
| Unlearning | Methods | **FedEraser-style, Fine-tuning, Gradient ascent** |
| Unlearning | Parameters | leave the defaults (calibration epochs 2, stride 1, recovery divisor 2, ascent epochs 1) |

The "Full retraining" method option is an independent second retrain. Skip it for the demo, because the reference retrain is already trained automatically.

### Suggested walkthrough

| Step | Page | What to do and say |
|---|---|---|
| 0 | **Overview** | Show which parts are live, visual-only, or CSV-based. |
| 1 | **1 · Federated Training** | Press **Start Training**. Point out that raw data stays at each hospital (hover the DB boxes for record counts) and only weights reach the server. Watch accuracy rise and ASR with it. |
| 2 | **2 · Hospital Withdrawal** | Pick **Hospital A**, press the red button. Explain that deleting records does not remove learned influence, and that its logged contribution is the unlearning target. |
| 3 | **3 · Unlearning Engine** | Tick the three methods and press **Run unlearning**. The reference retrain trains first, then each method. |
| 4 | **4 · Forgetting Verification** | Compare Original, the unlearned model, and the retrained reference. Focus on backdoor ASR, triggered agreement and runtime. State that this is one seed. |
| 5 | **📊 Results Explorer** | Select `run_cal2_rec2.csv`, choose IID, show ASR with the seed points and mean ± std. Use these numbers as your evidence. |

### What to say about the outcome
- Fine-tuning and gradient ascent remove only part of the backdoor (ASR stays well above the reference). They are cheaper but incomplete.
- The FedEraser-style method reaches an ASR close to retraining. Keep calling it simplified.
- If an unlearned model beats the retrained one on accuracy, say it received extra training; do not claim it is better than retraining.
- State the limit plainly: this tests one backdoor probe and is not a proof of deletion.

### Live vs Visual simulation
- **Live execution:** your research code really trains and unlearns the models on the machine; every number comes from that run.
- **Visual simulation:** animation only. Nothing is trained and no metrics appear. Useful when PyTorch is unavailable.

Live numbers are **one seed with fewer rounds** than the CSV runs, so they will not match a CSV row exactly. The CSVs are the authoritative multi-seed results.

---

## Reproducing the experiments

The script runs both IID and Non-IID for every seed, trains all methods, and appends results to a CSV after each seed.

```bash
python federase_v2.py -h                      # list the flags available in your copy
python federase_v2.py --seeds 5 --rounds 20 --n_refs 2 --poison_frac 0.5 --stride 1 --out run_new.csv
```

- `--out` sets the output file. **Use a different `--out` for every configuration** or the previous CSV is overwritten.
- `--synthetic` runs a quick smoke test with no download.
- `run_cal2_rec2.csv` was produced with FedEraser calibration epochs 2, recovery divisor 2, stride 1, backdoor fraction 0.5, 2 reference models and 5 seeds on a Colab T4 GPU.
  If your `federase_v2.py` does not list `--cal_ep` and `--rec_div` in `-h`, those two values were set in a Colab-edited copy of the script; commit that copy if you want the run to be exactly reproducible from the repository.
- Runtime: a few minutes per seed on a GPU; much longer on a CPU. Google Colab (T4 GPU) is the recommended place to run the full 5-seed experiment.

**Colab tip.** When you paste the script into a notebook cell, `argparse` fails on Colab's internal flags. Replace `a = ap.parse_args()` with an explicit list, for example:

```python
a = ap.parse_args(["--seeds", "5", "--rounds", "20", "--n_refs", "2", "--poison_frac", "0.5",
                   "--stride", "1", "--out", "run_new.csv"])
```

---

## Results

Headline numbers for **IID, 5 seeds, `run_cal2_rec2.csv`** (transcribed from the console output of that run; open the Results Explorer for the exact values and the per-seed points):

| Method | Clean test acc | Backdoor ASR (lower = more forgotten) | Triggered agreement with retrain | Time (s, Colab GPU) |
|---|---:|---:|---:|---:|
| Original FedAvg | 0.863 | 0.559 ± 0.020 | 0.507 | 5.4 |
| Full retraining (reference) | 0.853 | 0.066 ± 0.028 | — | 3.8 |
| Retrain, 2nd seed (noise floor) | 0.859 | 0.073 ± 0.030 | 0.966 | 3.6 |
| Fine-tuning | 0.859 | 0.267 ± 0.042 | 0.799 | 1.8 |
| Gradient ascent | 0.850 | 0.223 ± 0.021 | 0.843 | 1.9 |
| FedEraser-style (calibration epochs 2) | 0.863 | 0.083 ± 0.029 | 0.951 | 3.7 |

**Reading the table**
- The backdoor is real: the original model's ASR is about 0.56, against about 0.07 for a model retrained without Hospital A.
- Two honest retrains differ by about 0.01 in ASR, so that is the realistic best possible gap.
- Fine-tuning and gradient ascent are about twice as fast but leave a large part of the backdoor in place.
- The FedEraser-style method matches retraining on ASR, accuracy and triggered agreement, but at this setting (stride 1) it gives **no speedup** over retraining, however during live demo almost **all** the runs **did show** speedup with respect to full training
- A stride-2 run (`run_s2_c2.csv`) trades some speed for accuracy; compare the two in the Results Explorer.
- **Non-IID** is not reported as a conclusion: retraining itself was not reproducible across seeds there, so method comparisons are unreliable.

---

## Glossary

| Term | Meaning |
|---|---|
| **Seed** | The starting number for the random choices (data split, initial weights, batch order). Different seeds give slightly different models; averaging over seeds shows whether a result is reliable. |
| **Backdoor** | A planted trick: images with a small white patch are labelled as one class, so the model learns "patch → that class". It is used as a fingerprint of Hospital A's data. |
| **ASR** | Attack success rate: among non-target test images with the patch added, the fraction the model still classifies as the target. High = the model still carries Hospital A's influence. |
| **IID / Non-IID** | Whether hospitals hold similar data distributions (IID) or differently skewed ones (Non-IID). |
| **Prediction agreement** | Share of test images on which two models give the same label. |
| **JS divergence** | Jensen–Shannon divergence between two models' output probabilities, averaged over test images. 0 means identical outputs; the maximum is about 0.69. Unlike agreement, it also notices differences in confidence. |
| **Hospital A audit accuracy** | Accuracy on Hospital A's held-out records that were never trained on. |
| **Noise floor** | The difference between two honest retrains. A method cannot be expected to be closer to the reference than that. |
| **FedAvg** | Federated averaging: the server averages hospital updates weighted by dataset size. |

---

## Frontend features

| Page | What it does |
|---|---|
| **Overview** | Workflow summary and a table of what is live, visual-only, or CSV-based. |
| **1 · Federated Training** | Animated five-hospital network; live per-round accuracy and ASR, update sizes, and data per hospital. |
| **2 · Hospital Withdrawal** | Pick any hospital; it is marked withdrawn; shows its real aggregation weight and contribution size in Live mode. |
| **3 · Unlearning Engine** | Run full retraining, fine-tuning, gradient ascent, or the FedEraser-style method with progress and measured runtime. |
| **4 · Forgetting Verification** | Original vs unlearned vs retrained reference, from the live run or from the CSV mean ± std. |
| **Results Explorer** | Filter IID / Non-IID, compare methods, see every seed, trade-off plots, and a side-by-side view of two files. |
| **Methodology** | What is real, what is illustrated, and the limitations. |

Built-in honesty rules: the FedEraser-style method is labelled simplified; stacked configurations in a CSV trigger a warning instead of being averaged; missing columns are hidden, not filled; no metrics are produced in Visual simulation.
Withdrawing a hospital other than the backdoor-probe hospital leaves the backdoor in the model, and the app warns about it.

---

## Limitations

- The forgetting test uses **one backdoor probe**. It is empirical evidence, not a formal guarantee of deletion.
- The FedEraser-style method is a **simplified** implementation, not the canonical algorithm.
- The membership-inference attack was **near chance** for this model, so it is reported as a negative result and is not used as evidence.
- **Non-IID** results are noisy; retraining was not reproducible across seeds in that setting.
- At stride 1 the FedEraser-style method gives **no runtime saving**; the speed and forgetting trade-off has been explored only for strides 1 and 2.
- The unlearned model can score slightly higher on clean accuracy than the retrained reference because the calibration adds training.
- Live demo numbers are a single seed and are not equal to the CSV results.
- The reference model is itself one random retrain.

**Possible future work:** a stride and calibration sweep for a better speed/forgetting trade-off, a proper Non-IID stabilisation, a second dataset, and a proposed adaptive-removal method (FedErase-AU) compared under the same backdoor test.

---

## Troubleshooting

| Problem | Fix |
|---|---|
| Page is blank at first | The first live load imports PyTorch and can take up to a minute. Wait for the "Importing PyTorch…" message; use the latest `app.py`. Hard-refresh with Ctrl+F5. |
| `ModuleNotFoundError: medmnist` (or torch) | Install into the interpreter that runs Streamlit: `python -m pip install -r federase_frontend/requirements-live.txt`. |
| "Live execution is unavailable" banner | PyTorch missing, or `federase_v2.py` not found. Keep it one folder above `federase_frontend/`, or set the path in **Sidebar → Paths**. |
| `ModuleNotFoundError: core` | Start Streamlit from inside the `federase_frontend/` folder. |
| No CSVs listed | Keep CSVs in the repo root, next to `app.py`, or in a `results/` folder; or upload one on the Results pages. |
| Training is slow | Lower rounds/epochs on the Training page. A GPU is used automatically if available. |
| Dataset download fails | Check your internet connection, or use "Synthetic smoke-test" to try the workflow offline. |
| Port already in use | `python -m streamlit run app.py --server.port 8502` |
| Everything vanished after refresh | Streamlit session state lives in the browser tab. Retrain, and avoid refreshing during a demo. |

---

## Git hygiene

Compiled caches and a duplicate CSV were staged by mistake. Remove them and add a `.gitignore`:

```bash
git rm -r --cached __pycache__ federase_frontend/core/__pycache__
git rm --cached "federase_v2_results - Copy.csv"
# (also delete that duplicate file from disk if you do not need it)
# put the .gitignore from this repo in the root, then:
git add .gitignore
git commit -m "Add FedErase experiments, frontend and docs"
```

---

## References

- McMahan et al., *Communication-Efficient Learning of Deep Networks from Decentralized Data* (FedAvg), AISTATS 2017.
- Liu et al., *FedEraser: Enabling Efficient Client-Level Data Removal from Federated Learning Models*, IEEE IWQoS 2021.
- Yang et al., *MedMNIST v2 — A large-scale lightweight benchmark for 2D and 3D biomedical image classification*, Scientific Data 2023.
- Carlini et al., *Membership Inference Attacks From First Principles* (LiRA), IEEE S&P 2022.
- Gu et al., *BadNets: Identifying Vulnerabilities in the Machine Learning Model Supply Chain*, 2017 (backdoor trigger idea).
