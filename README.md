<img width="1672" height="941" alt="QViT-Exo banner" src="https://github.com/user-attachments/assets/b9361900-b92b-442e-adc7-86f29b07a3b5" />




# QViT-Exo: Uncertainty-Aware Exoplanet Transit Classification with Quantum Attention and Conformal Prediction

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.21867287.svg)](https://doi.org/10.5281/zenodo.21867287)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.11](https://img.shields.io/badge/Python-3.11-blue)](https://python.org)
[![Tests](https://img.shields.io/badge/Tests-303-brightgreen)](tests/)
![PyTorch](https://img.shields.io/badge/PyTorch-ViT--B%2F16-EE4C2C)
![PennyLane](https://img.shields.io/badge/PennyLane-QONN-6C3FB5)

> A Vision Transformer with a quantum attention residual that flags exoplanet transit candidates, says how confident it is with a conformal-prediction guarantee, and shows which part of the light curve it looked at.

This repository accompanies the paper:

> **Uncertainty-Aware Exoplanet Transit Classification with Quantum Attention and Conformal Prediction**
> Shyan Paul, *Rathinam College of Arts and Science*

**Author:** [Shyan Paul](https://github.com/Shy4n7), ML researcher and quantum computing enthusiast. Passionate about applying quantum machine learning to high-impact astronomical problems. This work combines Vision Transformers, quantum orthogonal neural networks, and conformal prediction to solve one of the most challenging bottlenecks in exoplanet discovery: false-positive vetting at scale.

## Key results

Kepler DR25 KOI catalog, numbers from the paper ([`paper/main.tex`](paper/main.tex)).

> **Which split:** the paper calls this the held-out test set, but every evaluation script here reads the **validation** split (`data/splits/val.csv`), and the classical row matches [`results/threshold_results.csv`](results/threshold_results.csv) at threshold 0.4. Treat these as validation results. An evaluation on `data/splits/test.csv` is still to be done.

| Model | Recall | Precision | F1 | Uncertainty |
|---|---|---|---|---|
| Classical ViT head | 87.1% | 52.6% | 65.6% | None |
| **QONN attention (this work)** | **91.2%** | 51.4% | **65.7%** | AQCP |

| Calibration (alpha = 0.10) | ECE | Coverage | Abstention | FPR reduction |
|---|---|---|---|---|
| Classical + AQCP | 0.018 | 91.0% | 60.3% | 68.0% |
| QONN + AQCP | 0.046 | 88.3% | 54.3% | 56.0% |

- The quantum head trades a little precision for higher recall, which is the metric that matters for vetting: a missed planet is lost, a false alarm is caught later.
- F1 is almost the same for both heads, so the recall gain comes from a different operating point more than from a clearly better model.
- AQCP brings coverage close to the 90% target (91.0% and 88.3%). The lower false-positive rate comes with abstaining on more than half of the candidates.
- Honest caveat: on PR-AUC and ECE the classical head is slightly ahead (0.6044 vs 0.5950, 0.0313 vs 0.0490 in [`results/comparison/metrics_comparison.csv`](results/comparison/metrics_comparison.csv)). Precision is still well below published baselines such as ExoMiner++.

---

## Overview

About 50% of TESS transit candidates are false positives. Existing state-of-the-art
classifiers (ExoMiner++) achieve high recall but provide neither interpretability
nor calibrated uncertainty. **QViT-Exo** solves both simultaneously:

| Contribution | What it does |
|---|---|
| **QONN attention** | Quantum Orthogonal Neural Network residual in ViT-B/16 attention blocks. Stable training (no barren plateaus). Recall +4.1% over classical head. |
| **AQCP uncertainty** | Adaptive Quantum Conformal Prediction with shot noise simulation. Finite-sample coverage guarantee: P(y ∈ C(x)) ≥ 1−α. Reduces false-positive rate by 56% while abstaining on 54.3% of candidates. |
| **Attention analysis** | 1D attention profile extracted and compared (Quantum vs. classical, Mann-Whitney p<0.001; entropy H_Q=4.24 vs. H_C=5.27). |

## Architecture

```mermaid
graph LR
    A[Space Telescopes\nKepler and TESS] -->|Raw starlight data| B[Data Cleaning]
    B -->|Processed images| C[AI Model]

    subgraph AI Model
        C --> D[Vision Transformer\nReads star images]
        C --> E[Quantum Attention\nSpots subtle patterns]
        D --> F[Combine and Decide]
        E --> F
    end

    F --> G[Planet or False Alarm?]
    F --> H[How confident is the AI?]
```

### How it works, in plain English

| Step | What happens |
|---|---|
| **1. Collect Data** | NASA telescopes watch stars and record tiny dips in brightness when a planet passes in front |
| **2. Clean the Data** | Noise and outliers are removed, and the signal is aligned and standardised |
| **3. Convert to Images** | The light curve is turned into two visual images so the AI can "see" the pattern |
| **4. AI Analysis** | A Vision Transformer (the same tech behind image recognition) scans the images |
| **5. Quantum Boost** | A quantum computing layer sharpens the AI's attention to catch signals classical models miss |
| **6. Make a Decision** | The model says: *Planet* or *False Alarm*, with a confidence score attached |
| **7. Double-Check** | A mathematical guarantee (Conformal Prediction) ensures the confidence score is trustworthy |

---

## Requirements

- Python 3.11+
- PyTorch 2.2+ and torchvision
- PennyLane 0.39+
- lightkurve 2.4+, astropy, pyvo
- timm 1.0+, pyts 0.13+, scikit-learn

Install all dependencies:

```bash
pip install -r requirements.txt
```

---

## Quickstart

### 1. Download Kepler data

```bash
python scripts/build_dataset.py \
    --catalog-output data/koi_catalog.csv \
    --processed-dir data/processed \
    --cache-dir data/kepler_cache
```

### 2. Train the classical ViT baseline

```bash
python scripts/train_vit.py \
    --train-csv data/splits/train.csv \
    --val-csv   data/splits/val.csv \
    --data-dir  data/processed
# Checkpoint: models/vit/best_model.pt
```

### 3. Train the quantum ViT

```bash
python scripts/train_quantum_vit.py \
    --train-csv    data/splits/train.csv \
    --val-csv      data/splits/val.csv \
    --data-dir     data/processed \
    --quantum-mode qonn_attn
# Checkpoint: models/quantum_vit/best_model.pt
```

### 4. Uncertainty quantification (AQCP)

```bash
python scripts/run_uq.py \
    --checkpoint  models/quantum_vit/best_model.pt \
    --model-type  quantum \
    --val-csv     data/splits/val.csv \
    --data-dir    data/processed
# Outputs: figures/calibration_curve.png, figures/abstention_curve.png
#           results/uq/uq_report.txt
```

### 5. Interpretability analysis

```bash
python scripts/run_interpretability.py \
    --quantum-checkpoint   models/quantum_vit/best_model.pt \
    --classical-checkpoint models/vit/best_model.pt \
    --val-csv  data/splits/val.csv \
    --data-dir data/processed
# Outputs: figures/attention_lightcurve_3x3.png
#           figures/attention_comparison_3x3.png
#           results/interpretability/stats_report.txt
```

---

## Repository Structure

```
.
├── configs/
│   ├── vit_config.yaml           # Classical ViT hyperparameters
│   ├── quantum_vit_config.yaml   # Quantum ViT + n_qubits, n_layers
│   ├── uq_config.yaml            # AQCP: alpha, n_shots, lambda
│   └── data_config.yaml          # Dataset paths and splits
│
├── src/
│   ├── data/
│   │   ├── download.py           # Kepler LC download + FITS cache
│   │   ├── catalog.py            # Kepler KOI DR25 catalog + splits
│   │   ├── tess_download.py      # TESS LC download (multi-sector stitch)
│   │   ├── tess_catalog.py       # TESS TOI catalog + cross-match
│   │   ├── preprocess.py         # Detrend, normalise, sigma-clip, phase-fold
│   │   ├── imaging.py            # Recurrence Plot + GADF generation
│   │   ├── auxiliary.py          # Odd/even depth, secondary eclipse, centroid
│   │   └── dataset.py            # PyTorch Dataset (image.npy + features.npy)
│   │
│   ├── models/
│   │   ├── baseline_cnn.py       # Shallue & Vanderburg 2018 1D CNN
│   │   ├── vit_model.py          # ExoplanetViT (ViT-B/16 + AuxMLP)
│   │   └── quantum_vit.py        # ExoplanetQuantumViT (QONN / VQC modes)
│   │
│   ├── training/
│   │   ├── trainer.py            # BaseTrainer
│   │   ├── vit_trainer.py        # ViTTrainer + 5-fold CV
│   │   └── metrics.py            # Recall, precision, F1, AUC
│   │
│   ├── uq/
│   │   ├── conformal.py          # AQCP: shot noise, AdaptiveNonconformityScorer,
│   │   │                         #       ConformalPredictor, CalibrationResult
│   │   └── calibration.py        # ECE, coverage_across_alphas, abstention_curve
│   │
│   └── interpretability/
│       └── attention_analysis.py # attention_to_lightcurve_profile,
│                                 # ingress_egress_indicator,
│                                 # correlate_with_transit,
│                                 # compare_quantum_classical_attention
│
├── scripts/
│   ├── build_dataset.py          # End-to-end data download + preprocessing
│   ├── train_vit.py              # Classical ViT training
│   ├── train_quantum_vit.py      # Quantum ViT training
│   ├── visualize_attention.py    # Attention map visualisation
│   ├── run_uq.py                 # AQCP calibration + figures
│   ├── run_interpretability.py   # Attention-to-lightcurve analysis
│   ├── run_tess_search.py        # TESS TOI screening (future work)
│   └── run_tess_hunt.py          # Search of new TESS stars
│
├── tess_hunt/                    # Transit search and false-positive vetting on TESS
│
├── tests/                        # 303 pytest tests
│   ├── test_catalog.py
│   ├── test_preprocess.py
│   ├── test_imaging.py
│   ├── test_auxiliary.py
│   ├── test_dataset.py
│   ├── test_baseline_cnn.py
│   ├── test_metrics.py
│   ├── test_quantum_vit.py       # 23 tests
│   ├── test_conformal.py         # 18 tests
│   ├── test_attention_analysis.py # 16 tests
│   ├── test_tess_pipeline.py     # 34 tests
│   └── test_tess_hunt.py
│
└── paper/
    ├── main.tex                  # Full paper (NeurIPS ML4PS / IEEE QW format)
    └── references.bib            # BibTeX bibliography
```

---

## Results

### Precision-Recall Trade-off

![PR Curve](results/01_pr_curve.png)

### Threshold Tuning: Recall / Precision / F1

![Threshold Tuning](results/02_threshold_tuning.png)

### Calibration Curve (classical ViT, ECE = 0.0313)

![Calibration Curve](results/03_calibration_curve.png)

### Abstention Analysis

![Abstention Analysis](results/04_abstention_analysis.png)

### Classical vs Quantum Comparison

**PR Curve, Classical ViT (AUC-PR=0.6044) vs Quantum ViT (AUC-PR=0.5950)**

![PR Comparison](results/comparison/01_pr_curve_comparison.png)

**Calibration, Classical ViT (ECE=0.0313) vs Quantum ViT (ECE=0.0490)**

![Calibration Comparison](results/comparison/02_calibration_comparison.png)

### Where the model looks

Attention mapped back onto the light curve, and quantum vs classical attention side by side (from `scripts/run_interpretability.py`):

![Attention on light curves](figures/attention_lightcurve_3x3.png)

![Quantum vs classical attention](figures/attention_comparison_3x3.png)

**Known issue:** the paper reports no correlation between attention and transit ingress or egress. That test could not have found one. At 14 attention steps, the ingress/egress mask it compares against is empty. It needs a wider mask and real transit times before drawing a conclusion.

---

## TESS search

[`tess_hunt/`](TESS_HUNT.md) searches TESS light curves for new transit signals with Box Least Squares and runs each one through false-positive checks. The first run covered 90 stars and found **no planet candidates**: every signal failed at least one check. The trained QViT-Exo model was not used in that run. See the [run report](results/TESS_HUNT_RUN_2026-12-21.md).

---

## Reproducing Paper Results

All results in the paper are produced by the scripts above on the Kepler DR25 KOI catalog (7,585 samples, 70/15/15 train/val/test split, stratified). The data download is fully automated via `lightkurve` and the NASA Exoplanet Archive TAP service.

**Expected runtimes on single GPU (NVIDIA RTX 3090 or equivalent):**
- Dataset build & preprocessing: about 4 to 8 hours (network-limited)
- Classical ViT training: about 1.5 hours
- Quantum ViT training: about 3 to 6 hours (PennyLane classical simulation with 4-qubit circuits)
- UQ + interpretability analysis: about 30 minutes

Run the test suite (303 tests, one of which downloads the KOI catalog from the NASA archive):

```bash
pytest tests/ --cov=src
```

---

## Design Rationale

**Dual-channel RP + GADF input:** Recurrence plots capture long-range temporal periodicity (transit timing structure); GADF captures local angular correlations (depth and duration shape). Together, they provide complementary information that single-representation baselines miss.

**QONN residual attention:** Quantum Orthogonal Neural Network layers avoid barren plateaus by design (orthogonal structure preserves gradient norms). Applied as a residual refinement to the frozen classical ViT, with 4-qubit circuits and 2 layers of BasicEntanglerLayers.

**AQCP for calibrated uncertainty:** Softmax probabilities are not calibrated in practice. AQCP provides *mathematically valid* finite-sample coverage guarantees, a property no existing exoplanet vetting system provides. The adaptive nonconformity score explicitly models quantum shot noise.

**Dual-task loss:** Auxiliary regression on transit parameters (period, depth, duration) prevents shortcut learning by forcing the model to reason about physical transit geometry.

---

## What I learned

- Two models with nearly the same F1 can look very different at one threshold, so precision-recall curves say more than a single recall figure.
- Conformal prediction gives a coverage target you can check, but the abstention rate has to be reported next to it.
- A null result needs a sanity check on the test itself. A correlation of exactly 0.0000 was a sign that the mask was empty.
- Most periodic dips in TESS data are variable stars or noise, so vetting matters as much as detection.

## License

[MIT](LICENSE)

Data: Kepler and TESS data are publicly available from the
[NASA Exoplanet Archive](https://exoplanetarchive.ipac.caltech.edu/) and
[MAST](https://mast.stsci.edu/) under their respective open-data policies.
