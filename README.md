# Paderborn Bearing Fault Diagnosis

> **Inteligencia Computacional — Proyecto Final**  
> Johan Sebastián Cáceres Rodríguez · Joel Eduardo Reyes Barrios  
> Universidad Distrital Francisco José de Caldas · 2026

End-to-end pipeline for bearing fault diagnosis on the [Paderborn University Bearing DataCenter](https://mb.uni-paderborn.de/kat/forschung/kat-datacenter/bearing-datacenter) dataset. The project covers two approaches: learning from raw signals with 1D-CNNs, and handcrafted feature engineering with SOM-guided feature selection. Both are evaluated only under a strict **Leave-One-Bearing-Out (LOBO)** protocol, which measures how well a model generalizes to new physical bearings. Random window splits give inflated accuracy instead.

> 📄 **Main document: [Technical Report (English)](docs/technical_report.md)** · [PDF](docs/technical_report.pdf)
>
> The technical report contains the full methodology, all results, reproduction instructions and a list of corrections to the original course reports. The original reports (in Spanish) are kept in [`docs/archive/`](docs/archive/). This README is a summary.

---

## Table of Contents

- [Background](#background)
- [Dataset](#dataset)
- [Repository Structure](#repository-structure)
- [Methodology](#methodology)
  - [Deliverable 1 — Raw Signal (1D-CNN)](#deliverable-1--raw-signal-1d-cnn)
  - [Deliverable 2 — Feature Engineering + SOM](#deliverable-2--feature-engineering--som)
- [Results Summary](#results-summary)
- [Key Findings](#key-findings)
- [Setup](#setup)
- [Usage](#usage)
- [References](#references)

---

## Background

Most bearing fault diagnosis literature evaluates models with random window splits, which leak information between train and test when multiple windows from the same physical bearing appear on both sides. This project enforces **LOBO validation**: all windows from one bearing are held out entirely for test, forcing the model to generalize to an unseen physical instance.

The central research questions are:

1. **Representation:** Does working in the frequency domain (log-FFT) generalize better than raw time-domain signals?
2. **Label granularity:** Does separating by damage mechanism (EDM, drilling, fatigue) produce more robust classifiers than coarse IR/OR labeling?

---

## Dataset

**Paderborn University Bearing Data Center** — FAG 6203-2RSR bearings recorded at **900 and 1500 RPM**. Three synchronous channels sampled at **f_s = 64 kHz**:

| Channel | Description |
|---------|-------------|
| C1 | Motor phase current (phase 1) |
| C2 | Motor phase current (phase 2) |
| Vib | Radial vibration accelerometer |

The experiments pool the four operating conditions of the dataset. About 75% of the windows are at 1500 RPM and 25% at 900 RPM:

| File prefix | Speed | Torque | Radial force |
|-------------|-------|--------|--------------|
| `N15_M07_F10` | 1500 RPM | 0.7 Nm | 1000 N |
| `N15_M01_F10` | 1500 RPM | 0.1 Nm | 1000 N |
| `N15_M07_F04` | 1500 RPM | 0.7 Nm | 400 N |
| `N09_M07_F10` | 900 RPM | 0.7 Nm | 1000 N |

**Deliverable 1 bearings** (15 bearings, 3 classes: the healthy and real-damage bearings of Lessmeier et al. [1]):

| Class | Bearings |
|-------|----------|
| Healthy (H) | K001, K002, K003, K004, K005 |
| Inner Race (IR) | KI04, KI14, KI16, KI18, KI21 |
| Outer Race (OR) | KA04, KA15, KA16, KA22, KA30 |

Deliverable 2 uses a larger set (healthy, artificial and real damage) with five classes. See Section 2.2 of the [technical report](docs/technical_report.md#22-bearings-used) for the full mapping. Mixed-damage bearings (KB codes) are excluded because their labels are ambiguous.

> The dataset (about 20 GB) is not included in this repository. Download it from the official [Paderborn University Bearing DataCenter](https://mb.uni-paderborn.de/kat/forschung/kat-datacenter/bearing-datacenter) (a [Kaggle mirror](https://www.kaggle.com/datasets/dippatel03/paderborn-db) is also available) and place the `.mat` files under `data/raw/`. See [`data/README.md`](data/README.md) for the expected processed files.

---

## Repository Structure

```
paderborn-bearing-fault-diagnosis/
│
├── data/
│   ├── raw/                  # .mat files from Paderborn (not tracked by git)
│   ├── processed/            # Windowed tensors and feature matrices (not tracked by git)
│   └── README.md             # How to obtain and lay out the data
│
├── preprocessing/
│   ├── ventaneo_dataset.py   # Deliverable 1 — .mat files to 4096-sample windows
│   └── extractor_features.py # Deliverable 2 — .mat files to the 272-feature matrix
│
├── models/
│   ├── mcsa_cnn_fft.py       # Deliverable 1 — 1D-CNN on log-FFT spectra, LOBO evaluation
│   ├── mcsa_cnn_fft_3canales.py  # Deliverable 1 — sensor fusion + log-FFT (E6)
│   ├── cnn_lobo_7clases.py   # Deliverable 2 — 7 damage subtypes (E1)
│   ├── cnn_lobo_v6.py        # Deliverable 2 — 5 classes with EDM (E2)
│   ├── cnn_lobo_v9.py        # Deliverable 2 — 5 classes, Top-80 F-score (E3)
│   ├── cnn_lobo_v12.py       # Deliverable 2 — SOM-purity feature selection + CNN (best: 74.3%)
│   └── cnn_lobo_v13.py       # Deliverable 2 — SOM inter/intra-class distance selection + CNN
│
├── som/
│   └── som_paderborn_v3.py   # Deliverable 2 — 50×50 SOM visualization of the feature space (E4)
│
├── docs/
│   ├── technical_report.md   # Main document (English), also as technical_report.pdf
│   ├── figures/              # Figures used by the technical report
│   └── archive/              # Original course reports (Spanish, PDF)
│
├── requirements.txt
├── LICENSE
└── README.md
```

The preprocessing scripts read the `.mat` files from `data/raw/` (`PADERBORN_RAW_DIR` to change it). All scripts use `data/processed/` for the processed files (`PADERBORN_DATA_DIR` to change it).

---

## Methodology

### Windowing

All signals are segmented with a **sliding window**:

| | Window L | Duration | Overlap | Shaft revolutions (1500 / 900 RPM) |
|---|---|---|---|---|
| Deliverable 1 | 4096 samples | 64 ms | 50% and 25% | 1.6 / 0.96 |
| Deliverable 2 | 5120 samples | 80 ms | 25% | 2.0 / 1.2 |

```
stride S = L × (1 − overlap)
```

Each window inherits the label of its source bearing. Normalization (mean/std) is computed **only from training folds** and applied to test.

---

### Deliverable 1 — Raw Signal (1D-CNN)

Six experimental configurations evaluated the impact of signal representation and sensor fusion:

| Experiment | Input | Acc. Train | Acc. LOBO (mean over 15 bearings) |
|------------|-------|-----------|-----------|
| E1 — Raw signal (baseline) | current, time domain | — | ~16% |
| E2 — Log-FFT | C1 + C2, frequency | 91.9% | 45.6% |
| E3 — Log-FFT + dropout + class weights | C1 + C2, frequency | 97.9% | **51.7%** |
| E4 — Sensor fusion, no FFT | C1 + C2 + Vib, time | 100% | 49.2% |
| E5 — Log-FFT, 25% overlap | C1 + C2, frequency | 96.6% | 51.3% |
| E6 — Sensor fusion + Log-FFT | C1 + C2 + Vib, frequency | 100% | 49.0% |

**Architecture:** 3× Conv1D blocks (Conv → BN → ReLU → MaxPool) → Dense layers with Dropout → 3 classes. The log-magnitude FFT is computed inside the model, giving an input of shape `[B × C × 2049]`, with C = 2 (currents) or C = 3 (fusion). Trained with Adam (weight decay 1e-4), StepLR (step 20, γ = 0.5), 60 epochs, batch size 128 and balanced class weights.

**Classical baselines from Lessmeier et al. [1]:**

| Model | Features | Acc. LOBO |
|-------|----------|-----------|
| Decision Tree | Handcrafted time/freq | 47.1% |
| k-NN | Handcrafted time/freq | 55.6% |
| Random Forest | Handcrafted time/freq | 66.1% |
| **SVM** | **Handcrafted time/freq** | **68.5%** |

---

### Deliverable 2 — Feature Engineering + SOM

**Feature extraction** (`preprocessing/extractor_features.py`): 272 descriptors per window, 87 for each of the 3 channels plus 11 that relate the channels to each other:

| Block | Features |
|-------|----------|
| Temporal | Kurtosis, skewness, crest, shape and impulse factors, tail ratio, difference energy, zero-crossing rate |
| Spectral (log-FFT bands) | Energy in 32 log-spaced bands, normalized to total power |
| Spectral shape and fault frequencies | Spectral centroid, dispersion and entropy; energy at BPFO, BPFI, FTF and BSF with 4 harmonics (±3 Hz window) |
| Hilbert envelope | Envelope kurtosis, envelope spectral energy at BPFO/BPFI, AM modulation regularity |
| Wavelet Packet (WPD) | Relative energy of 16 terminal nodes, db4, level 4 |
| Inter-channel | Current–current and current–vibration correlations and ratios |

**Fault frequencies for FAG 6203-2RSR (N_b=8, d=6.75mm, D=28.5mm):**

| Speed | f_r | BPFO | BPFI |
|-------|-----|------|------|
| 1500 RPM | 25 Hz | 76.4 Hz | 123.6 Hz |
| 900 RPM | 15 Hz | 45.8 Hz | 74.2 Hz |

The features use the 1500 RPM values for all windows, which is a limitation for the 900 RPM recordings (Section 7 of the technical report).

**Iterative experiment progression:**

| Exp. | Classes | Feature selection | Acc. LOBO | Reason for change |
|------|---------|-------------------|-----------|-------------------|
| E1 | 7 subtypes | Top-50 F-score | 35.5% | Starting point |
| E2 | 5 (EDM unified) | Top-80 F-score | 60.4% | Same-mechanism IR/OR confusion in E1 |
| E3 | 5 (no EDM) | Top-80 F-score | 65.6% | EDM fold at 0% in E2 |
| E4 | — (SOM visualization) | Top-80 variance | 67.9%* | Feature space diagnosis |
| E5 | — (feature ranking) | SOM purity | — | Ranking used by E6 |
| **E6** | **5 (no EDM)** | **Top-30 SOM purity** | **74.3%** | **SOM purity hypothesis** |

*SOM assignment accuracy without LOBO restriction; not directly comparable.

The original reports for E1–E3 contain bearing-label inconsistencies, which are documented in Appendix A of the [technical report](docs/technical_report.md). E6 uses the corrected mapping.

**SOM configurations** (both SOMs are implemented from scratch in NumPy, with no external SOM library):

- *Visualization SOM (E4, `som/som_paderborn_v3.py`):* 50×50 grid, 500,000 iterations, trained on the Top-80 features ranked by variance (unsupervised) after robust scaling. Each neuron is labeled by the majority class of the samples it activates.
- *SOM purity selection (E6, `models/cnn_lobo_v12.py`):* one small 5×5 SOM per feature (20,000 iterations each). Each feature is scored by the mean class purity of its active neurons, and the Top-30 features are passed to the CNN.
- *Alternative, `models/cnn_lobo_v13.py`:* a single 25×25 SOM over all features. Each feature is ranked by its inter-/intra-class distance ratio in BMU space.

**SOM purity vs. F-score selection:** F-score (ANOVA) favors vibration features that are discriminative within bearings but do not generalize. SOM purity selects features with topologically separated class activations **regardless of bearing identity** — it favors current signal descriptors (`C2_tail_ratio`, `C1_tail_ratio`, `C2_diff_energy`) that are more stable across physical bearings.

---

## Results Summary

| Approach | Best config | Acc. LOBO | vs. SVM baseline |
|----------|------------|-----------|-----------------|
| 1D-CNN (raw/FFT) | Log-FFT + regularization | 51.7% | −16.8 pp |
| CNN on features (F-score) | Top-80, 5 classes | 65.6% | −2.9 pp |
| **CNN on features (SOM purity)** | **Top-30, 5 classes** | **74.3%** | **+5.8 pp** |

The rows use different bearing sets, class taxonomies and fold counts, and the SVM baseline comes from a different setup [1]. Treat these differences as indicative, not as a controlled comparison.

Per-bearing breakdown for the best model (E6, Top-30 SOM purity), one held-out bearing per class:

| Class (held-out bearing) | Acc. LOBO |
|-------|-----------|
| Healthy (K003) | 100.0% |
| IR (KI07) | 78.5% |
| OR-Wear (KA22) | 88.8% |
| OR-Drilled (KA09) | 67.1% |
| OR-Engraved (KA06) | 36.9% |

> **Caveat:** the SOM-purity ranking is computed once using the labels of all bearings, including the held-out ones. The 74.3% may therefore be optimistic. It is also an average over the 900 and 1500 RPM recordings. See Section 7 of the technical report.

---

## Key Findings

**1. LOBO exposes memorization.** A ~50 pp gap between train and test accuracy confirms that models memorize bearing-specific signatures rather than learning generalizable fault physics. Random window splits produce artificially optimistic metrics.

**2. Log-FFT is the most impactful single improvement.** Moving from the raw time-domain signal to the log-scale frequency representation raised LOBO accuracy by about 35 pp (16% → 51%).

**3. Sensor fusion does not resolve fault-type confusion.** Adding vibration improves healthy-state detection but does not help discriminate IR from OR damage. The bottleneck is representation, not channel count.

**4. Damage mechanism dominates damage location.** An IR bearing and an OR bearing damaged with the same artificial tool (electric engraving) are confused with each other in 65–84% of their windows. The signature of the mechanism outweighs the BPFI/BPFO localization information. Subtypes represented by a single bearing (for example EDM: KA01, KI01) cannot be evaluated fairly under LOBO.

**5. Unsupervised feature selection (SOM purity) outperforms supervised selection (ANOVA F-score).** 30 SOM-purity features achieve 74.3%, against 65.6% with 80 F-score features, using the same class taxonomy. Current-signal descriptors that ANOVA ignores are the most topologically stable across physical bearings. This result is subject to the caveat above.

---

## Setup

```bash
# Clone the repository
git clone https://github.com/JCaceres-R/paderborn-bearing-fault-diagnosis.git
cd paderborn-bearing-fault-diagnosis

# Install dependencies
pip install -r requirements.txt
```

**Main dependencies:**
- Python ≥ 3.9
- PyTorch (a CUDA GPU is used automatically if available)
- NumPy, SciPy, pandas
- PyWavelets
- scikit-learn
- matplotlib, seaborn
- tqdm

The SOMs are implemented directly in NumPy, so no SOM library is required.

---

## Usage

Place the `.mat` files in `data/raw/` and run the scripts from the repository root. See [`data/README.md`](data/README.md) for file sizes and options.

```bash
# 1. Preprocessing: windows for Deliverable 1 and feature matrix for Deliverable 2
python preprocessing/ventaneo_dataset.py
python preprocessing/extractor_features.py

# 2. Experiments
# Deliverable 1 — 1D-CNN on log-FFT spectra (needs X_ventanas_4096.npy / Y_ventanas_4096.npy)
python models/mcsa_cnn_fft.py

# Deliverable 2 — F-score selection: 7 subtypes (E1), with EDM (E2), without an EDM class (E3)
python models/cnn_lobo_7clases.py
python models/cnn_lobo_v6.py
python models/cnn_lobo_v9.py

# Deliverable 2 — SOM visualization of the feature space (E4)
python som/som_paderborn_v3.py

# Deliverable 2 — SOM-purity feature selection + CNN under LOBO (E6, best result)
python models/cnn_lobo_v12.py

# Deliverable 2 — alternative: SOM inter/intra-class distance selection + CNN
python models/cnn_lobo_v13.py
```

Each script prints per-fold metrics and saves its figures (confusion matrices, convergence curves, SOM maps) as `.png` files in the working directory.

---

## References

1. Lessmeier, C. et al. (2016). *Condition Monitoring of Bearing Damage in Electromechanical Drive Systems by Using Motor Current Signals of Electric Motors: A Benchmark Data Set for Data-Driven Classification.* PHM Society European Conference, Vol. 3.
2. Kohonen, T. (1990). *The Self-Organizing Map.* Proceedings of the IEEE, 78(9), 1464–1480.
3. Ince, T. et al. (2016). *Real-time motor fault detection by 1-D convolutional neural networks.* IEEE Transactions on Industrial Electronics, 63(11), 7067–7075.
4. Hoang, D.T. & Kang, H.J. (2019). *A survey on Deep Learning based bearing fault diagnosis.* Neurocomputing, 335, 327–335.

---

## License

MIT © 2026 Johan Sebastián Cáceres Rodríguez, Joel Eduardo Reyes Barrios