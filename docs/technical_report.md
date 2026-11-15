# Bearing Fault Diagnosis under Leave-One-Bearing-Out Validation on the Paderborn Dataset

**Technical Report: consolidated English edition**

Johan Sebastián Cáceres Rodríguez · Joel Eduardo Reyes Barrios
Computational Intelligence (*Inteligencia Computacional*), Final Project
Universidad Distrital Francisco José de Caldas, 2026

> **About this document.** This is the main reference document of the project. It consolidates and supersedes the three original reports, which were written in Spanish: the project proposal (March 2026), Deliverable 1 (April 2026) and Deliverable 2 (June 2026). The originals are kept unchanged in [`archive/`](archive/). While preparing this edition, the results were checked against the code in this repository and against the figures in the original reports. Every correction made relative to the originals is listed in [Appendix A](#appendix-a--errata-relative-to-the-original-reports). The numerical results are reported exactly as obtained. No experiment was re-run for this edition.

---

## Abstract

This project studies how well neural networks diagnose rolling-bearing faults on bearings they have never seen during training. The data are the Paderborn University Bearing DataCenter recordings at 1500 rpm, which contain two motor phase currents and one vibration channel sampled at 64 kHz. Every experiment is evaluated with a strict **Leave-One-Bearing-Out (LOBO)** protocol: all windows of a physical bearing are held out together. This prevents the optimistic estimates produced by random window splits.

The work has two parts.

- **Part I (signal-based)** trains a 1D-CNN on windowed signals. It shows that the log-magnitude FFT is the most effective input representation: mean LOBO accuracy rises from ≈16 % on raw time-domain signals to 51.7 %. Adding the vibration channel does not help to separate inner-race (IR) from outer-race (OR) damage.
- **Part II (feature-based)** extracts 272 handcrafted descriptors per window and studies the feature space with Self-Organizing Maps (SOM). Features are then ranked by **SOM purity**, which is computed from unsupervised SOMs and uses the labels only to score them. A CNN fed with the Top-30 SOM-purity features reaches **74.3 % mean LOBO accuracy** over five held-out bearings and five classes. This is the best result of the project.

The main lesson is that models tend to learn the identity of each physical bearing rather than the physics of the fault. Features computed from the motor current are more stable across bearings than vibration features. Section 7 discusses the limitations, in particular that the feature selection used labels from the test bearings.

---

## 1. Introduction

### 1.1 Motivation

Most bearing-diagnosis methods rely on vibration signals from dedicated accelerometers. These sensors add acquisition, calibration and wiring costs, which limits their industrial adoption. A cheaper alternative is **Motor Current Signature (MCS)** analysis: the stator currents can be measured through the frequency inverters already installed in the plant.

MCS-based diagnosis is difficult. The mechanical damage reaches the stator only indirectly, modulated by the torque and attenuated by the kinematic chain. The result is a very low-amplitude perturbation on top of a dominant supply-frequency carrier (50 Hz here), together with inverter switching harmonics and process noise.

A second difficulty is methodological. Much of the literature evaluates models with random window splits. When windows from the same physical bearing appear in both the training and the test set, the reported accuracy measures memorization of that bearing, not generalization to new ones.

### 1.2 Research questions

1. **Representation.** How well does a neural network classify bearing faults on bearings not seen during training, and how does this depend on the representation of the input signal (raw time domain, log-FFT spectrum, handcrafted features)?
2. **Label granularity.** Should faults be grouped by location (IR / OR) or separated by damage mechanism (EDM, electric engraving, drilling, real fatigue damage)? Does finer granularity add diagnostic information, or does it fragment the data and destabilize training?

### 1.3 Working hypotheses (from the proposal)

- **H1.** Bearing-wise partitioning yields much lower accuracy than random window partitioning, which exposes the overfitting that conventional splits hide.
- **H2.** Representations based on physically motivated features generalize better than raw signals when there are few bearings per class.
- **H3.** A fine-grained label scheme improves interpretability but reduces training stability and overall accuracy.

### 1.4 Scope relative to the proposal

The proposal planned a multilayer perceptron (MLP) for the feature-based representation, and data augmentation by synthetic interpolation. In the experiments reported here, the feature vectors were classified with a 1D-CNN, and synthetic augmentation was not used. Time–frequency images were mentioned in the proposal as a possible representation but were not evaluated.

---

## 2. Dataset

### 2.1 Operating condition and signals

All experiments use the Paderborn University Bearing DataCenter [1] under a single operating condition: **1500 rpm, 0.7 Nm load torque and 1000 N radial force** (file prefix `N15_M07_F10`). The bearings are of type 6203. Three synchronous channels are used, all sampled at $f_s = 64$ kHz:

| Channel | Description |
|---------|-------------|
| C1 | Motor phase current (phase 1) |
| C2 | Motor phase current (phase 2) |
| Vib | Housing vibration (accelerometer) |

Bearings with combined IR+OR damage (codes `KB…`) are excluded, because their labels are ambiguous.

### 2.2 Bearings used

**Part I (signal-based CNN).** Fifteen bearings in three classes. These are the healthy and **real-damage** bearings of the benchmark by Lessmeier et al. [1]:

| Class | Bearings |
|-------|----------|
| Healthy | K001, K002, K003, K004, K005 |
| Inner race (IR) | KI04, KI14, KI16, KI18, KI21 |
| Outer race (OR) | KA04, KA15, KA16, KA22, KA30 |

**Part II (feature-based).** The final experiment (E6) uses the five-class mapping below, taken from `models/cnn_lobo_v12.py`. The damage origin of each bearing follows the dataset documentation [1].

| Class (E6) | Bearings | Damage origin |
|------------|----------|---------------|
| Healthy | K001–K006 | — |
| OR – engraved | KA03, KA05, KA06 | artificial, electric engraver |
| OR – drilled | KA07, KA08, KA09 | artificial, drilling |
| OR – wear | KA04, KA15, KA16, KA22, KA30 | real (accelerated life test) |
| IR | KI03, KI05, KI07, KI08 (artificial, electric engraver); KI04, KI14, KI16, KI17, KI18, KI21 (real) | mixed |
| *Excluded (EDM)* | KA01, KI01 | artificial, electrical discharge machining |

The windowed Part II dataset contains **148,125 windows**.

### 2.3 Bearing characteristic frequencies

For the 6203 bearing ($N_b = 8$ rolling elements, ball diameter $d = 6.75$ mm, pitch diameter $D = 28.5$ mm) at a shaft frequency $f_r = 25$ Hz:

$$\text{BPFO} = \frac{N_b}{2} f_r \left(1 - \frac{d}{D}\right) \approx 76.4\ \text{Hz}, \qquad \text{BPFI} = \frac{N_b}{2} f_r \left(1 + \frac{d}{D}\right) \approx 123.6\ \text{Hz}$$

These frequencies are used directly to build the fault-frequency features of Part II.

### 2.4 Structural constraints of the dataset

Two properties of the dataset shape the experimental design. Both are fixed by the dataset; they are not choices made by the authors:

- **Subtypes with very few bearings.** EDM damage has only one bearing per race (KA01, KI01). Under LOBO, holding out a bearing whose subtype has no other representative means the model has never seen that subtype during training. The task is then structurally impossible to solve fairly.
- **High variability between bearings.** Bearings of the same class differ in damage geometry, extent and history. This is the main obstacle to cross-bearing generalization.

---

## 3. Common methodology

### 3.1 Windowing

Each continuous record is split with a sliding window of $L = 4096$ samples, which is 64 ms at 64 kHz. At 1500 rpm one shaft revolution takes 40 ms, so each window covers about **1.6 revolutions**. The stride is

$$S = L\,(1 - \text{overlap}),$$

so a 25 % overlap gives $S = 3072$ samples. Overlaps of 50 % and 25 % were tested in Part I; Part II uses 25 %. Each window inherits the label of its source bearing.

### 3.2 Leave-One-Bearing-Out (LOBO) validation

In each fold, all windows of one physical bearing are reserved for testing, and the model is trained on the windows of all other bearings in the experiment.

- **Part I:** 15 folds, one per bearing, so every bearing is tested once.
- **Part II:** a fixed subset of 5–9 bearings is held out, one per fold (listed for each experiment). The remaining bearings are used for training in every fold.

### 3.3 Normalization

All normalization statistics are fitted on the training bearings of each fold only, then applied to the held-out bearing:

- Part I uses per-channel z-score.
- Part II uses `RobustScaler`.

### 3.4 Metrics

Two accuracies appear in this report and must not be confused:

- **Mean LOBO accuracy:** the accuracy on each held-out bearing, averaged over folds. This is the headline metric printed by the scripts.
- **Pooled accuracy:** the accuracy computed from the confusion matrix accumulated over all folds. It weights each bearing by its number of windows.

The per-class indicators also include precision, recall (sensitivity) and the false-positive rate, $\text{FPR} = FP/(FP+TN)$.

---

## 4. Part I — Signal-based 1D-CNN (Deliverable 1)

### 4.1 Exploratory analysis

**Representation.** In the time domain, the raw current windows of the three classes look very similar. After a log-magnitude FFT, the spectral signatures become more distinguishable. This motivated the use of the log-FFT spectrum as the main representation.

**Correlation between channels.** For each window, every channel was represented by its 2049 log-FFT coefficients (`rfft` of 4096 samples), and the Pearson correlation between pairs of channels was computed.

![Inter-channel Pearson correlation by class (log-FFT domain). Panels: C1 vs C2, C1 vs Vib, C2 vs Vib. Labels in the figure are in Spanish: Sano = Healthy, Daño Interno = Inner race, Daño Externo = Outer race.](figures/p1_channel_correlation_violins.png)

![Mean 3×3 inter-channel correlation matrices per class (n = 500 windows per class, log-FFT domain).](figures/p1_channel_correlation_matrices.png)

| Channel pair | Healthy | Inner race | Outer race |
|--------------|:-------:|:----------:|:----------:|
| Current 1 vs Current 2 | 0.628 | 0.619 | 0.610 |
| Current 1 vs Vibration | 0.145 | 0.251 | 0.256 |
| Current 2 vs Vibration | 0.091 | 0.242 | 0.243 |

*Median Pearson correlation between channel pairs per class (log-FFT domain).*

- **Current 1 – Current 2.** The correlation stays at $r \approx 0.62$ whatever the bearing condition, so the relation between the two phases carries no discriminative information. Since $r < 0.95$, about 38 % of their variance is not shared, which still justifies using both channels.
- **Current – Vibration.** For healthy bearings the correlation is almost zero (0.145 and 0.091). Under damage it rises by a factor of 1.7–2.7, to $r \approx 0.25$. A physical explanation: periodic mechanical impacts cause torque oscillations, which appear as modulations in the stator current. This couples two domains that are independent during normal operation.
- **No IR/OR separation.** The current–vibration correlation separates healthy from damaged bearings, but not IR from OR: the medians differ by less than 0.005. Discriminating the fault type therefore depends on finer spectral patterns, in particular at BPFI and BPFO.

### 4.2 Architecture and training

This is the final configuration, as implemented in [`models/mcsa_cnn_fft.py`](../models/mcsa_cnn_fft.py):

- **Input:** windows of shape $[B \times C \times 4096]$. Inside the model, a log-magnitude `rfft` turns them into $[B \times C \times 2049]$. $C = 2$ for current-only experiments (C1 + C2) and $C = 3$ for sensor fusion (C1 + C2 + Vib).
- **Three convolutional blocks** (Conv1D → BatchNorm → ReLU → MaxPool(4)): 32 filters with kernel 16, then 64 filters with kernel 8, then 128 filters with kernel 4.
- **Dense layers:** 256 units (Dropout 0.5) → 128 units (Dropout 0.3) → 3 output classes.

| Hyperparameter | Value |
|----------------|-------|
| Optimizer | Adam, lr = 1e-3, weight decay = 1e-4 |
| LR schedule | StepLR, step = 20 epochs, γ = 0.5 |
| Epochs / batch size | 60 / 128 |
| Loss | Cross-entropy with balanced class weights |
| Normalization | Per channel, statistics from the training bearings only |

### 4.3 Experimental progression

The pipeline was built incrementally. Each step corrected or extended the previous one.

| Exp. | Configuration | Input | Train acc. | Mean LOBO acc. | Pooled acc. |
|------|---------------|-------|:---------:|:--------------:|:-----------:|
| E1 | Simple CNN on raw signal (10 epochs, no regularization) | current, time domain | — | ≈16 % | — |
| E2 | Log-FFT, 60 epochs, 50 % overlap | current, frequency domain | 91.9 % | 45.6 % | 40.8 % |
| E3 | Log-FFT + dropout + class weights + scheduler, 50 % overlap | current, frequency domain | 97.9 % | **51.7 %** | 51.7 % |
| E4 | Sensor fusion, no FFT | current + vibration, time domain | 100.0 % | 49.2 % | 49.3 % |
| E5 | As E3, 25 % overlap | current, frequency domain | 96.6 % | 51.3 % | 51.3 % |
| E6 | Sensor fusion + log-FFT, 25 % overlap | current + vibration, frequency domain | 100.0 % | 49.0 % | 49.0 % |

**Reference baselines** reported by Lessmeier et al. [1] with handcrafted time/frequency features:

| Model | Train acc. | Test acc. |
|-------|:---------:|:---------:|
| Decision tree | 100.0 % | 47.1 % |
| k-NN | 79.1 % | 55.6 % |
| Random forest | 100.0 % | 66.1 % |
| SVM | 88.3 % | 68.5 % |

These baselines come from a different experimental setup, so they are a reference point, not a like-for-like comparison.

### 4.4 Results of the best configuration (E3)

![E3: comparison with the classical baselines (top) and LOBO accuracy per held-out bearing (bottom). Green ≥ SVM baseline, orange < SVM, red < chance (33.3 %).](figures/p1_e3_per_bearing.png)

![E3: confusion matrix accumulated over the 15 LOBO folds. Rows are true classes, columns predicted classes (Sano = Healthy, Daño Interno = IR, Daño Externo = OR).](figures/p1_e3_confusion.png)

- **Overall:** 97.9 % train accuracy against 51.7 % LOBO accuracy, which is strong overfitting.
- **Per class:** most healthy windows are classified correctly, but IR and OR are heavily confused, with more than 40,000 windows crossing between the two fault classes.
- **Per bearing:** K001 (healthy), KI16 and KI18 (IR) exceed 97 %. K002, KI04 and KI21 get 0 %, and KA15 gets 1 %.

### 4.5 Per-class indicators

Pooled over the 15 LOBO folds. *Acc.* and *Err.* are global values shared by the three classes.

| Exp. | Acc. | Err. | Class | Precision | Recall | FPR |
|------|:----:|:----:|-------|:---------:|:------:|:---:|
| E2 | 0.408 | 0.592 | Healthy | 0.737 | 0.618 | 0.110 |
| | | | IR | 0.359 | 0.436 | 0.389 |
| | | | OR | 0.180 | 0.170 | 0.389 |
| E3 | **0.517** | **0.483** | Healthy | 0.785 | 0.574 | 0.079 |
| | | | IR | 0.457 | 0.549 | 0.326 |
| | | | OR | **0.402** | **0.429** | **0.320** |
| E4 | 0.493 | 0.508 | Healthy | 0.796 | **0.808** | 0.103 |
| | | | IR | 0.429 | 0.397 | **0.264** |
| | | | OR | 0.257 | 0.272 | 0.394 |
| E5 | 0.513 | 0.487 | Healthy | **0.871** | 0.576 | **0.043** |
| | | | IR | 0.443 | **0.560** | 0.352 |
| | | | OR | 0.374 | 0.402 | 0.337 |
| E6 | 0.490 | 0.510 | Healthy | 0.842 | 0.798 | 0.075 |
| | | | IR | 0.402 | 0.376 | 0.280 |
| | | | OR | 0.265 | 0.296 | 0.410 |

- **E3** (regularization) gives the most consistent improvement and the lowest global error.
- **E4** (fusion without FFT) has the highest healthy recall, but OR recall drops to 0.272.
- **E5** (25 % overlap) gives the highest healthy precision (0.871) and the lowest healthy FPR (0.043).
- **E6** (fusion with log-FFT) has the highest OR false-positive rate (0.410) and the lowest IR recall (0.376).

![E6 (sensor fusion + log-FFT): LOBO accuracy per held-out bearing.](figures/p1_e6_per_bearing.png)

### 4.6 Findings of Part I

1. **Memorization rather than learning.** A gap of about 50 percentage points between train and LOBO accuracy shows that the CNN memorizes bearing-specific signatures instead of the physics of the fault.
2. **Atypical bearings.** K002, KI04 and KI21 fail in every configuration. Their spectra apparently contain components that are not represented in the other training bearings.
3. **Representation matters most.** The log-FFT is the largest single improvement, taking mean LOBO accuracy from ≈16 % to ≈51 %. Regularization (dropout, class weights, scheduler) adds about 6 points more (45.6 % → 51.7 %).
4. **Sensor fusion does not fix IR/OR confusion.** Vibration improves healthy-state detection but does not separate the fault types. The bottleneck is the representation, not the number of channels.
5. **Overlap.** Reducing the overlap to 25 % does not change the global result (51.3 % against 51.7 %), although some IR bearings improve (KI14 reaches 91 %, KI18 95 %).
6. **Fusion with log-FFT is a step back.** E6 drops 2.3 points relative to E5. The vibration spectrum contains bearing- and mounting-specific resonances that the network memorizes and that do not transfer to new bearings.

---

## 5. Part II — Feature engineering and SOM (Deliverable 2)

### 5.1 Feature extraction

Each window is described by **272 features**. They are computed on each of the three channels and grouped in five blocks:

| Block | Features |
|-------|----------|
| Temporal | RMS, kurtosis, crest factor, shape factor, skewness, tail and difference-energy descriptors |
| Spectral (log bands) | Energy in 32 logarithmically spaced bands from 0 Hz to Nyquist, normalized to the total power |
| Fault frequencies | Energy in ±5 Hz windows around BPFO, BPFI and their first two harmonics; BPFI/BPFO ratio; harmonic ratios; normalized spectral centroid |
| Hilbert envelope | Envelope kurtosis, envelope spectral energy at BPFO and BPFI, regularity of the amplitude modulation |
| Wavelet packets | Relative energy of the $2^4 = 16$ terminal nodes of a level-4 `db4` decomposition |

### 5.2 Classifier

The feature vector is treated as a one-channel "signal" of length $K$ (the number of selected features), $x \in \mathbb{R}^{1 \times K}$, and classified with a 1D-CNN. All configurations use balanced class weights and a `RobustScaler` fitted on the training bearings only.

| | E1–E3 (as reported) | E6 (as in `models/cnn_lobo_v12.py`) |
|---|---|---|
| Conv blocks | 64 (k = 7) → 128 (k = 5) → 256 (k = 3), BN + ReLU, MaxPool(2) after the first two | 64 (k = 5) → 128 (k = 3) → 256 (k = 3), BN + ReLU, MaxPool(2) after the first two |
| Pooling | Global average pooling | Global average pooling |
| Dense layers | 256 → 128 (Dropout 0.4) → 64 (Dropout 0.24) → C | 256 → 128 (Dropout 0.4) → C |
| Optimizer | AdamW, lr = 1e-3, wd = 1e-4 | AdamW, lr = 1e-3, wd = 1e-4 |
| Schedule / epochs | Cosine annealing, 50 epochs | Cosine annealing (η_min = 1e-5), 60 epochs |
| Batch size | 256 | 256 |

### 5.3 E1 — Seven damage-subtype classes

**Motivation.** The starting hypothesis was that separating damage mechanisms (EDM, drilling, fatigue) would give more cohesive classes than the three classes of Part I. It would also be more informative for maintenance.

**Configuration.** Seven classes: Healthy, IR-EDM, IR-Fatigue, IR-Drilling, OR-EDM, OR-Fatigue and OR-Drilling. Features: Top-50 by ANOVA F-score. There were nine LOBO folds; the held-out bearings, as labeled in that run, were K001, K003, K004 (Healthy), KI03 ("IR-EDM"), KI14 (IR-Fatigue), KI04 ("IR-Drilling"), KA03 ("OR-EDM"), KA15 (OR-Fatigue) and KA04 ("OR-Drilling"). The labels in quotes do not match the dataset documentation (see Appendix A).

![E1: LOBO accuracy per held-out bearing (7 classes). The dotted red line is chance level (14.3 %).](figures/p2_e1_per_bearing.png)

![E1: accumulated confusion matrix (7 classes, 9 folds).](figures/p2_e1_confusion.png)

**Results.** The reported mean LOBO accuracy is 35.5 %; the per-bearing values in the figure average 34.2 %. The key observation comes from the confusion matrix:

- The held-out bearing of the "IR-EDM" class was classified as "OR-EDM" in 65 % of its windows.
- The held-out bearing of the "OR-EDM" class was classified as "IR-EDM" in 84 % of its windows.
- OR-Fatigue acts as a "garbage class": it absorbs errors from the classes with less training support.

The two bearings that are confused with each other, KI03 and KA03, both carry **electric-engraver** damage according to the dataset documentation. The finding is therefore best stated as follows: *a model under LOBO learns the damage-induction mechanism better than the damage location*. For artificial damage made with the same tool, the mechanism signature dominates the localization information (BPFI against BPFO).

### 5.4 E2 — Five classes, EDM as a single class

**Configuration.** Five classes: Healthy, IR, EDM (IR and OR together), OR-Wear and OR-Drilling. Features: Top-80 by F-score. Five folds: K003 (Healthy), KI01 (IR), KA09 ("EDM"), KA22 (OR-Wear) and KA07 (OR-Drilling).

**Results.** Mean LOBO accuracy **60.4 %**. Per bearing: K003 99.9 %, KI01 63.5 %, KA09 0.0 %, KA22 58.9 %, KA07 79.7 %. The 0 % on KA09 was originally attributed to the variability inside the EDM class. However, KA09 is a **drilled** bearing according to the dataset documentation and the final code, so a prediction other than "EDM" may well have been physically correct. This fold is mislabeled and is not evidence about EDM.

### 5.5 E3 — Five classes, without EDM

**Configuration.** Five classes: Healthy, IR, OR-Engraved, OR-Wear and OR-Drilling. Features: Top-80 by F-score.

**Results.** The report gives a mean LOBO accuracy of **65.6 %**, with held-out bearings K003, KI01, KA05, KA04 and KA07, and states that KA05 (OR-Engraved) reaches only 19.7 %. The figure shipped with the report shows a different run instead: mean 65.2 %, with KA06 (OR-Engraved) at 0.0 %, K003 at 92.9 %, KA07 at 58.8 %, KA04 at 96.0 % and KI01 at 78.2 %. In both cases the OR-Engraved bearing is the weakest. Two further notes: KI01 is an EDM bearing evaluated as "IR", and KA04 (real damage) appears as "OR-Drilling" in the original text.

### 5.6 E4 — SOM as a visualization tool

**Motivation.** Two factors limit LOBO accuracy: the variability between bearings, and classes with too few bearings. To understand the first, a SOM was used as an exploratory tool, not as a classifier.

**Configuration** ([`som/som_paderborn_v3.py`](../som/som_paderborn_v3.py)):

- 50×50 neurons, 500,000 iterations.
- Trained on the Top-80 features ranked by variance (unsupervised), after robust scaling.
- Each neuron is labeled with the majority class of the samples it activates.
- This stage is **not** restricted by LOBO: it uses all available data.

![E4: SOM hit map (50×50, Top-80 features, 500,000 iterations), colored by the dominant class of each neuron.](figures/p2_e4_som_hitmap.png)

**Results.** Assignment accuracy is 67.9 % with a macro-F1 of 0.662. This figure is not comparable with LOBO results. On the map, healthy windows occupy separate regions and IR and OR-Wear are partly separated, but no class has a strictly exclusive region. This agrees with the errors of the previous experiments. The main value of E4 was to raise the question of which individual features produce the highest topological purity, which led to E5.

### 5.7 E5 — Feature ranking by SOM purity

**Motivation.** Analysis of E1–E3 showed that the features with the highest supervised F-score were dominated by vibration. They encode the identity of the bearing as much as the fault condition. The aim was a criterion that favors features that are **stable across bearings**, rather than merely discriminative on the training set.

**Method** (implemented in [`models/cnn_lobo_v12.py`](../models/cnn_lobo_v12.py)):

1. For each of the 272 features, train a small 5×5 SOM on that feature alone (20,000 iterations, on a fixed subsample of 10,000 windows). Training is unsupervised.
2. Map the windows onto the SOM and compute the **purity** of each active neuron, i.e. the fraction of its windows that belong to the majority class. The labels are used only at this scoring step.
3. Rank the features by mean purity and keep the Top-30.

![E5: the 30 features with the highest mean SOM purity.](figures/p2_e5_purity_ranking.png)

**Results.** The highest-purity features are `C2_tail_ratio` (0.627), `C1_tail_ratio` (0.590) and `C2_diff_energy` (0.546). The F-score ranking was dominated by vibration features; the SOM-purity ranking instead favors **motor-current descriptors**. This supports the hypothesis that the electrical information is more stable across bearings than the mechanical information.

### 5.8 E6 (final) — CNN on the Top-30 SOM-purity features

**Configuration.** The same five-class taxonomy as E3 (Healthy, OR-Engraved, OR-Drilling, OR-Wear, IR), with the class mapping of Section 2.2. EDM bearings (KA01, KI01) are excluded. Held-out bearings: K003 (Healthy), KA06 (OR-Engraved), KA09 (OR-Drilling), KA22 (OR-Wear) and KI07 (IR). The CNN receives the 30-feature vector.

![E6: LOBO accuracy per held-out bearing. Mean 74.3 %.](figures/p2_e6_per_bearing.png)

![E6: accumulated LOBO confusion matrix (5 folds). Rows are true classes (Sano = Healthy, OR-Grabado = OR-Engraved, OR-Taladro = OR-Drilled, OR-Desgaste = OR-Wear).](figures/p2_e6_confusion.png)

| Held-out bearing | Class | LOBO accuracy |
|------------------|-------|:-------------:|
| K003 | Healthy | 100.0 % |
| KI07 | IR | 78.5 % |
| KA22 | OR-Wear | 88.8 % |
| KA09 | OR-Drilled | 67.1 % |
| KA06 | OR-Engraved | 36.9 % |
| **Mean** | | **74.3 %** |

The pooled accuracy computed from the confusion matrix is also 74.3 %. OR-Engraved remains the hardest class. It is mostly confused with OR-Drilled (3,225 windows), which fits the mechanical similarity of the two artificial mechanisms and the small number of engraved bearings.

### 5.9 Summary of Part II

| Exp. | Classes | Feature selection | Mean LOBO acc. | Reason for the next change |
|------|---------|-------------------|:--------------:|----------------------------|
| E1 | 7 subtypes | Top-50 F-score | 35.5 % | Same-mechanism IR/OR confusion |
| E2 | 5 (EDM merged) | Top-80 F-score | 60.4 % | "EDM" fold at 0 % (mislabeled, see 5.4) |
| E3 | 5 (no EDM) | Top-80 F-score | 65.6 % | Need to understand the feature space |
| E4 | — (visualization) | Top-80 variance | 67.9 %\* | Motivates feature-wise purity |
| E5 | — (ranking) | SOM purity | — | Ranking used by E6 |
| **E6** | **5 (no EDM)** | **Top-30 SOM purity** | **74.3 %** | — |

\* SOM assignment accuracy without LOBO; not comparable with the other rows.

The experiments use different held-out bearings, so their accuracies are not strictly comparable. The fairest comparison is E3 against E6, which share the class taxonomy. Even that comparison is affected by the different folds and by the label issues of E3 (Appendix A).

---

## 6. Discussion

### 6.1 Overall comparison

| Approach | Best configuration | Mean LOBO acc. |
|----------|--------------------|:--------------:|
| 1D-CNN on signals (Part I, 3 classes, 15 folds) | Log-FFT + regularization (E3) | 51.7 % |
| CNN on features, F-score selection (Part II, 5 classes) | Top-80, no EDM (E3) | 65.6 % |
| CNN on features, SOM-purity selection (Part II, 5 classes) | Top-30 (E6) | **74.3 %** |

Parts I and II use different bearings, class taxonomies and numbers of folds. Their numbers indicate a trend; they are not a controlled comparison.

### 6.2 Answers to the research questions

**RQ1, representation.** Representation is the dominant factor. Within Part I, moving from the raw signal to the log-FFT gave the largest gain. Physically motivated features (Part II) gave clearly higher LOBO accuracy than end-to-end learning on spectra. This supports **H2**, with the caveat above about different setups.

**RQ2, label granularity.** Fine-grained labels (seven subtypes) gave the lowest accuracy (35.5 %). Subtypes with one or two bearings cannot be evaluated fairly under LOBO. This supports **H3**: finer labels can be interpreted better but are statistically fragile with this dataset. The confusion between IR and OR bearings damaged with the same artificial tool shows that the *mechanism* signature dominates the *location* signature.

**H1, LOBO against random splits.** The gap of about 50 points between train and LOBO accuracy (Part I) is consistent with H1. However, a random-window-split experiment was not run, so H1 was not tested directly.

### 6.3 The bearing-identity problem

The experiments confirm the observation of Lessmeier et al. [1]: under LOBO, global spectral characteristics encode the identity of the bearing more than its fault condition. This appears in three ways:

- IR/OR confusion between bearings with the same artificial damage mechanism.
- Large differences in accuracy between bearings of the same class (for example K002 and KI04 at 0 % in Part I, while other bearings of their classes exceed 90 %).
- The failure of vibration-rich inputs to generalize (Part I E6, and the F-score selections of Part II).

### 6.4 Why unsupervised selection helps

The SOM-purity ranking favors motor-current descriptors (`tail_ratio`, `diff_energy`), which the supervised F-score ranking almost ignored. A plausible explanation is that the vibration signal captures resonances specific to each mounting. The current signal is weaker, but it is filtered by the electromechanical chain and appears to be more stable from one bearing to another.

---

## 7. Limitations and threats to validity

- **The feature selection uses labels from the test bearings.** In E5/E6, the SOM-purity ranking is computed once, on windows from all bearings, *including those held out in the LOBO folds*. The global `RobustScaler` applied before the ranking is also fitted on all data. The per-fold training of the CNN is clean, but the choice of the 30 features has seen test labels, so 74.3 % may be optimistic. A rigorous evaluation would recompute the ranking inside each fold, from the training bearings only. The E4 SOM also uses all data, but it is only used for visualization. The original reports do not say whether the F-score rankings of E1–E3 were computed per fold.
- **Inconsistent label mappings in E1–E3.** Several bearings were assigned subtypes that disagree with the dataset documentation and with the final code (Appendix A). The interpretation of E1–E3 has been revised accordingly in this edition, but those experiments were not re-run.
- **Few bearings per class and few folds.** Part II evaluates 5–9 held-out bearings, one per class. A single difficult bearing can move the mean by several points, and no confidence interval is available.
- **Single operating condition.** All results are for 1500 rpm / 0.7 Nm / 1000 N. Generalization to other loads and speeds was not studied.
- **Comparison with the literature.** The baselines of Lessmeier et al. use a different setup. The comparisons with them (for example "E6 exceeds the SVM baseline of 68.5 %") are indicative only.
- **Figures in Spanish.** The figures are the original script outputs, with Spanish labels. The captions translate the key terms.

---

## 8. Reproducibility

### 8.1 Code map

| Experiment | Script in this repository | Notes |
|------------|---------------------------|-------|
| Part I, E2–E6 | [`models/mcsa_cnn_fft.py`](../models/mcsa_cnn_fft.py) | Final version of the log-FFT CNN. The default configuration uses the current channels. E1 (raw signal), E4 (fusion without FFT) and E6 (3-channel fusion) were earlier variants and are not included as separate scripts. |
| Part II, E4 | [`som/som_paderborn_v3.py`](../som/som_paderborn_v3.py) | 50×50 visualization SOM |
| Part II, E5 + E6 | [`models/cnn_lobo_v12.py`](../models/cnn_lobo_v12.py) | SOM-purity ranking followed by the LOBO CNN (best result) |
| Not reported | [`models/cnn_lobo_v13.py`](../models/cnn_lobo_v13.py) | Alternative ranking by inter/intra-class distance on a 25×25 SOM; not part of the deliverables |
| Part II, E1–E3 | — | Not included |
| Windowing, feature extraction | — | Not included yet. The scripts expect the `.npy` files described in [`data/README.md`](../data/README.md). |

### 8.2 Running the code

1. Download the dataset from the official Paderborn University Bearing DataCenter and place the `.mat` files in `data/raw/`.
2. Generate the windowed tensors and the feature matrices in `data/processed/` (see [`data/README.md`](../data/README.md)).
3. Install the dependencies with `pip install -r requirements.txt`.
4. Run the scripts from the repository root, for example `python models/cnn_lobo_v12.py`. To read the data from another folder, set the `PADERBORN_DATA_DIR` environment variable.

All scripts use the random seed 42 and use a CUDA GPU automatically when one is available. GPU non-determinism means small run-to-run differences are expected.

---

## 9. Conclusions

1. **LOBO is essential.** Train accuracy close to 100 % against LOBO accuracy of about 50 % (Part I) shows that window-level splits would hide severe memorization of each bearing.
2. **The log-FFT is the most effective change for raw-signal CNNs** (≈16 % → ≈51 % mean LOBO accuracy). Sensor fusion with vibration helps detect healthy bearings but not separate IR from OR.
3. **The damage mechanism dominates the damage location.** IR and OR bearings damaged with the same artificial tool are confused with each other under LOBO. Subtypes represented by a single bearing cannot be evaluated fairly.
4. **SOM-purity feature selection works better than supervised F-score selection.** Thirty features ranked by SOM purity give 74.3 % mean LOBO accuracy, against 65.6 % for 80 F-score features with the same taxonomy. The ranking favors motor-current descriptors. This result is subject to the leakage caveat of Section 7.
5. **Healthy-bearing detection is the most robust task.** It reaches 100 % in E6 and above 90 % in most configurations, although some healthy bearings fail in individual runs (K002 in Part I, K004 at 49 % in Part II E1).

**Future work:** compute the feature ranking inside each LOBO fold; evaluate every bearing in Part II (full LOBO instead of a fixed subset); extend the study to the other operating conditions; and publish the windowing and feature-extraction code.

---

## Appendix A — Errata relative to the original reports

This edition corrects the following points of the original Spanish reports (archived in [`archive/`](archive/)). "D1" is Deliverable 1 and "D2" is Deliverable 2.

**Deliverable 1**

| # | Original | Correction | Evidence |
|---|----------|------------|----------|
| 1 | §2.2 lists the bearings K001–K005, KA01/03/05/06/07 and KI01/03/05/07/08 | The experiments used K001–K005, KA04/15/16/22/30 and KI04/14/16/18/21 | Bearing list in `mcsa_cnn_fft.py`; per-bearing figures and text of D1 |
| 2 | Table 3, E2: train 97.9 %, LOBO ≈40 % | Train 91.9 %, mean LOBO 45.6 % (pooled 40.8 %) | D1 Figure 3; confusion matrix of D1 Figure 4 |
| 3 | Table 3, E6 row empty ("—") | Train 100.0 %, LOBO 49.0 % | D1 §6.6 and Figure 14 |
| 4 | Conclusions describe E6 as "pending" | E6 was completed (49.0 %) | D1 §6.6 |
| 5 | Table 10 (global comparison) has a broken layout | Rebuilt from Tables 5–9 (Section 4.5 here) | D1 Tables 5–9 |
| 6 | "Base architecture with three channels in all experiments", input $[B \times 3 \times 2049]$ | Current-only experiments use C1 + C2 ($C = 2$); fusion uses $C = 3$ | `mcsa_cnn_fft.py`; D1 §6.6 ("current signals only") |
| 7 | "Figura ??" references and an unresolved citation `[lessmeier2016]` | Fixed | — |

**Deliverable 2**

| # | Original | Correction | Evidence |
|---|----------|------------|----------|
| 8 | Table 1 assigns damage subtypes such as "IR-Drilling: KI04, KI07", "OR-Drilling: KA04" and "OR-Fatigue: KA03, KA06" | Mapping by damage origin as in Section 2.2 (for example, KA04 is real damage, KA03/KA06 are electric engraver, and there are no IR drilled bearings) | Final code `cnn_lobo_v12.py`; dataset documentation [1] |
| 9 | "148,125 windows from 28 bearings" | Table 1 lists 26 bearings; the final code maps 29 (including KA09, KI08, KI17). The per-subtype window counts of Table 1 are not reproduced here because they follow the incorrect grouping | D2 Table 1; `cnn_lobo_v12.py` |
| 10 | E1 folds: IR-EDM = KI01, OR-EDM = KA02 | The run held out KI03 and KA03 as "EDM". Both are electric-engraver bearings. KA02 is not used by any script in the repository | D2 Figure 1 (fold labels) |
| 11 | E1 mean 35.5 % | The per-bearing values in the figure average 34.2 % | D2 Figure 1 |
| 12 | E1 conclusion: "EDM is not separable between IR and OR" | The confused bearings (KI03, KA03) are electric-engraver bearings. Restated as "the same artificial mechanism is not separable between IR and OR" | Items 8 and 10 |
| 13 | E2: the 0 % on the EDM fold is attributed to EDM variability | The held-out "EDM" bearing was KA09, which is a drilled bearing; the fold is mislabeled | D2 Figure 3 legend; `cnn_lobo_v12.py` |
| 14 | E3 text: KA05 at 19.7 %, mean 65.6 % | The figure shows a different run: KA06 at 0.0 %, mean 65.2 %. Both are reported here | D2 Figure 4 |
| 15 | Figure 6 described as part of the 50×50 SOM analysis | Figure 6 comes from a 25×25 SOM, so it is a different map from the 50×50 hit map | Title of D2 Figure 6 |
| 16 | E5: "univariate SOM" without size; Figure 7 titled "(50×50)" | The code trains one 5×5 SOM per feature (20,000 iterations, 10,000-window subsample) | `cnn_lobo_v12.py` |
| 17 | Table 2: one architecture for all experiments (50 epochs, kernels 7/5/3, two dense layers) | E6 uses kernels 5/3/3, one hidden dense layer (128, dropout 0.4) and 60 epochs; both are documented in Section 5.2 | `cnn_lobo_v12.py` |
| 18 | Conclusion: "Healthy exceeds 90 % in all experiments" | K004 reached 49.0 % in E1 | D2 Figure 1 |
| 19 | Progression table skips E5 | E5 (the ranking step) added | — |

**Repository README (before this edition):** the Part I bearing list (same as item 1), the E2 numbers, the optimizer of Part I (Adam with weight decay, not AdamW) and the input channels were corrected to match this report.

---

## References

1. C. Lessmeier, J. K. Kimotho, D. Zimmer and W. Sextro, "Condition Monitoring of Bearing Damage in Electromechanical Drive Systems by Using Motor Current Signals of Electric Motors: A Benchmark Data Set for Data-Driven Classification," *Proc. European Conference of the Prognostics and Health Management Society*, Bilbao, Spain, 2016.
2. T. Kohonen, "The Self-Organizing Map," *Proceedings of the IEEE*, vol. 78, no. 9, pp. 1464–1480, 1990.
3. Y. LeCun, L. Bottou, Y. Bengio and P. Haffner, "Gradient-Based Learning Applied to Document Recognition," *Proceedings of the IEEE*, vol. 86, no. 11, pp. 2278–2324, 1998.
4. T. Ince, S. Kiranyaz, L. Eren, M. Askar and M. Gabbouj, "Real-Time Motor Fault Detection by 1-D Convolutional Neural Networks," *IEEE Transactions on Industrial Electronics*, vol. 63, no. 11, pp. 7067–7075, 2016.
5. D. T. Hoang and H. J. Kang, "A Survey on Deep Learning Based Bearing Fault Diagnosis," *Neurocomputing*, vol. 335, pp. 327–335, 2019.
