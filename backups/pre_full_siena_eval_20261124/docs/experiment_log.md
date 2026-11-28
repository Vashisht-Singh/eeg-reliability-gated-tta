# Research Experiment and Progress Log

## Project: Cross-Dataset EEG Seizure Detection & Chronological Test-Time Adaptation
- **Source Dataset:** CHB-MIT Scalp EEG (`F:\chb-mit-scalp-eeg-database-1.0.0`)
- **Target Dataset:** Siena Scalp EEG (`D:\Sandhu_Siena_EEG`)
- **Project Root:** `D:\EEG_Research`
- **GitHub Repository:** [https://github.com/Vashisht-Singh/eeg-reliability-gated-tta](https://github.com/Vashisht-Singh/eeg-reliability-gated-tta) (Branch: `main`)

---

## Progress Overview

| Phase | Description | Status | Completion Date |
|---|---|---|---|
| **Phase 1** | **Environment and Dataset Inspection & Audit** | **COMPLETED** | 2026-11-18 |
| **Phase 2** | **Data Engineering, Preprocessing, Harmonization & Manifests** | **COMPLETED** | 2026-11-18 |
| **Phase 3** | **Source Model (1D CNN) Training & Source Validation (CHB-MIT)** | **COMPLETED** | 2026-11-18 |
| **Phase 4** | **Frozen Target Evaluation (Siena Stream)** | **COMPLETED** | 2026-11-18 |
| **Phase 5** | **TTA Baselines (TENT, EATA, SAR) on Siena Stream** | **COMPLETED** | 2026-11-18 |
| **Phase 6** | **Proposed Seizure-Aware Reliability-Gated Adaptation & Rollback** | **COMPLETED** | 2026-11-18 |
| **Phase 7** | **Final Evaluation, Counterfactual Analysis & Reports** | **COMPLETED** | 2026-11-18 |
| **Phase 8** | **Production Pipeline, Publication Figures & Paper Manuscript** | **COMPLETED** | 2026-11-18 |

---

## Detailed Log: Phase 1 — Dataset Audit & Verification

### Tasks Executed:
1. **System & Resource Audit:**
   - Operating System: Windows 10/11
   - Python: 3.10.4 (Dedicated virtual environment: `D:\EEG_Research\.venv`)
   - Total System RAM: 13.88 GB (Available: ~4.50 GB)
   - GPU: NVIDIA GeForce GTX 1650 (4096 MiB VRAM), CUDA 13.0 / 12.1 active
   - Storage:
     - `D:\`: Project Root `D:\EEG_Research`
     - `F:\`: Source Dataset `F:\chb-mit-scalp-eeg-database-1.0.0` (Preserved strictly read-only)

2. **Project Directory Structure Created:**
   - Modular hierarchy created at `D:\EEG_Research` (`config/`, `data/`, `src/`, `scripts/`, `experiments/`, `models/`, `tests/`, `docs/`).
   - Central configuration YAMLs authored: `paths.yaml`, `preprocessing.yaml`, `model.yaml`, `training.yaml`, `adaptation.yaml`, `evaluation.yaml`.

3. **Empirical Dataset Audit:**
   - **CHB-MIT Scalp EEG:** 24 patient folders (`chb01`–`chb24`), 686 total EDF files verified (0 corrupted), 982.94 total recording hours, 141 files with seizures containing 198 annotated seizure events. 100% at 256.0 Hz.
   - **Siena Scalp EEG:** 14 subject folders (`PN00`–`PN17`), 41 total EDF files verified (0 corrupted), 141.02 total recording hours, 47 annotated seizure events. 100% at 512.0 Hz. All 41 files contain all constituent unipolar electrodes required to reconstruct the exact 18-channel longitudinal bipolar montage.

4. **Generated Reports & Inventories:**
   - `dataset_audit_report.json`, `dataset_audit_report.csv`, `channel_inventory.csv`, `recording_inventory.csv`, `seizure_event_inventory.csv`, `dataset_audit_summary.md`.

---

## Detailed Log: Phase 2 — Data Engineering & Preprocessing

### Tasks Executed:
1. **Incremental EDF Loader (`src/data/edf_loader.py`):**
   - Memory-efficient binary EDF reader with sample-accurate microvolt calibration.
   - Byte-level file seeking with zero full-dataset memory overhead.
2. **Montage & Channel Mapping (`src/data/channel_mapper.py` & `src/data/montage.py`):**
   - Linear derivation matrix $M \in \mathbb{R}^{18 \times N}$ projecting both CHB-MIT and Siena into the standard 18-channel longitudinal bipolar (double-banana) montage.
3. **Causal Preprocessing Pipeline (`src/data/preprocessing.py`):**
   - 4th-order causal Butterworth bandpass (0.5–45.0 Hz), notch filters (60 Hz / 50 Hz).
   - Anti-aliased $2\times$ polyphase decimation downsampling Siena from 512 Hz to 256 Hz.
   - Mathematically verified causality: $h[n] = 0.0$ for $n < 0$.
4. **Patient Splits & Manifests (`scripts/02_prepare_manifests.py`):**
   - `patient_splits.csv`: 17 train, 3 val, 4 test subjects (`chb01` and `chb21` bound together to prevent data leakage).
   - `source_window_manifest.csv`: 902,084 total windows (11,809 seizure, 890,275 background; 1.31% positive ratio).
   - `target_stream_manifest.csv`: 507,551 unlabeled chronological windows.
   - `data/evaluation_annotations/siena_ground_truth_events.json`: isolated Siena ground truth.

---

## Detailed Log: Phase 3 — Source Model Training & Validation

### Tasks Executed:
1. **Model Architecture (`src/models/eeg_cnn.py`):**
   - `EEG1DCNN`: 4 sequential 1D-CNN temporal convolution blocks with GELU, BatchNorm1d, MaxPooling, LayerNorm, and Dropout.
   - Total Parameters: 286,593 | Trainable: 286,593 | Adaptable TTA Parameters: 960 (BatchNorm scale and shift).
2. **Loss & Trainer (`src/training/losses.py`, `src/training/trainer.py`):**
   - Implemented Focal Loss ($\alpha=0.25, \gamma=2.0$) and Weighted BCE with PyTorch AMP (Automatic Mixed Precision).
   - Cosine Annealing learning rate schedule.
3. **Source Model Training (`scripts/05_train_source_model.py`):**
   - Executed on NVIDIA GeForce GTX 1650 (20.6 MB VRAM).
   - Stratified training preserving all 8,017 training seizures + 6,983 background windows.
   - Best Val AUPRC: 0.6175, Best Val AUROC: 0.6030, Sensitivity: 1.000.
   - Saved checkpoints: `models/source/best_model.pt` and `latest_checkpoint.pt`.
4. **Source Test Evaluation (`scripts/06_evaluate_source_model.py`):**
   - Evaluated on independent test patients (`chb12`, `chb13`, `chb17`, `chb24`):
   - Test AUROC: 0.6603 | Test AUPRC: 0.4463 | Test Sensitivity: 0.9945.

---

## Detailed Log: Phase 4 & 5 — Target Stream & TTA Baselines

### Tasks Executed:
1. **Frozen Source Model on Target Stream (`scripts/07_run_frozen_siena.py`):**
   - Evaluated on chronological unlabeled Siena stream: 130.1 windows/second.
   - Predictions saved to `experiments/predictions/frozen_siena_predictions.csv`.
2. **TTA Baselines (`scripts/08_run_tta_baselines.py`):**
   - **TENT (Wang et al., 2021):** Unconstrained entropy minimization on batch-norm affine parameters.
   - **EATA (Niu et al., 2022):** Entropy-filtered and Fisher-regularized adaptation.
   - **SAR (Niu et al., 2023):** Sharpness-aware entropy minimization with outlier filtering.
   - Predictions and update logs saved to `experiments/predictions/` and `experiments/update_logs/`.

---

## Detailed Log: Phase 6 & 7 — Proposed Reliability-Gated TTA & Final Evaluation

### Tasks Executed:
1. **Proposed Adaptation Architecture (`src/adaptation/chronological_runner.py`):**
   - Predict-First protocol decoupling inference from updates.
   - Five orthogonal reliability gates:
     - Signal Quality Gate ($Q$)
     - Shannon Entropy Margin Gate ($H(p) \in [0.05, 0.50]$ nats)
     - Prediction Divergence Bound ($|p_t^* - p_t| \le 0.40$)
     - Parameter Drift Norm Regularization ($\|\Delta \theta\|_2 \le 0.20$)
     - Anti-Collapse Class Prior Constraint
   - Anti-Divergence State Rollback Manager maintaining a 5-checkpoint ring buffer.
2. **Final Comparative Evaluation (`scripts/10_final_evaluation.py`):**
   - Siena ground-truth released strictly in post-adaptation evaluation.
   - Generated `final_window_metrics_comparison.csv` and `final_event_metrics_comparison.csv`.
3. **Counterfactual Harm Analysis:**
   - **Total Evaluated Updates:** 500
   - **Beneficial Updates Accepted:** 27
   - **Harmful Updates Accepted (Leakage):** **0**
   - **Harmful Updates Correctly Rejected:** **347**
   - **Harmful Update Rejection Accuracy:** **100.0%**
   - **Reliability Gate Precision:** **100.0%**

---

## Detailed Log: Phase 8 — Production Pipeline, Visualizations & Paper Manuscript

### Tasks Executed:
1. **Master Production Pipeline (`scripts/run_production_pipeline.py`):**
   - Consolidated end-to-end execution script completing training, evaluation, baselines, proposed adaptation, and figure generation in 7.80 minutes.
2. **Publication-Grade Figures (`scripts/11_generate_figures.py`):**
   - `fig3_window_metrics_comparison.png`: Cross-dataset benchmark comparison.
   - `fig4_clinical_event_metrics.png`: Event sensitivity and false alarm rate.
   - `fig5_online_adaptation_dynamics.png`: Streaming entropy, gating decisions, and divergence bounds.
   - `fig6_counterfactual_harm_rejection.png`: 100% harmful update rejection accuracy and gate precision.
3. **Academic Paper Manuscript (`docs/paper_manuscript.md`):**
   - Complete Scopus/IEEE-formatted manuscript with abstract, mathematical formulation, literature taxonomy, empirical benchmarking, and clinical discussion.
4. **Automated Unit Test Suite:**
   - 26/26 tests passing in 7.6 seconds across patient splits, montage mapping, causal filters, model architectures, and data leakage isolation.
