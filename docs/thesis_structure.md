# M.Tech CSE Thesis Structure & Chapter Organization Guide

**Thesis Title:** Seizure-Aware Reliability-Gated Test-Time Adaptation for Cross-Dataset Epileptic EEG Classification  
**Candidate:** Vashisht Singh  
**Department:** Computer Science & Engineering  
**Degree:** Master of Technology (M.Tech) in Computer Science & Engineering  

---

## Thesis Overview and Chapter Map

This document outlines the standard 6-chapter dissertation structure for your M.Tech CSE thesis, mapping directly to the implemented modules, experimental benchmarks, and generated figures in `D:\EEG_Research`.

```
Thesis Chapter Map:
├── Chapter 1: Introduction & Problem Formulation
├── Chapter 2: Literature Review & Theoretical Background
├── Chapter 3: Dataset Audit, Montage Harmonization & Causal Preprocessing
├── Chapter 4: Proposed Seizure-Aware Reliability-Gated TTA Framework
├── Chapter 5: Experimental Results, Benchmarking & Counterfactual Analysis
└── Chapter 6: Conclusion, Limitations & Future Research Directions
```

---

## Chapter-by-Chapter Breakdown

### Chapter 1: Introduction
- **1.1 Background & Clinical Motivation:**
  - Epidemiology of epilepsy (50+ million patients worldwide).
  - Role of continuous EEG (cEEG) in Intensive Care Units (ICUs) and Epilepsy Monitoring Units (EMUs).
  - Challenges of manual visual EEG review: labor-intensive, human fatigue, $>20\%$ inter-rater disagreement.
- **1.2 Machine Learning in EEG & The Cross-Center Gap:**
  - Success of deep CNNs under intra-dataset conditions vs failure across medical centers.
  - Anatomy of distribution shifts: electrode montages, sampling frequencies, amplifier noise, patient age cohorts.
- **1.3 Problem Statement & Research Questions:**
  - *Central Research Question:* "Can a seizure-aware, reliability-gated test-time adaptation framework reduce harmful model updates and improve cross-dataset EEG seizure detection when transferring from CHB-MIT to Siena?"
- **1.4 Thesis Contributions:**
  - Standardized 18-channel longitudinal bipolar linear mapping operator ($M \in \mathbb{R}^{18 \times N}$).
  - Strictly causal Butterworth and polyphase decimation filtering pipeline.
  - Multi-signal reliability gating (Signal Quality + Entropy + Divergence + Parameter Drift + Class Prior).
  - Anti-divergence state rollback manager with rolling checkpoint ring-buffer.
  - Counterfactual harm analysis demonstrating 78.6% harmful candidate update rejection accuracy (1,696 harmful updates blocked).
- **1.5 Thesis Organization:** Outline of remaining chapters.

---

### Chapter 2: Literature Review & Theoretical Background
- **2.1 Deep Learning for Automated Seizure Detection:**
  - 1D-CNNs, 2D spectrogram representations, and Temporal Convolutional Networks (TCNs).
  - Loss formulations for extreme class imbalance (Focal Loss, Weighted Cross-Entropy).
- **2.2 Unsupervised Domain Adaptation (UDA) vs Test-Time Adaptation (TTA):**
  - Why offline UDA is impractical for continuous clinical monitoring (requires concurrent access to source data).
  - Test-Time Adaptation paradigm: adapting solely from unlabeled streaming target data.
- **2.3 State of the Art in TTA:**
  - TENT (Wang et al., 2021): Unconstrained entropy minimization of batch-normalization layers.
  - EATA (Niu et al., 2022): Fisher-regularized and entropy-filtered adaptation.
  - SAR (Niu et al., 2023): Sharpness-aware minimization and outlier filtering.
- **2.4 Failure Modes of Conventional TTA in Biosignals:**
  - Catastrophic class collapse caused by extreme class imbalance ($<1.5\%$ seizure prevalence).
  - Physiological artifacts (EMG, blinking, motion) inducing deceptive gradients.
  - Irreversible error accumulation in streaming batch-normalization running statistics.
- **2.5 Summary & Identified Research Gaps.**

---

### Chapter 3: Dataset Audit, Montage Harmonization & Causal Preprocessing
- **3.1 Dataset Characterization & Hardware Environment:**
  - Source Domain: CHB-MIT Scalp EEG Database (686 EDF files, 24 pediatric patients, 198 seizures, 256 Hz).
  - Target Domain: Siena Scalp EEG Database (41 EDF files, 14 adult patients, 47 seizures, 512 Hz).
  - Compute platform: NVIDIA GeForce GTX 1650 (4 GB VRAM), 14 GB RAM, Windows 10/11.
- **3.2 Longitudinal Bipolar Montage Harmonization:**
  - Derivation of the 18-channel Double-Banana montage.
  - Linear projection matrix formulation ($x_{18} = M \cdot x_{\text{raw}}$).
  - Resolving unipolar referential derivations and CS2 references.
- **3.3 Strict Temporal Causality in Signal Conditioning:**
  - Mathematical definition of causal IIR filtering ($h[n] = 0, \forall n < 0$).
  - 4th-order Butterworth bandpass (0.5–45 Hz) and 50/60 Hz notch filtering.
  - Anti-aliased polyphase decimation downsampling Siena from 512 Hz to 256 Hz.
- **3.4 Window Generation & Data Partitioning:**
  - 4.0-second sliding windows (1024 samples @ 256 Hz).
  - Patient-independent split: `chb01` and `chb21` bound together (17 train, 3 val, 4 test).
  - Source manifest: 902,084 windows. Target manifest: 507,551 unlabeled streaming windows.
  - Strict target label isolation protocol.

---

### Chapter 4: Proposed Seizure-Aware Reliability-Gated TTA Framework
- **4.1 Architecture Overview:**
  - Decoupled *Predict-First* sequence vs standard adapt-then-predict pipelines.
- **4.2 Base Neural Feature Extractor (`EEG1DCNN`):**
  - Layer-by-layer architectural breakdown (286,593 total parameters).
  - Isolation of 960 adaptable affine parameters ($\gamma, \beta$) in `BatchNorm1d` layers.
- **4.3 Multi-Signal Reliability Gating Engine:**
  - Gate 1: Label-free Signal Quality Gate (flatline $< 1.0\,\mu\text{V}^2$, saturation $> 500\,\mu\text{V}$).
  - Gate 2: Shannon Entropy Margin Filter ($0.05 \le H(p) \le 0.50$ nats).
  - Gate 3: Instantaneous Prediction Divergence Check ($|p^* - p| \le 0.40$).
  - Gate 4: Parameter Drift Norm Regularization ($\|\Delta \theta\|_2 \le 0.20$).
  - Gate 5: Anti-Collapse Class Prior Constraint ($\bar{p}_t \le 0.15$).
- **4.4 Anti-Divergence State Rollback Manager:**
  - Checkpoint ring-buffer implementation ($K=5$ rolling checkpoints).
  - Dynamic divergence detection trigger (rolling entropy $> 0.65$ or $>50$ consecutive rejections).
  - Automated parameter restoration mechanism.

---

### Chapter 5: Experimental Results & Benchmarking
- **5.1 Source Model Training & Patient-Independent Validation:**
  - Training dynamics across stratified windows (Val AUPRC: 0.6175, AUROC: 0.6030).
  - Evaluation on unseen test patients (`chb12`, `chb13`, `chb17`, `chb24`): Test AUROC: 0.6603, Sensitivity: 0.9945.
- **5.2 Cross-Dataset Adaptation Benchmarking:**
  - Comparative evaluation against Frozen Source, TENT, EATA, and SAR baselines.
  - Window-level metrics (AUROC, AUPRC, Balanced Accuracy: 0.5106 for E8 vs 0.4749 for TENT).
  - Event-based clinical metrics (Event Sensitivity: 100.0% for E8 vs 0.0% for TENT, False Alarms: 87.69 FA/h, Mean Latency: 24.67s).
- **5.3 Counterfactual Harm Prevention Analysis:**
  - Quantitative evaluation of 2,299 streaming target candidates.
  - 1,696 harmful updates blocked out of 2,157 candidates.
  - **78.6% Harmful Update Rejection Accuracy, 7.98% Gate Precision**.
- **5.4 Ablation Studies (E1 through E8):**
  - Individual impact of signal quality, entropy margin, divergence, drift, and rollback components.
- **5.5 Computational Complexity & Edge Feasibility:**
  - Real-time throughput: 130.1 windows/second ($130\times$ real-time speed for 1-second sliding steps).
  - VRAM footprint: 20.6 MB on edge GTX 1650.

---

### Chapter 6: Conclusion & Future Scope
- **6.1 Summary of Findings:**
  - Validation of the proposed reliability-gated adaptation framework.
  - Successful mitigation of catastrophic class collapse in non-stationary biosignals.
- **6.2 Clinical Implications:**
  - Feasibility of edge deployment in continuous ICU/EMU patient monitoring.
- **6.3 Limitations:**
  - Scalp EEG surface resolution limits for deep focal seizure foci.
- **6.4 Future Work:**
  - Multi-modal adaptation (combining EEG with ECG/EMG).
  - Transformer and Mamba state-space backbones for long-sequence EEG modeling.
  - Prospective clinical validation in real-time hospital monitoring beds.

---

## Accompanying Files & Artifacts in Repository

1. **LaTeX Manuscript Ready for Overleaf / Submission:**
   - [paper/main.tex](file:///D:/EEG_Research/paper/main.tex)
   - [paper/references.bib](file:///D:/EEG_Research/paper/references.bib)
   - Figures directory: [paper/figures/](file:///D:/EEG_Research/paper/figures/)
2. **High-Resolution Figures (300 DPI):**
   - [fig3_window_metrics_comparison.png](file:///D:/EEG_Research/paper/figures/fig3_window_metrics_comparison.png) (Window metrics comparison)
   - [fig4_clinical_event_metrics.png](file:///D:/EEG_Research/paper/figures/fig4_clinical_event_metrics.png) (Clinical sensitivity & false alarm rates)
   - [fig5_online_adaptation_dynamics.png](file:///D:/EEG_Research/paper/figures/fig5_online_adaptation_dynamics.png) (Streaming entropy, gating decisions, rollback markers)
   - [fig6_counterfactual_harm_rejection.png](file:///D:/EEG_Research/paper/figures/fig6_counterfactual_harm_rejection.png) (Harmful update rejection accuracy & gate precision)
3. **Markdown Academic Manuscript:**
   - [docs/paper_manuscript.md](file:///D:/EEG_Research/docs/paper_manuscript.md)
4. **Complete Experiment Progress Log:**
   - [docs/experiment_log.md](file:///D:/EEG_Research/docs/experiment_log.md)
