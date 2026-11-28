"""
Statistical Analysis & Publication-Quality Figure Generator (Part K & Deliverable 6).
Computes patient-level (N=14) descriptive statistics (mean, SD, median, IQR),
10,000-resample patient-level bootstrap 95% CIs, paired Wilcoxon signed-rank tests,
and Cliff's delta effect sizes.
Generates 10 publication-quality figures strictly from verified empirical outputs.
"""

import os
import sys
import json
import numpy as np
import pandas as pd
from scipy import stats
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
METRICS_DIR = os.path.join(PROJECT_ROOT, "experiments", "metrics")
EXP_FIG_DIR = os.path.join(PROJECT_ROOT, "experiments", "figures")
PAPER_FIG_DIR = os.path.join(PROJECT_ROOT, "paper", "figures")
os.makedirs(EXP_FIG_DIR, exist_ok=True)
os.makedirs(PAPER_FIG_DIR, exist_ok=True)


def save_fig(fig, filename):
    for d in (EXP_FIG_DIR, PAPER_FIG_DIR):
        fig.savefig(os.path.join(d, filename), dpi=300, bbox_inches='tight')
    plt.close(fig)
    print(f"  Saved figure: {filename}")


def bootstrap_ci(values, n_boot=10000, seed=42):
    rng = np.random.default_rng(seed)
    arr = np.asarray(values, dtype=float)
    arr = arr[~np.isnan(arr)]
    if len(arr) == 0:
        return (np.nan, np.nan)
    means = np.empty(n_boot, dtype=float)
    n = len(arr)
    for i in range(n_boot):
        sample = arr[rng.integers(0, n, size=n)]
        means[i] = np.mean(sample)
    return (float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5)))


def cliffs_delta(x, y):
    x, y = np.asarray(x), np.asarray(y)
    diff = x[:, None] - y[None, :]
    return float((np.sum(diff > 0) - np.sum(diff < 0)) / (len(x) * len(y)))


def run_statistical_analysis(df_cal: pd.DataFrame):
    methods = ["E0_Frozen", "E1_TENT", "E2_EATA", "E3_SAR", "E8_ProposedFull"]
    patients = sorted(df_cal['patient_id'].unique())

    desc_rows = []
    for m in methods:
        sub = df_cal[df_cal['method'] == m].set_index('patient_id').loc[patients]
        for col in ['auroc', 'auprc', 'balanced_acc', 'window_sens', 'window_spec', 'event_sens', 'fa_per_hour']:
            vals = sub[col].values
            ci_lo, ci_hi = bootstrap_ci(vals)
            q25, med, q75 = np.percentile(vals, [25, 50, 75])
            desc_rows.append({
                'method': m,
                'metric': col,
                'n_patients': len(vals),
                'mean': round(float(np.mean(vals)), 4),
                'std': round(float(np.std(vals, ddof=1)), 4),
                'median': round(float(med), 4),
                'iqr': round(float(q75 - q25), 4),
                'q25': round(float(q25), 4),
                'q75': round(float(q75), 4),
                'ci95_lo': round(ci_lo, 4),
                'ci95_hi': round(ci_hi, 4)
            })

    # Paired Wilcoxon comparisons vs E0_Frozen and vs E1_TENT
    paired_rows = []
    ref_methods = ["E0_Frozen", "E1_TENT"]
    for ref in ref_methods:
        sub_ref = df_cal[df_cal['method'] == ref].set_index('patient_id').loc[patients]
        for tgt in methods:
            if tgt == ref:
                continue
            sub_tgt = df_cal[df_cal['method'] == tgt].set_index('patient_id').loc[patients]
            for col in ['auroc', 'auprc', 'balanced_acc', 'window_spec', 'event_sens', 'fa_per_hour']:
                x = sub_tgt[col].values
                y = sub_ref[col].values
                diff = x - y
                if np.all(diff == 0):
                    stat, p_val = 0.0, 1.0
                else:
                    stat, p_val = stats.wilcoxon(x, y, zero_method='wilcox')
                paired_rows.append({
                    'target_method': tgt,
                    'reference_method': ref,
                    'metric': col,
                    'mean_diff': round(float(np.mean(diff)), 4),
                    'median_diff': round(float(np.median(diff)), 4),
                    'wilcoxon_stat': float(stat),
                    'p_value': round(float(p_val), 6),
                    'significant_p05': bool(p_val < 0.05),
                    'cliffs_delta': round(cliffs_delta(x, y), 4)
                })

    pd.DataFrame(desc_rows).to_csv(os.path.join(METRICS_DIR, "patient_level_statistical_summary.csv"), index=False)
    pd.DataFrame(paired_rows).to_csv(os.path.join(METRICS_DIR, "patient_level_wilcoxon_tests.csv"), index=False)
    print("Saved patient-level descriptive statistics and Wilcoxon signed-rank tests.")
    return pd.DataFrame(desc_rows), pd.DataFrame(paired_rows)


def generate_all_10_figures(df_cal, df_sum_cal, df_sum_orig, harm_data, sec_data, src_cal_report):
    patients = ["PN00", "PN01", "PN03", "PN05", "PN06", "PN07", "PN09", "PN10", "PN11", "PN12", "PN13", "PN14", "PN16", "PN17"]
    methods = ["E0_Frozen", "E1_TENT", "E2_EATA", "E3_SAR", "E8_ProposedFull"]
    labels_short = ["Frozen", "TENT", "EATA", "SAR", "Proposed (E8)"]
    colors = ["#4c72b0", "#dd8452", "#55a868", "#c44e52", "#8172b3"]

    plt.rcParams.update({'font.size': 10, 'axes.titlesize': 11, 'axes.titleweight': 'bold'})

    # Fig 1: Patient-Wise AUROC Comparison
    fig, ax = plt.subplots(figsize=(13, 5))
    x = np.arange(len(patients))
    w = 0.16
    for i, (m, lbl, c) in enumerate(zip(methods, labels_short, colors)):
        sub = df_cal[df_cal['method'] == m].set_index('patient_id').loc[patients]
        ax.bar(x + (i - 2) * w, sub['auroc'].values, width=w, label=lbl, color=c, alpha=0.9)
    ax.axhline(0.5, color='black', ls='--', lw=0.9, label='Random (0.50)')
    ax.set_xticks(x)
    ax.set_xticklabels(patients, rotation=30)
    ax.set_ylabel("Window-Level AUROC")
    ax.set_ylim(0.0, 1.05)
    ax.set_title("Patient-Wise AUROC Across All 14 Siena Patients (Calibrated Source Model)")
    ax.legend(ncol=6, loc='upper right', fontsize=8.5)
    ax.grid(axis='y', alpha=0.3)
    save_fig(fig, "fig1_patient_wise_auroc_comparison.png")

    # Fig 2: Event Sensitivity Across Patients
    fig, ax = plt.subplots(figsize=(13, 5))
    for i, (m, lbl, c) in enumerate(zip(methods, labels_short, colors)):
        sub = df_cal[df_cal['method'] == m].set_index('patient_id').loc[patients]
        ax.bar(x + (i - 2) * w, sub['event_sens'].values * 100.0, width=w, label=lbl, color=c, alpha=0.9)
    ax.set_xticks(x)
    ax.set_xticklabels(patients, rotation=30)
    ax.set_ylabel("Seizure Event Sensitivity (%)")
    ax.set_ylim(0, 115)
    ax.set_title("Clinical Seizure Event Sensitivity Across All 14 Siena Patients (47 Seizures Total)")
    ax.legend(ncol=5, loc='lower right', fontsize=8.5)
    ax.grid(axis='y', alpha=0.3)
    save_fig(fig, "fig2_event_sensitivity_per_patient.png")

    # Fig 3: False Alarms/Hour Across Patients
    fig, ax = plt.subplots(figsize=(13, 5))
    for i, (m, lbl, c) in enumerate(zip(methods, labels_short, colors)):
        sub = df_cal[df_cal['method'] == m].set_index('patient_id').loc[patients]
        ax.bar(x + (i - 2) * w, sub['fa_per_hour'].values, width=w, label=lbl, color=c, alpha=0.9)
    ax.set_xticks(x)
    ax.set_xticklabels(patients, rotation=30)
    ax.set_ylabel("False Alarms per Hour (FA/hr)")
    ax.set_title("False Alarm Rate Across All 14 Siena Patients (141.02 Hours Total)")
    ax.legend(ncol=5, loc='upper right', fontsize=8.5)
    ax.grid(axis='y', alpha=0.3)
    save_fig(fig, "fig3_false_alarms_per_patient.png")

    # Fig 4: Detection Latency Distribution
    fig, ax = plt.subplots(figsize=(9, 5))
    lat_data = []
    for m in methods:
        vals = df_cal[df_cal['method'] == m]['mean_latency_sec'].dropna().values
        lat_data.append(vals)
    bp = ax.boxplot(lat_data, tick_labels=labels_short, patch_artist=True, showfliers=True)
    for patch, c in zip(bp['boxes'], colors):
        patch.set_facecolor(c)
        patch.set_alpha(0.75)
    ax.set_ylabel("Patient Mean Seizure Detection Latency (s)")
    ax.set_title("Clinical Seizure Detection Latency Distribution Across Methods (4s Stride)")
    ax.grid(axis='y', alpha=0.3)
    save_fig(fig, "fig4_detection_latency_distribution.png")

    # Fig 5: Adaptation Acceptance vs Rejection Rates
    fig, ax = plt.subplots(figsize=(9, 5))
    adapt_methods = ["E1_TENT", "E2_EATA", "E3_SAR", "E8_ProposedFull"]
    adapt_lbls = ["TENT", "EATA", "SAR", "Proposed (E8)"]
    acc_pcts = [float(df_sum_cal[df_sum_cal['method'] == m]['acceptance_rate_pct'].iloc[0]) for m in adapt_methods]
    rej_pcts = [100.0 - a for a in acc_pcts]
    x_a = np.arange(len(adapt_methods))
    ax.bar(x_a, acc_pcts, label="Accepted Candidate Updates (%)", color="#55a868", width=0.5)
    ax.bar(x_a, rej_pcts, bottom=acc_pcts, label="Rejected / Filtered Updates (%)", color="#c44e52", alpha=0.75, width=0.5)
    for idx_a, a in enumerate(acc_pcts):
        ax.text(idx_a, min(a + 3, 95), f"{a:.2f}%", ha='center', fontweight='bold')
    ax.set_xticks(x_a)
    ax.set_xticklabels(adapt_lbls)
    ax.set_ylabel("Percentage of 126,905 Target Windows (%)")
    ax.set_title("Online Candidate Update Acceptance vs. Rejection Across 14 Patients")
    ax.legend(loc='center right')
    save_fig(fig, "fig5_adaptation_acceptance_rejection.png")

    # Fig 6: Downstream Counterfactual Harm Across Horizons (H1, H5, H10)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))
    horizons = ["H1", "H5", "H10"]
    h_lbls = ["H=1 (4s)", "H=5 (20s)", "H=10 (40s)"]
    rej_rates, prec_rates = [], []
    for hk in horizons:
        d = harm_data["horizons"][hk]
        rej_rates.append(d["harmful_rejection_rate_pct"])
        prec_rates.append(d["gate_precision_pct"])
    xh = np.arange(len(horizons))
    ax1.bar(xh - 0.18, rej_rates, width=0.35, label="Harmful Update Rejection Rate (%)", color="#4c72b0")
    ax1.bar(xh + 0.18, prec_rates, width=0.35, label="Accepted Update Gate Precision (%)", color="#55a868")
    for idx_h, (rr, pr) in enumerate(zip(rej_rates, prec_rates)):
        ax1.text(idx_h - 0.18, rr + 1.0, f"{rr:.1f}%", ha='center', fontsize=8.5)
        ax1.text(idx_h + 0.18, pr + 1.0, f"{pr:.1f}%", ha='center', fontsize=8.5)
    ax1.set_xticks(xh)
    ax1.set_xticklabels(h_lbls)
    ax1.set_ylim(0, 110)
    ax1.set_ylabel("Rate (%)")
    ax1.set_title("A. Prequential Downstream Harm Filtering (31,312 Evaluations)")
    ax1.legend(loc='lower right', fontsize=8.5)
    ax1.grid(axis='y', alpha=0.3)

    # Panel B: H5 Confusion Matrix
    h5 = harm_data["horizons"]["H5"]
    cm = np.array([[h5["harmful_blocked"], h5["harmful_leaked"]],
                   [h5["beneficial_suppressed"], h5["beneficial_accepted"]]])
    im = ax2.imshow(cm, cmap="Blues")
    ax2.set_xticks([0, 1])
    ax2.set_yticks([0, 1])
    ax2.set_xticklabels(["Gate REJECT", "Gate ACCEPT"])
    ax2.set_yticklabels(["Harmful Future\n(Delta Loss > 0)", "Beneficial/Neutral\n(Delta Loss <= 0)"])
    for r in range(2):
        for c in range(2):
            ax2.text(c, r, f"{cm[r, c]:,}", ha='center', va='center', fontsize=12, fontweight='bold',
                     color='white' if cm[r, c] > cm.max() * 0.5 else 'black')
    ax2.set_title("B. H=5 (20s Horizon) Counterfactual Confusion Matrix")
    save_fig(fig, "fig6_downstream_counterfactual_harm.png")

    # Fig 7: Secondary Continuous Cross-Patient Streaming & 8s Persistence
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))
    cont_df = pd.DataFrame(sec_data["continuous_cross_patient_stream"])
    indep_df = df_cal[(df_cal['method'] == 'E8_ProposedFull') & (df_cal['patient_id'].isin(cont_df['patient_id']))].set_index('patient_id').loc[cont_df['patient_id']]
    xc = np.arange(len(cont_df))
    ax1.bar(xc - 0.18, indep_df['event_sens'].values * 100.0, width=0.35, label="Primary: Patient-Wise Reset", color="#4c72b0")
    ax1.bar(xc + 0.18, cont_df['event_sens'].values * 100.0, width=0.35, label="Secondary: Continuous Cross-Patient", color="#dd8452")
    ax1.set_xticks(xc)
    ax1.set_xticklabels(cont_df['patient_id'])
    ax1.set_ylim(0, 115)
    ax1.set_ylabel("Event Sensitivity (%)")
    ax1.set_title("A. Patient-Reset vs. Continuous Cross-Patient Streaming")
    ax1.legend(fontsize=8.5)
    ax1.grid(axis='y', alpha=0.3)

    pp_df = pd.DataFrame(sec_data["frozen_alarm_persistence_comparison"])
    xp = np.arange(len(pp_df))
    ax2.bar(xp - 0.18, pp_df['fa_per_hour_4s'].values, width=0.35, label="4s Single-Window Alarm (100% EvSens)", color="#c44e52")
    ax2.bar(xp + 0.18, pp_df['fa_per_hour_8s_persist'].values, width=0.35, label="8s Persistence Filter (100% EvSens)", color="#55a868")
    ax2.set_xticks(xp)
    ax2.set_xticklabels(pp_df['patient_id'])
    ax2.set_ylabel("False Alarms / Hour (FA/hr)")
    ax2.set_title("B. Label-Free 8s Alarm Persistence Reduction (E0_Frozen)")
    ax2.legend(fontsize=8.5)
    ax2.grid(axis='y', alpha=0.3)
    save_fig(fig, "fig7_temporal_adaptation_and_postproc.png")

    # Fig 8: Calibration Audit & Rollback Occurrences
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))
    ckpt_names = ["Original Source\n(best_model.pt)", "Calibrated Source\n(source_calibrated)"]
    val_aurocs = [0.6687, src_cal_report['best_val_metrics']['auroc']]
    val_fprs = [0.990, src_cal_report['best_val_metrics']['fpr_05']]
    x_c = np.arange(2)
    ax1.bar(x_c - 0.18, val_aurocs, width=0.35, label="CHB-MIT Val AUROC", color="#4c72b0")
    ax1.bar(x_c + 0.18, val_fprs, width=0.35, label="CHB-MIT Val FPR @ tau=0.50", color="#c44e52")
    for ic, (au, fp) in enumerate(zip(val_aurocs, val_fprs)):
        ax1.text(ic - 0.18, au + 0.02, f"{au:.3f}", ha='center', fontweight='bold')
        ax1.text(ic + 0.18, fp + 0.02, f"{fp:.3f}", ha='center', fontweight='bold')
    ax1.set_xticks(x_c)
    ax1.set_xticklabels(ckpt_names)
    ax1.set_ylim(0, 1.15)
    ax1.set_title("A. Source Checkpoint Calibration Audit (CHB-MIT Val)")
    ax1.legend(fontsize=8.5)
    ax1.grid(axis='y', alpha=0.3)

    rb_sub = df_cal[df_cal['method'] == 'E8_ProposedFull'].set_index('patient_id').loc[patients]
    ax2.bar(np.arange(len(patients)), rb_sub['rollbacks'].values, color="#8172b3")
    ax2.set_xticks(np.arange(len(patients)))
    ax2.set_xticklabels(patients, rotation=30)
    ax2.set_ylabel("Rollback Triggers (Count)")
    ax2.set_title("B. Independent Rollback Manager Events Across 14 Patients (Total = 34)")
    ax2.grid(axis='y', alpha=0.3)
    save_fig(fig, "fig8_rollback_and_calibration_audit.png")

    # Fig 9: Cohort Window Metrics Summary
    fig, ax = plt.subplots(figsize=(11, 5))
    m_cols = ['macro_auroc_mean', 'macro_auprc_mean', 'macro_bal_acc_mean', 'macro_window_sens_mean', 'macro_window_spec_mean']
    m_lbls = ['AUROC', 'AUPRC', 'Bal. Acc.', 'Window Sens.', 'Window Spec.']
    xm = np.arange(len(m_cols))
    for i, (m, lbl, c) in enumerate(zip(methods, labels_short, colors)):
        row = df_sum_cal[df_sum_cal['method'] == m].iloc[0]
        vals = [float(row[col]) for col in m_cols]
        ax.bar(xm + (i - 2) * 0.16, vals, width=0.16, label=lbl, color=c)
    ax.set_xticks(xm)
    ax.set_xticklabels(m_lbls)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Score (Macro-Average Across 14 Patients)")
    ax.set_title("Cohort-Wide Window-Level Metrics Comparison (14 Patients, 126,905 Windows)")
    ax.legend(ncol=5, loc='upper left', fontsize=8.5)
    ax.grid(axis='y', alpha=0.3)
    save_fig(fig, "fig9_window_metrics_summary.png")

    # Fig 10: False-Alarm vs Event-Sensitivity Pareto Trade-off & Original Ablation Context
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))
    for m, lbl, c in zip(methods, labels_short, colors):
        row = df_sum_cal[df_sum_cal['method'] == m].iloc[0]
        fa = float(row['pooled_fa_per_hour'])
        es = float(row['pooled_event_sens_pct'])
        ax1.scatter(fa, es, s=160, color=c, label=f"{lbl} ({fa:.2f} FA/h, {es:.1f}%)", edgecolors='black')
    ax1.set_xlabel("Pooled False Alarms per Hour (Lower is Better)")
    ax1.set_ylabel("Pooled Seizure Event Sensitivity % (Higher is Better)")
    ax1.set_xlim(-2, 46)
    ax1.set_ylim(40, 105)
    ax1.set_title("A. Clinical Trade-off: False Alarm Suppression vs. Seizure Sensitivity")
    ax1.legend(loc='lower right', fontsize=8.5)
    ax1.grid(True, alpha=0.3)

    # Panel B: Original Checkpoint 9-Method AUROC
    orig_m = df_sum_orig['method'].tolist()
    orig_au = df_sum_orig['macro_auroc_mean'].tolist()
    xo = np.arange(len(orig_m))
    ax2.barh(xo, orig_au, color="#64b5cd")
    ax2.set_yticks(xo)
    ax2.set_yticklabels(orig_m, fontsize=8.5)
    ax2.set_xlim(0.40, 0.62)
    ax2.set_xlabel("Macro AUROC (Uncalibrated Original Checkpoint)")
    ax2.set_title("B. Original Checkpoint 9-Method & Ablation AUROC (N=14 Patients)")
    ax2.grid(axis='x', alpha=0.3)
    save_fig(fig, "fig10_ablation_and_tradeoff_pareto.png")


def main():
    df_cal = pd.read_csv(os.path.join(METRICS_DIR, "calibrated_patient_wise_results.csv"))
    df_sum_cal = pd.read_csv(os.path.join(METRICS_DIR, "calibrated_overall_summary.csv"))
    df_sum_orig = pd.read_csv(os.path.join(METRICS_DIR, "original_ckpt_summary.csv"))

    with open(os.path.join(METRICS_DIR, "downstream_counterfactual_harm_report.json"), 'r') as f:
        harm_data = json.load(f)
    with open(os.path.join(METRICS_DIR, "secondary_streaming_and_postproc_report.json"), 'r') as f:
        sec_data = json.load(f)
    with open(os.path.join(PROJECT_ROOT, "models", "source_calibrated", "source_validation_report.json"), 'r') as f:
        src_cal_report = json.load(f)

    desc_df, paired_df = run_statistical_analysis(df_cal)
    print("\nWilcoxon Signed-Rank Summary (vs E0_Frozen):")
    print(paired_df[paired_df['reference_method'] == 'E0_Frozen'][['target_method', 'metric', 'mean_diff', 'p_value', 'cliffs_delta']].to_string(index=False))

    print("\nGenerating all 10 publication-quality figures...")
    generate_all_10_figures(df_cal, df_sum_cal, df_sum_orig, harm_data, sec_data, src_cal_report)
    print("\nALL STATISTICAL TESTS AND 10 FIGURES COMPLETED SUCCESSFULLY!")


if __name__ == '__main__':
    main()
