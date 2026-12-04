"""
Computes unified 95% patient-level bootstrap CIs (5,000 resamples) for ALL methods
in Table II, and Holm-Bonferroni corrected p-values over the exact family of m=12
adapted/output-modified configurations vs. Frozen (tau=0.50).
"""

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon


def boot_ci(arr, n_boot=5000, seed=42):
    rng = np.random.default_rng(seed)
    arr = np.asarray(arr, dtype=float)
    arr = arr[~np.isnan(arr)]
    boots = [np.mean(rng.choice(arr, size=len(arr), replace=True)) for _ in range(n_boot)]
    return float(np.mean(arr)), float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))


def holm_bonferroni(p_vals: list) -> list:
    m = len(p_vals)
    indexed = sorted(enumerate(p_vals), key=lambda x: x[1])
    adjusted = [1.0] * m
    running_max = 0.0
    for rank, (orig_idx, p) in enumerate(indexed):
        adj = min(1.0, p * (m - rank))
        running_max = max(running_max, adj)
        adjusted[orig_idx] = running_max
    return adjusted


def main():
    cal = pd.read_csv(r"D:\EEG_Research\experiments\metrics\calibrated_patient_wise_results.csv")
    exp = pd.read_csv(r"D:\EEG_Research\experiments\metrics\expanded_baselines_14patients.csv")
    pri = pd.read_csv(r"D:\EEG_Research\experiments\metrics\prior_shift_baselines_14patients.csv")
    frz = pd.read_csv(r"D:\EEG_Research\experiments\metrics\frozen_matched_thresholds_14patients.csv")

    all_df = pd.concat([cal, exp, pri, frz], ignore_index=True).drop_duplicates(subset=['patient_id', 'method'], keep='last')
    e0 = all_df[all_df['method'] == 'E0_Frozen'].sort_values('patient_id')

    # Exact m=12 family of non-threshold-sweep comparisons vs E0_Frozen:
    m12_family = [
        'B2_Frozen_QualityGated',
        'OnlineQuantile_5pct',
        'EM_LabelShift',
        'BiasOnly_TTA',
        'E1_TENT',
        'E2_EATA',
        'E3_SAR',
        'B3_T3A',
        'B4_SHOT',
        'B5_CoTTA',
        'E8_QualityEntropy',
        'E8_ProposedFull_Fisher',
        'E8_ProposedFull',
    ]
    # Wait: that's 13 methods if we include both QualityEntropy and QualityEntropy_Fisher;
    # let's check: E8_QualityEntropy_Fisher is also in Table II -> 14 non-threshold-sweep comparisons!
    # Let's include ALL 14 non-threshold-sweep configurations in the Holm family (m=14) so it is 100% transparent and exact!
    family = [
        'B2_Frozen_QualityGated',
        'OnlineQuantile_5pct',
        'EM_LabelShift',
        'BiasOnly_TTA',
        'E1_TENT',
        'E2_EATA',
        'E3_SAR',
        'B3_T3A',
        'B4_SHOT',
        'B5_CoTTA',
        'E8_QualityEntropy',
        'E8_QualityEntropy_Fisher',
        'E8_ProposedFull_Fisher',
        'E8_ProposedFull',
    ]

    all_methods = ['E0_Frozen', 'B1_Frozen_CalibratedTau', 'Frozen_tau0.90', 'Frozen_PostHocMatchedTIA'] + family

    rows = []
    for m in all_methods:
        g = all_df[all_df['method'] == m].sort_values('patient_id')
        if len(g) != 14:
            continue
        au_m, au_lo, au_hi = boot_ci(g['auroc'].values)
        pr_m, pr_lo, pr_hi = boot_ci(g['auprc'].values)
        sp_m, sp_lo, sp_hi = boot_ci(g['window_spec'].values)
        fa_m, fa_lo, fa_hi = boot_ci(g['fa_per_hour'].values)
        p_tia = 100.0 * np.sum((1.0 - g['window_spec'].values) * g['neg_windows'].values) / np.sum(g['neg_windows'].values)
        det = int(g['detected_seizures'].sum())
        tot = int(g['total_seizures'].sum())
        hrs = float(g['total_hours'].sum())
        p_fa = float(g['false_alarm_events'].sum()) / hrs if hrs > 0 else np.nan
        upd = 100.0 * float(g['accepted_updates'].sum()) / max(1.0, float(g['total_windows'].sum())) if 'accepted_updates' in g.columns and not g['accepted_updates'].isna().all() else 0.0

        p_au, p_sp, p_fa_w = np.nan, np.nan, np.nan
        if m in family:
            try:
                _, p_au = wilcoxon(g['auroc'].values, e0['auroc'].values)
                if np.isnan(p_au): p_au = 1.0
            except Exception: p_au = 1.0
            try:
                _, p_sp = wilcoxon(g['window_spec'].values, e0['window_spec'].values)
                if np.isnan(p_sp): p_sp = 1.0
            except Exception: p_sp = 1.0
            try:
                _, p_fa_w = wilcoxon(g['fa_per_hour'].values, e0['fa_per_hour'].values)
                if np.isnan(p_fa_w): p_fa_w = 1.0
            except Exception: p_fa_w = 1.0

        rows.append({
            'method': m,
            'in_holm_family': m in family,
            'auroc_mean': au_m, 'auroc_lo': au_lo, 'auroc_hi': au_hi,
            'auprc_mean': pr_m,
            'spec_mean': sp_m,
            'pooled_tia_pct': p_tia,
            'ev_sens_pct': 100.0 * det / tot, 'det': det, 'tot': tot,
            'pooled_fa_hr': p_fa,
            'upd_pct': upd,
            'p_auroc': p_au, 'p_spec': p_sp, 'p_fa': p_fa_w,
        })

    out = pd.DataFrame(rows)
    fam_mask = out['in_holm_family']
    out.loc[fam_mask, 'p_auroc_holm'] = holm_bonferroni(out.loc[fam_mask, 'p_auroc'].tolist())
    out.loc[fam_mask, 'p_spec_holm'] = holm_bonferroni(out.loc[fam_mask, 'p_spec'].tolist())
    out.loc[fam_mask, 'p_fa_holm'] = holm_bonferroni(out.loc[fam_mask, 'p_fa'].tolist())

    out.to_csv(r"D:\EEG_Research\experiments\metrics\unified_table2_stats.csv", index=False)
    print(f"Holm-Bonferroni family size m = {fam_mask.sum()}")
    print(out[['method', 'auroc_mean', 'auroc_lo', 'auroc_hi', 'auprc_mean', 'spec_mean', 'pooled_tia_pct', 'ev_sens_pct', 'pooled_fa_hr', 'upd_pct', 'p_auroc_holm', 'p_fa_holm']].to_string(index=False))


if __name__ == "__main__":
    main()
