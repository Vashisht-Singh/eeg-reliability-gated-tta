"""
Computes Holm-Bonferroni corrected p-values, rank-biserial correlation effect sizes (r),
and patient-level medians / IQRs across all 12 evaluated methods (N=14 Siena patients)
against E0_Frozen.
"""

import pandas as pd
import numpy as np
from scipy.stats import wilcoxon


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


def rank_biserial(x: np.ndarray, y: np.ndarray) -> float:
    diff = x - y
    diff = diff[diff != 0]
    n = len(diff)
    if n == 0:
        return 0.0
    ranks = pd.Series(np.abs(diff)).rank(method='average').values
    w_plus = np.sum(ranks[diff > 0])
    w_minus = np.sum(ranks[diff < 0])
    total = n * (n + 1) / 2.0
    return float((w_plus - w_minus) / total)


def main():
    cal_df = pd.read_csv(r"D:\EEG_Research\experiments\metrics\calibrated_patient_wise_results.csv")
    exp_df = pd.read_csv(r"D:\EEG_Research\experiments\metrics\expanded_baselines_14patients.csv")
    all_df = pd.concat([cal_df, exp_df], ignore_index=True).drop_duplicates(subset=['patient_id', 'method'], keep='last')

    e0 = all_df[all_df['method'] == 'E0_Frozen'].sort_values('patient_id')
    methods = [m for m in all_df['method'].unique() if m != 'E0_Frozen']

    rows = []
    for m in methods:
        g = all_df[all_df['method'] == m].sort_values('patient_id')
        if len(g) != 14 or list(g['patient_id']) != list(e0['patient_id']):
            continue

        # AUROC
        try:
            _, p_auroc = wilcoxon(g['auroc'].values, e0['auroc'].values)
            if np.isnan(p_auroc):
                p_auroc = 1.0
        except Exception:
            p_auroc = 1.0
        r_auroc = rank_biserial(g['auroc'].values, e0['auroc'].values)

        # Window Specificity
        try:
            _, p_spec = wilcoxon(g['window_spec'].values, e0['window_spec'].values)
            if np.isnan(p_spec):
                p_spec = 1.0
        except Exception:
            p_spec = 1.0
        r_spec = rank_biserial(g['window_spec'].values, e0['window_spec'].values)

        # FA/hr
        try:
            _, p_fa = wilcoxon(g['fa_per_hour'].values, e0['fa_per_hour'].values)
            if np.isnan(p_fa):
                p_fa = 1.0
        except Exception:
            p_fa = 1.0
        r_fa = rank_biserial(g['fa_per_hour'].values, e0['fa_per_hour'].values)

        rows.append({
            'method': m,
            'auroc_med': float(np.median(g['auroc'].values)),
            'auroc_iqr': float(np.percentile(g['auroc'].values, 75) - np.percentile(g['auroc'].values, 25)),
            'p_auroc': float(p_auroc),
            'r_auroc': r_auroc,
            'spec_med': float(np.median(g['window_spec'].values)),
            'spec_iqr': float(np.percentile(g['window_spec'].values, 75) - np.percentile(g['window_spec'].values, 25)),
            'p_spec': float(p_spec),
            'r_spec': r_spec,
            'fa_med': float(np.median(g['fa_per_hour'].values)),
            'fa_iqr': float(np.percentile(g['fa_per_hour'].values, 75) - np.percentile(g['fa_per_hour'].values, 25)),
            'p_fa': float(p_fa),
            'r_fa': r_fa,
        })

    out_df = pd.DataFrame(rows)
    out_df['p_auroc_holm'] = holm_bonferroni(out_df['p_auroc'].tolist())
    out_df['p_spec_holm'] = holm_bonferroni(out_df['p_spec'].tolist())
    out_df['p_fa_holm'] = holm_bonferroni(out_df['p_fa'].tolist())

    out_path = r"D:\EEG_Research\experiments\metrics\statistical_tests_holm_bonferroni.csv"
    out_df.to_csv(out_path, index=False)
    print(out_df.to_string(index=False))


if __name__ == "__main__":
    main()
