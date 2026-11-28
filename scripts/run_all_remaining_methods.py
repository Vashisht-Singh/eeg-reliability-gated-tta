"""
Master Batch Runner (Resumed) for Complete Siena Cohort Benchmark.
Resumes from current checkpoint:
- E8_ProposedFull (remaining 9 patients: PN07, PN09, PN10, PN11, PN12, PN13, PN14, PN16, PN17)
- Ablations: E4_NoRollback, E5_NoDivergence, E6_EntropyOnly, E7_NoParamDelta (all 14 patients)

Automatically updates patient_wise_benchmark_results.csv and recomputes unified overall_siena_benchmark_summary.csv.
"""

import os
import sys
import csv
import pandas as pd
import numpy as np

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from scripts.run_complete_siena_patientwise_benchmark import CompleteSienaBenchmark


def recompute_unified_summary():
    results_csv = os.path.join(PROJECT_ROOT, "experiments", "metrics", "patient_wise_benchmark_results.csv")
    summary_csv = os.path.join(PROJECT_ROOT, "experiments", "metrics", "overall_siena_benchmark_summary.csv")
    df = pd.read_csv(results_csv)
    # Deduplicate keeping latest if any accidental duplicate exists
    df = df.drop_duplicates(subset=['patient_id', 'method'], keep='last')
    df.to_csv(results_csv, index=False)

    methods_order = [
        "E0_Frozen", "E1_TENT", "E2_EATA", "E3_SAR",
        "E4_NoRollback", "E5_NoDivergence", "E6_EntropyOnly", "E7_NoParamDelta",
        "E8_ProposedFull"
    ]
    summary_rows = []
    for method in methods_order:
        m_df = df[df['method'] == method]
        if len(m_df) == 0:
            continue

        aurocs = m_df['auroc'].values
        auprcs = m_df['auprc'].values
        bal_accs = m_df['balanced_acc'].values
        win_sens = m_df['window_sens'].values
        win_specs = m_df['window_spec'].values
        event_sens = m_df['event_sens'].values
        fa_hrs = m_df['fa_per_hour'].values
        lats = m_df['mean_latency_sec'].dropna().values

        tot_sz = int(m_df['total_seizures'].sum())
        det_sz = int(m_df['detected_seizures'].sum())
        tot_h = float(m_df['total_duration_hours'].sum())
        tot_fa = int(m_df['false_alarm_events'].sum())

        tot_cand = int(m_df['total_windows'].sum())
        tot_acc = int(m_df['accepted_updates'].sum())
        tot_rej = int(m_df['rejected_updates'].sum())
        tot_rb = int(m_df['rollbacks'].sum())

        summary_rows.append({
            'method': method,
            'patients_evaluated': len(m_df),
            'macro_auroc_mean': round(float(np.mean(aurocs)), 4),
            'macro_auroc_std': round(float(np.std(aurocs)), 4),
            'macro_auprc_mean': round(float(np.mean(auprcs)), 4),
            'macro_auprc_std': round(float(np.std(auprcs)), 4),
            'macro_bal_acc_mean': round(float(np.mean(bal_accs)), 4),
            'macro_window_sens_mean': round(float(np.mean(win_sens)), 4),
            'macro_window_spec_mean': round(float(np.mean(win_specs)), 4),
            'pooled_event_sens_pct': round(float(det_sz / tot_sz * 100.0), 2) if tot_sz > 0 else 0.0,
            'total_seizures_evaluated': tot_sz,
            'total_seizures_detected': det_sz,
            'macro_event_sens_mean_pct': round(float(np.mean(event_sens) * 100.0), 2),
            'pooled_fa_per_hour': round(float(tot_fa / tot_h), 2) if tot_h > 0 else 0.0,
            'macro_fa_per_hour_mean': round(float(np.mean(fa_hrs)), 2),
            'mean_detection_latency_sec': round(float(np.mean(lats)), 2) if len(lats) > 0 else None,
            'median_detection_latency_sec': round(float(np.median(lats)), 2) if len(lats) > 0 else None,
            'total_candidate_windows': tot_cand,
            'total_accepted_updates': tot_acc,
            'total_rejected_updates': tot_rej,
            'acceptance_rate_pct': round(float(tot_acc / tot_cand * 100.0), 2) if tot_cand > 0 else 0.0,
            'total_rollbacks': tot_rb
        })

    pd.DataFrame(summary_rows).to_csv(summary_csv, index=False)
    print(f"Unified summary updated: {summary_csv}")


def main():
    bench = CompleteSienaBenchmark(stride_sec=4.0)

    # Check already completed pairs
    results_csv = os.path.join(PROJECT_ROOT, "experiments", "metrics", "patient_wise_benchmark_results.csv")
    df_done = pd.read_csv(results_csv)
    done_pairs = set(zip(df_done['method'], df_done['patient_id']))

    all_patients = ["PN00", "PN01", "PN03", "PN05", "PN06", "PN07", "PN09", "PN10", "PN11", "PN12", "PN13", "PN14", "PN16", "PN17"]
    methods_to_run = ["E8_ProposedFull", "E4_NoRollback", "E5_NoDivergence", "E6_EntropyOnly", "E7_NoParamDelta"]

    for method in methods_to_run:
        rem_patients = [p for p in all_patients if (method, p) not in done_pairs]
        if not rem_patients:
            print(f"Method {method} already complete for all 14 patients. Skipping.")
            continue
        print(f"\n=======================================================")
        print(f"RUNNING {method} FOR PATIENTS ({len(rem_patients)}): {rem_patients}")
        print(f"=======================================================")
        bench.run_cohort_benchmark(
            methods=[method],
            patient_list=rem_patients
        )
        recompute_unified_summary()

    recompute_unified_summary()
    print("\nALL COHORT BENCHMARK EXPERIMENTS COMPLETED SUCCESSFULLY!")


if __name__ == '__main__':
    main()
