"""
Calibrated Gate-Wise Ablation Study (Reviewer Item 03 & Item 02).
Evaluates configurations A0..A7 on the calibrated CHB-MIT source checkpoint
across a 6-patient Siena subset (PN00, PN05, PN06, PN09, PN12, PN16; 22 clinical seizures, 45.21 hours):
  A0: Frozen Source
  A1: Entropy TTA (TENT)
  A2: Signal Quality Gate Only
  A3: Signal Quality + Shannon Entropy Margin [0.10, 0.45]
  A4: + Prediction Divergence Bound (|p* - p| <= 0.05)
  A5: + Parameter Drift Norm (||Delta theta||_2 <= 0.05)
  A6: + Prevalence Upper-Bound Prior (All 5 gates w/o Rollback)
  A7: Full Proposed Framework (All 5 gates + Rolling-Entropy Rollback)
"""

import os
import sys
import numpy as np
import pandas as pd

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from scripts.run_calibrated_cohort_benchmark import FastCalibratedBenchmark
from src.adaptation.chronological_runner import ReliabilityGatedAdapter


def run_ablation_config(bench, pid, cfg_name):
    model = bench._load_source_model()
    # Base permissive settings
    kw = dict(lr=1e-4, entropy_min=0.0, entropy_max=999.0, max_divergence=999.0, max_parameter_delta=999.0, device=str(bench.device))
    disable_quality = False
    disable_prior = True
    disable_rollback = True

    if cfg_name == "A2_QualityOnly":
        disable_quality = False
    elif cfg_name == "A3_QualityEntropy":
        kw['entropy_min'] = 0.10
        kw['entropy_max'] = 0.45
    elif cfg_name == "A4_PlusDivergence":
        kw['entropy_min'] = 0.10
        kw['entropy_max'] = 0.45
        kw['max_divergence'] = 0.05
    elif cfg_name == "A5_PlusDrift":
        kw['entropy_min'] = 0.10
        kw['entropy_max'] = 0.45
        kw['max_divergence'] = 0.05
        kw['max_parameter_delta'] = 0.05
    elif cfg_name == "A6_All5GatesNoRollback":
        kw['entropy_min'] = 0.10
        kw['entropy_max'] = 0.45
        kw['max_divergence'] = 0.05
        kw['max_parameter_delta'] = 0.05
        disable_prior = False
    else:
        raise ValueError(f"Unknown ablation config: {cfg_name}")

    adapter = ReliabilityGatedAdapter(model, **kw)
    if disable_prior:
        adapter.gate.max_positive_rate = 999.0
        adapter.gate.min_positive_rate = -1.0
    if disable_rollback:
        adapter.rollback_mgr.max_consecutive_rejections = 9999999
        adapter.rollback_mgr.max_entropy_explosion = 999.0

    preds = []
    acc, rej, rb = 0, 0, 0
    for w in bench.stream_patient_windows(pid):
        prob = adapter.predict(w['x'])
        qm = {'is_valid_quality': 1.0} if disable_quality else w['quality_metrics']
        info = adapter.adapt(w['x'], quality_metrics=qm)
        if info['updated']:
            acc += 1
        else:
            rej += 1
        if info.get('rollback_triggered', False):
            rb += 1
        preds.append({
            'patient_id': pid, 'recording_id': w['recording_id'],
            'start_sec': w['start_sec'], 'end_sec': w['end_sec'],
            'probability': prob, 'updated': info['updated']
        })

    met = bench._evaluate_patient_predictions(pid, preds)
    met.update({'config': cfg_name, 'total_windows': len(preds), 'accepted_updates': acc, 'rejected_updates': rej, 'rollbacks': rb})
    return met


def main():
    ckpt = os.path.join(PROJECT_ROOT, "models", "source_calibrated", "best_model.pt")
    bench = FastCalibratedBenchmark(source_ckpt=ckpt, stride_sec=4.0)
    patients = ["PN00", "PN05", "PN06", "PN09", "PN12", "PN16"]
    configs = ["A2_QualityOnly", "A3_QualityEntropy", "A4_PlusDivergence", "A5_PlusDrift", "A6_All5GatesNoRollback"]

    out_dir = os.path.join(PROJECT_ROOT, "experiments", "metrics")
    raw_csv = os.path.join(out_dir, "calibrated_ablation_patient_results.csv")
    sum_csv = os.path.join(out_dir, "calibrated_ablation_summary.csv")

    rows = []
    for cfg in configs:
        print(f"\n=== Running Ablation: {cfg} ===")
        for pid in patients:
            res = run_ablation_config(bench, pid, cfg)
            rows.append(res)
            print(f"  {pid}: AUROC={res['auroc']:.4f} | AUPRC={res['auprc']:.4f} | Spec={res['window_spec']:.4f} | EvSens={res['event_sens']*100:.1f}% ({res['detected_seizures']}/{res['total_seizures']}) | FA/h={res['fa_per_hour']:.2f} | Acc={res['accepted_updates']}/{res['total_windows']}")

    df_new = pd.DataFrame(rows)

    # Pull matching 6 patients for A0_Frozen, A1_TENT, A7_Full (E8_ProposedFull) from calibrated_patient_wise_results.csv
    df_all = pd.read_csv(os.path.join(out_dir, "calibrated_patient_wise_results.csv"))
    df_sub = df_all[df_all['patient_id'].isin(patients) & df_all['method'].isin(['E0_Frozen', 'E1_TENT', 'E8_ProposedFull'])].copy()
    map_names = {'E0_Frozen': 'A0_Frozen', 'E1_TENT': 'A1_EntropyTTA_TENT', 'E8_ProposedFull': 'A7_FullWithRollback'}
    df_sub['config'] = df_sub['method'].map(map_names)

    df_comb = pd.concat([df_sub, df_new], ignore_index=True)
    df_comb.to_csv(raw_csv, index=False)

    order = ["A0_Frozen", "A1_EntropyTTA_TENT", "A2_QualityOnly", "A3_QualityEntropy", "A4_PlusDivergence", "A5_PlusDrift", "A6_All5GatesNoRollback", "A7_FullWithRollback"]
    sum_rows = []
    for cfg in order:
        sub = df_comb[df_comb['config'] == cfg]
        if len(sub) == 0:
            continue
        det = int(sub['detected_seizures'].sum())
        tot = int(sub['total_seizures'].sum())
        tot_h = float(sub['total_duration_hours'].sum())
        fa_ev = int(sub['false_alarm_events'].sum())
        tot_w = int(sub['total_windows'].sum())
        tot_acc = int(sub['accepted_updates'].sum())
        sum_rows.append({
            'config': cfg,
            'macro_auroc': round(float(sub['auroc'].mean()), 4),
            'macro_auprc': round(float(sub['auprc'].mean()), 4),
            'macro_bal_acc': round(float(sub['balanced_acc'].mean()), 4),
            'macro_spec': round(float(sub['window_spec'].mean()), 4),
            'seizures_det': det,
            'seizures_tot': tot,
            'pooled_ev_sens_pct': round(det / tot * 100.0, 2),
            'pooled_fa_hr': round(fa_ev / tot_h, 2),
            'acceptance_pct': round(tot_acc / tot_w * 100.0, 2),
            'rollbacks': int(sub['rollbacks'].sum())
        })
    df_sum = pd.DataFrame(sum_rows)
    df_sum.to_csv(sum_csv, index=False)
    print("\nCALIBRATED GATE-WISE ABLATION SUMMARY (6 Patients, 22 Seizures, 45.21 Hours):")
    print(df_sum.to_string())


if __name__ == '__main__':
    main()
