"""
Runs:
1. OnlineQuantile budget sweep (1%, 2%, 5%, 10%) across all 14 Siena patients.
2. Exact BiasOnly_TTA update rate across all 14 Siena patients.
3. Exact per-gate rejection breakdown & mean logit shift (Full 5-Gate vs. Frozen)
   on PN00, PN05, PN06 using the exact 'reason' key from ReliabilityGatedAdapter.
"""

import os
import sys
from collections import deque
import numpy as np
import pandas as pd
import torch

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from scripts.run_calibrated_cohort_benchmark import FastCalibratedBenchmark
from scripts.run_eata_sar_and_matched_frozen import collect_frozen_predictions
from scripts.run_expanded_baselines_14patients import evaluate_predictions_with_threshold
from src.adaptation.chronological_runner import ReliabilityGatedAdapter


def main():
    bench = FastCalibratedBenchmark(source_ckpt=r"D:\EEG_Research\models\source_calibrated\best_model.pt", stride_sec=4.0)
    patients = sorted(bench.recordings_by_patient.keys())
    preds_by_patient = collect_frozen_predictions(bench, patients)

    # 1. OnlineQuantile budget sweep (1%, 2%, 5%, 10%)
    print("\n>>> OnlineQuantile Budget Sweep (1%, 2%, 5%, 10%) <<<", flush=True)
    sweep_rows = []
    for budget_pct in [1.0, 2.0, 5.0, 10.0]:
        q_level = 1.0 - (budget_pct / 100.0)
        p_rows = []
        for pid in patients:
            hist = deque(maxlen=500)
            bin_preds = []
            for p in preds_by_patient[pid]:
                tau_t = float(np.quantile(hist, q_level)) if len(hist) >= 50 else 0.50
                q_p = dict(p)
                q_p['probability'] = 1.0 if p['probability'] >= tau_t else 0.0
                bin_preds.append(q_p)
                hist.append(p['probability'])
            m = evaluate_predictions_with_threshold(bench, pid, bin_preds, prob_threshold=0.5)
            p_rows.append(m)
        df = pd.DataFrame(p_rows)
        p_tia = 100.0 * np.sum((1.0 - df['window_spec']) * df['neg_windows']) / np.sum(df['neg_windows'])
        ev_sens = 100.0 * df['detected_seizures'].sum() / 47.0
        fa_hr = df['false_alarm_events'].sum() / df['total_hours'].sum()
        print(f"  Budget={budget_pct:4.1f}% (q={q_level:.2f}): PooledTIA={p_tia:5.2f}% | WinSpec={df['window_spec'].mean():.4f} | EvSens={ev_sens:5.2f}% ({df['detected_seizures'].sum()}/47) | FA/hr={fa_hr:5.2f}", flush=True)
        sweep_rows.append({'budget_pct': budget_pct, 'q_level': q_level, 'pooled_tia_pct': p_tia, 'win_spec': float(df['window_spec'].mean()), 'ev_sens_pct': ev_sens, 'detected_seizures': int(df['detected_seizures'].sum()), 'fa_per_hour': fa_hr})
    pd.DataFrame(sweep_rows).to_csv(r"D:\EEG_Research\experiments\metrics\online_quantile_budget_sweep.csv", index=False)

    # 2. Exact BiasOnly_TTA update rate
    tot_w, tot_upd = 0, 0
    for pid in patients:
        bias_shift = 0.0
        recent_pos = deque(maxlen=50)
        for p in preds_by_patient[pid]:
            prob0 = np.clip(p['probability'], 1e-6, 1.0 - 1e-6)
            logit0 = float(np.log(prob0 / (1.0 - prob0)))
            prob_cur = float(1.0 / (1.0 + np.exp(-(logit0 + bias_shift))))
            recent_pos.append(1.0 if prob_cur >= 0.5 else 0.0)
            ent = -(prob_cur * np.log(np.clip(prob_cur, 1e-6, 1-1e-6)) + (1.0 - prob_cur) * np.log(np.clip(1.0 - prob_cur, 1e-6, 1-1e-6)))
            pos_rate = float(np.mean(recent_pos)) if len(recent_pos) >= 10 else 0.05
            tot_w += 1
            if 0.10 <= ent <= 0.45 and 0.005 <= pos_rate <= 0.15:
                grad = prob_cur * (1.0 - prob_cur) * np.log((1.0 - np.clip(prob_cur, 1e-6, 1-1e-6)) / np.clip(prob_cur, 1e-6, 1-1e-6))
                bias_shift -= 1e-3 * grad
                tot_upd += 1
    print(f"\nBiasOnly_TTA exact update rate: {tot_upd}/{tot_w} = {100.0*tot_upd/tot_w:.2f}%", flush=True)

    # 3. Exact Per-Gate Rejection Breakdown + Logit Shift on PN00, PN05, PN06
    print("\n>>> Exact Per-Gate Rejection Breakdown & Logit Shift (PN00, PN05, PN06) <<<", flush=True)
    counts = {'total': 0, 'accepted': 0, 'quality': 0, 'entropy_low': 0, 'entropy_high': 0, 'divergence': 0, 'drift': 0, 'prevalence_low': 0, 'prevalence_high': 0}
    logit_shifts = {}
    for pid in ['PN00', 'PN05', 'PN06']:
        model = bench._load_source_model()
        adapter = ReliabilityGatedAdapter(model, lr=1e-4, entropy_min=0.10, entropy_max=0.45, max_divergence=0.05, max_parameter_delta=0.05, device=str(bench.device))
        f_probs = [p['probability'] for p in preds_by_patient[pid]]
        diffs = []
        for idx, win in enumerate(bench.stream_patient_windows(pid)):
            prob_a = adapter.predict(win['x'])
            p_a = np.clip(prob_a, 1e-6, 1.0 - 1e-6)
            p_f = np.clip(f_probs[idx], 1e-6, 1.0 - 1e-6)
            diffs.append(float(np.log(p_a / (1 - p_a)) - np.log(p_f / (1 - p_f))))

            info = adapter.adapt(win['x'], quality_metrics=win['quality_metrics'])
            counts['total'] += 1
            if info.get('updated', False):
                counts['accepted'] += 1
            else:
                reason = info.get('reason', '')
                if 'artifact' in reason: counts['quality'] += 1
                if 'entropy_below' in reason: counts['entropy_low'] += 1
                if 'entropy_exceeds' in reason: counts['entropy_high'] += 1
                if 'divergence' in reason: counts['divergence'] += 1
                if 'parameter_delta' in reason: counts['drift'] += 1
                if 'class_collapse' in reason: counts['prevalence_low'] += 1
                if 'class_prior_exceeds' in reason: counts['prevalence_high'] += 1
        logit_shifts[pid] = float(np.mean(diffs))
        print(f"  [{pid}] Mean Logit Shift (Full 5-Gate - Frozen) = {logit_shifts[pid]:+.4f}", flush=True)

    print("  Per-gate rejection counts:", counts, flush=True)
    counts['bias_only_upd_pct'] = 100.0 * tot_upd / tot_w
    pd.DataFrame([counts]).to_csv(r"D:\EEG_Research\experiments\metrics\per_gate_rejection_breakdown.csv", index=False)


if __name__ == "__main__":
    main()
