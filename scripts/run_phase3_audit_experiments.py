"""
Phase 3 Audit Experiments (Option A: Audit / Negative-Results Study):
1. E2: Label-Free Prior-Correction & Alarm-Budget Baselines across all 14 Siena patients:
   - OnlineQuantile_5pct: causal 95th-percentile running threshold (zero labels, zero grad)
   - EM_LabelShift (Saerens et al., 2002): causal EM prior re-weighting (pi_S = 0.50)
   - BiasOnly_TTA: adapts ONLY the 1 scalar classifier bias parameter
2. E4: SzCORE-style 5-min event-capped scoring & FROC operating points (<=1 FA/hr, <=1 FA/24h)
3. E3: Per-gate rejection breakdown on representative Siena patients (PN00, PN05, PN06)
"""

import os
import sys
import time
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
from src.evaluation.event_metrics import merge_window_alarms, compute_event_metrics
from src.adaptation.chronological_runner import ReliabilityGatedAdapter
from src.adaptation.tent_adapter import binary_entropy


def score_szcore_capped(bench: FastCalibratedBenchmark, patient_id: str, predictions: list, prob_threshold: float = 0.5, max_event_sec: float = 300.0) -> dict:
    """SzCORE-style event scoring: splits continuous alarms >300s into 5-min segments."""
    rec_names = sorted(list(set(p['recording_id'] for p in predictions)))
    total_hours = sum(float(r['duration_hours']) for r in bench.recordings_by_patient[patient_id] if r['recording_id'] in rec_names)
    matched_sz, false_alarms, total_sz = 0, 0, 0
    for rec_name in rec_names:
        rec_preds = [p for p in predictions if p['recording_id'] == rec_name]
        true_szs = bench.ground_truth_events.get(rec_name, [])
        total_sz += len(true_szs)
        rec_dur_h = float([r['duration_hours'] for r in bench.recordings_by_patient[patient_id] if r['recording_id'] == rec_name][0])
        merged = merge_window_alarms(rec_preds, prob_threshold=prob_threshold, min_event_duration_sec=4.0, merge_tolerance_sec=10.0)
        # Split any alarm > max_event_sec into <=300s chunks
        capped = []
        for al in merged:
            st, en = al['onset_sec'], al['offset_sec']
            while st < en:
                seg_en = min(en, st + max_event_sec)
                capped.append({'onset_sec': st, 'offset_sec': seg_en, 'duration_sec': seg_en - st})
                st = seg_en
        ev = compute_event_metrics(capped, true_szs, rec_dur_h)
        matched_sz += ev['detected_events']
        false_alarms += ev['false_alarm_events']
    return {'detected_seizures': matched_sz, 'total_seizures': total_sz, 'false_alarm_events': false_alarms, 'total_hours': total_hours}


def run_online_quantile_and_em(bench: FastCalibratedBenchmark, patients: list, preds_by_patient: dict):
    print("\n>>> E2: OnlineQuantile_5pct & EM_LabelShift (Saerens 2002) across 14 patients <<<", flush=True)
    rows = []

    # 1. OnlineQuantile_5pct (causal 95th percentile over last 500 windows)
    oq_rows, oq_cap = [], []
    for pid in patients:
        hist = deque(maxlen=500)
        bin_preds = []
        for p in preds_by_patient[pid]:
            tau_t = float(np.quantile(hist, 0.95)) if len(hist) >= 50 else 0.50
            is_pos = 1.0 if p['probability'] >= tau_t else 0.0
            q_p = dict(p)
            q_p['probability'] = is_pos
            bin_preds.append(q_p)
            hist.append(p['probability'])
        m = evaluate_predictions_with_threshold(bench, pid, bin_preds, prob_threshold=0.5)
        # Restore continuous AUROC/AUPRC from frozen scores
        m_cont = evaluate_predictions_with_threshold(bench, pid, preds_by_patient[pid], prob_threshold=0.5)
        m['auroc'], m['auprc'] = m_cont['auroc'], m_cont['auprc']
        m['method'] = 'OnlineQuantile_5pct'
        oq_rows.append(m)
        oq_cap.append(score_szcore_capped(bench, pid, bin_preds, prob_threshold=0.5))

    df_oq = pd.DataFrame(oq_rows)
    df_oq_c = pd.DataFrame(oq_cap)
    p_tia = 100.0 * np.sum((1.0 - df_oq['window_spec']) * df_oq['neg_windows']) / np.sum(df_oq['neg_windows'])
    print(f"  OnlineQuantile_5pct: AUROC={df_oq['auroc'].mean():.4f} | WinSpec={df_oq['window_spec'].mean():.4f} | PooledTIA={p_tia:.2f}% | EvSens={100*df_oq['detected_seizures'].sum()/47:.2f}% ({df_oq['detected_seizures'].sum()}/47) | FA/hr={df_oq['false_alarm_events'].sum()/df_oq['total_hours'].sum():.2f} | SzCORE_FA/hr={df_oq_c['false_alarm_events'].sum()/df_oq_c['total_hours'].sum():.2f}", flush=True)
    rows.extend(oq_rows)

    # 2. EM_LabelShift (Saerens et al., 2002) with causal 500-window buffer (pi_S = 0.50)
    em_rows, em_cap = [], []
    pi_s = 0.50
    for pid in patients:
        hist = deque(maxlen=500)
        em_preds = []
        for p in preds_by_patient[pid]:
            prob = np.clip(p['probability'], 1e-6, 1.0 - 1e-6)
            if len(hist) >= 50:
                p_arr = np.array(hist, dtype=float)
                pi_t = 0.05
                for _ in range(10):
                    num = (pi_t / pi_s) * p_arr
                    den = num + ((1.0 - pi_t) / (1.0 - pi_s)) * (1.0 - p_arr)
                    pi_t = float(np.clip(np.mean(num / den), 1e-4, 0.99))
            else:
                pi_t = pi_s
            num_cur = (pi_t / pi_s) * prob
            den_cur = num_cur + ((1.0 - pi_t) / (1.0 - pi_s)) * (1.0 - prob)
            p_corr = float(num_cur / den_cur)
            em_p = dict(p)
            em_p['probability'] = p_corr
            em_preds.append(em_p)
            hist.append(prob)
        m = evaluate_predictions_with_threshold(bench, pid, em_preds, prob_threshold=0.5)
        m['method'] = 'EM_LabelShift'
        em_rows.append(m)
        em_cap.append(score_szcore_capped(bench, pid, em_preds, prob_threshold=0.5))

    df_em = pd.DataFrame(em_rows)
    df_em_c = pd.DataFrame(em_cap)
    p_tia_em = 100.0 * np.sum((1.0 - df_em['window_spec']) * df_em['neg_windows']) / np.sum(df_em['neg_windows'])
    print(f"  EM_LabelShift:       AUROC={df_em['auroc'].mean():.4f} | WinSpec={df_em['window_spec'].mean():.4f} | PooledTIA={p_tia_em:.2f}% | EvSens={100*df_em['detected_seizures'].sum()/47:.2f}% ({df_em['detected_seizures'].sum()}/47) | FA/hr={df_em['false_alarm_events'].sum()/df_em['total_hours'].sum():.2f} | SzCORE_FA/hr={df_em_c['false_alarm_events'].sum()/df_em_c['total_hours'].sum():.2f}", flush=True)
    rows.extend(em_rows)

    # 3. BiasOnly_TTA (adapts ONLY classifier[4].bias using Frozen logits + quality/entropy/prevalence)
    print("\n>>> E2: BiasOnly_TTA (1-parameter logit bias shift) across 14 patients <<<", flush=True)
    b_rows = []
    for pid in patients:
        bias_shift = 0.0
        lr_b = 1e-3
        recent_pos = deque(maxlen=50)
        b_preds = []
        for p in preds_by_patient[pid]:
            prob0 = np.clip(p['probability'], 1e-6, 1.0 - 1e-6)
            logit0 = float(np.log(prob0 / (1.0 - prob0)))
            prob_cur = float(1.0 / (1.0 + np.exp(-(logit0 + bias_shift))))
            b_p = dict(p)
            b_p['probability'] = prob_cur
            b_preds.append(b_p)

            recent_pos.append(1.0 if prob_cur >= 0.5 else 0.0)
            ent = -(prob_cur * np.log(np.clip(prob_cur, 1e-6, 1-1e-6)) + (1.0 - prob_cur) * np.log(np.clip(1.0 - prob_cur, 1e-6, 1-1e-6)))
            pos_rate = float(np.mean(recent_pos)) if len(recent_pos) >= 10 else 0.05
            if 0.10 <= ent <= 0.45 and 0.005 <= pos_rate <= 0.15:
                # dH/d(logit) = p*(1-p)*log((1-p)/p)
                grad = prob_cur * (1.0 - prob_cur) * np.log((1.0 - np.clip(prob_cur, 1e-6, 1-1e-6)) / np.clip(prob_cur, 1e-6, 1-1e-6))
                bias_shift -= lr_b * grad
        m = evaluate_predictions_with_threshold(bench, pid, b_preds, prob_threshold=0.5)
        m['method'] = 'BiasOnly_TTA'
        b_rows.append(m)

    df_b = pd.DataFrame(b_rows)
    p_tia_b = 100.0 * np.sum((1.0 - df_b['window_spec']) * df_b['neg_windows']) / np.sum(df_b['neg_windows'])
    print(f"  BiasOnly_TTA:        AUROC={df_b['auroc'].mean():.4f} | WinSpec={df_b['window_spec'].mean():.4f} | PooledTIA={p_tia_b:.2f}% | EvSens={100*df_b['detected_seizures'].sum()/47:.2f}% ({df_b['detected_seizures'].sum()}/47) | FA/hr={df_b['false_alarm_events'].sum()/df_b['total_hours'].sum():.2f}", flush=True)
    rows.extend(b_rows)

    pd.DataFrame(rows).to_csv(r"D:\EEG_Research\experiments\metrics\prior_shift_baselines_14patients.csv", index=False)

    # 4. E4: Frozen FROC sweep (including <=1 FA/hr operating point)
    print("\n>>> E4: Frozen FROC Sweep & <=1 FA/hr Operating Point <<<", flush=True)
    froc_rows = []
    for tau in [0.50, 0.70, 0.80, 0.90, 0.95, 0.98, 0.99, 0.9901, 0.995, 0.999, 0.9995]:
        t_rows = [evaluate_predictions_with_threshold(bench, pid, preds_by_patient[pid], prob_threshold=tau) for pid in patients]
        t_df = pd.DataFrame(t_rows)
        ev_sens = 100.0 * t_df['detected_seizures'].sum() / 47.0
        fa_hr = t_df['false_alarm_events'].sum() / t_df['total_hours'].sum()
        p_tia_t = 100.0 * np.sum((1.0 - t_df['window_spec']) * t_df['neg_windows']) / np.sum(t_df['neg_windows'])
        print(f"  tau={tau:.4f}: PooledTIA={p_tia_t:5.2f}% | EvSens={ev_sens:5.2f}% ({t_df['detected_seizures'].sum():2d}/47) | FA/hr={fa_hr:5.2f}", flush=True)
        froc_rows.append({'tau': tau, 'pooled_tia_pct': p_tia_t, 'ev_sens_pct': ev_sens, 'detected_seizures': int(t_df['detected_seizures'].sum()), 'fa_per_hour': fa_hr})
    pd.DataFrame(froc_rows).to_csv(r"D:\EEG_Research\experiments\metrics\frozen_froc_14patients.csv", index=False)


def run_per_gate_breakdown(bench: FastCalibratedBenchmark):
    print("\n>>> E3: Per-Gate Rejection Breakdown (PN00, PN05, PN06) <<<", flush=True)
    counts = {'total': 0, 'accepted': 0, 'quality': 0, 'entropy_low': 0, 'entropy_high': 0, 'divergence': 0, 'drift': 0, 'prevalence': 0, 'other': 0}
    for pid in ['PN00', 'PN05', 'PN06']:
        model = bench._load_source_model()
        adapter = ReliabilityGatedAdapter(model, lr=1e-4, entropy_min=0.10, entropy_max=0.45, max_divergence=0.05, max_parameter_delta=0.05, device=str(bench.device))
        for win in bench.stream_patient_windows(pid):
            _ = adapter.predict(win['x'])
            info = adapter.adapt(win['x'], quality_metrics=win['quality_metrics'])
            counts['total'] += 1
            if info.get('updated', False):
                counts['accepted'] += 1
            else:
                reason = info.get('decision_reason', '')
                if 'artifact' in reason:
                    counts['quality'] += 1
                if 'entropy_below' in reason:
                    counts['entropy_low'] += 1
                if 'entropy_exceeds' in reason:
                    counts['entropy_high'] += 1
                if 'divergence' in reason:
                    counts['divergence'] += 1
                if 'drift' in reason:
                    counts['drift'] += 1
                if 'prevalence' in reason or 'collapse' in reason or 'positive_rate' in reason:
                    counts['prevalence'] += 1
    print("  Per-gate counts (a window can trigger >1 gate):", counts, flush=True)
    pd.DataFrame([counts]).to_csv(r"D:\EEG_Research\experiments\metrics\per_gate_rejection_breakdown.csv", index=False)


def main():
    bench = FastCalibratedBenchmark(source_ckpt=r"D:\EEG_Research\models\source_calibrated\best_model.pt", stride_sec=4.0)
    patients = sorted(bench.recordings_by_patient.keys())
    preds_by_patient = collect_frozen_predictions(bench, patients)
    run_online_quantile_and_em(bench, patients, preds_by_patient)
    run_per_gate_breakdown(bench)


if __name__ == "__main__":
    main()
