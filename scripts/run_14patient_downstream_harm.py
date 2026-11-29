"""
Complete 14-Patient Prequential Downstream Counterfactual Harm Audit (Problem 2).
Evaluates E8_ProposedFull across ALL 14 Siena patients (41 recordings, 47 seizures)
at future horizon H=5 windows (20 seconds), reporting:
  - Patient-wise TN (harmful blocked), FP (harmful leaked), TP (beneficial accepted), FN (beneficial suppressed)
  - Seizure-window vs. Background-window update effects
  - Patient-level 95% bootstrap confidence intervals
"""

import os
import sys
import copy
import json
import time
import numpy as np
import pandas as pd
import torch

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from scripts.run_complete_siena_patientwise_benchmark import CompleteSienaBenchmark
from src.adaptation.chronological_runner import ReliabilityGatedAdapter


def bce_loss_scalar(prob: float, y: int, eps: float = 1e-6) -> float:
    p = min(max(prob, eps), 1.0 - eps)
    return -(y * np.log(p) + (1 - y) * np.log(1.0 - p))


def bootstrap_ci(vals, n_boot=10000, seed=42):
    rng = np.random.default_rng(seed)
    arr = np.asarray(vals, dtype=float)
    means = [np.mean(rng.choice(arr, size=len(arr), replace=True)) for _ in range(n_boot)]
    lo, hi = np.percentile(means, [2.5, 97.5])
    return round(float(lo), 2), round(float(hi), 2)


def main():
    ckpt = os.path.join(PROJECT_ROOT, "models", "source_calibrated", "best_model.pt")
    bench = CompleteSienaBenchmark(source_ckpt=ckpt, stride_sec=4.0)
    patients = ["PN00", "PN01", "PN03", "PN05", "PN06", "PN07", "PN09", "PN10", "PN11", "PN12", "PN13", "PN14", "PN16", "PN17"]
    horizon = 5
    sample_stride = 4  # Every 4th window across all 141 hours -> ~31,700 candidate evaluations

    out_dir = os.path.join(PROJECT_ROOT, "experiments", "metrics")
    os.makedirs(out_dir, exist_ok=True)
    patient_csv = os.path.join(out_dir, "harm_audit_14patients.csv")
    summary_json = os.path.join(out_dir, "harm_audit_14patients_summary.json")

    done_pids = set()
    if os.path.exists(patient_csv):
        done_pids = set(pd.read_csv(patient_csv)['patient_id'].tolist())

    for pid in patients:
        if pid in done_pids:
            print(f"Skipping {pid} (already audited).")
            continue

        t0 = time.time()
        win_list = []
        y_true = []
        for w in bench.stream_patient_windows(pid):
            win_list.append({
                'x': w['x'].cpu(),
                'recording_id': w['recording_id'],
                'start_sec': w['start_sec'],
                'end_sec': w['end_sec'],
                'quality_metrics': w['quality_metrics']
            })
            true_szs = bench.ground_truth_events.get(w['recording_id'], [])
            is_sz = 0
            for sz in true_szs:
                if max(0.0, min(w['end_sec'], sz['offset_sec']) - max(w['start_sec'], sz['onset_sec'])) / (w['end_sec'] - w['start_sec']) >= 0.5:
                    is_sz = 1
                    break
            y_true.append(is_sz)
        y_true = np.array(y_true, dtype=int)

        model = bench._load_source_model()
        adapter = ReliabilityGatedAdapter(
            model, lr=1e-4, entropy_min=0.10, entropy_max=0.45,
            max_divergence=0.05, max_parameter_delta=0.05, device=str(bench.device)
        )
        pre_model = copy.deepcopy(model).to(bench.device)
        pre_params = pre_model.get_adaptable_parameters()
        pre_model.eval()

        tn, fp, tp, fn = 0, 0, 0, 0
        sz_tn, sz_fp, sz_tp, sz_fn = 0, 0, 0, 0
        bg_tn, bg_fp, bg_tp, bg_fn = 0, 0, 0, 0
        deltas_acc, deltas_rej = [], []

        n_win = len(win_list)
        for t in range(n_win - horizon):
            for pp, pi in zip(pre_params, adapter.incumbent_adaptable):
                pp.data.copy_(pi.data)

            x_t = win_list[t]['x'].to(bench.device)
            _ = adapter.predict(x_t)
            info = adapter.adapt(x_t, quality_metrics=win_list[t]['quality_metrics'])
            accepted = info['updated']

            if t % sample_stride == 0:
                x_fut = torch.cat([win_list[t + k]['x'] for k in range(1, horizon + 1)], dim=0).to(bench.device)
                y_fut = y_true[t + 1: t + 1 + horizon]
                has_seizure_fut = (int(np.sum(y_fut)) > 0) or (int(y_true[t]) == 1)

                adapter.candidate_model.eval()
                with torch.no_grad():
                    p_inc = pre_model.predict_proba(x_fut).squeeze(-1).cpu().numpy()
                    p_cand = adapter.candidate_model.predict_proba(x_fut).squeeze(-1).cpu().numpy()

                l_inc = float(np.mean([bce_loss_scalar(float(p_inc[k]), int(y_fut[k])) for k in range(horizon)]))
                l_cand = float(np.mean([bce_loss_scalar(float(p_cand[k]), int(y_fut[k])) for k in range(horizon)]))
                delta = l_cand - l_inc
                is_harm = delta > 0.0

                if accepted:
                    deltas_acc.append(delta)
                    if is_harm:
                        fp += 1
                        if has_seizure_fut: sz_fp += 1
                        else: bg_fp += 1
                    else:
                        tp += 1
                        if has_seizure_fut: sz_tp += 1
                        else: bg_tp += 1
                else:
                    deltas_rej.append(delta)
                    if is_harm:
                        tn += 1
                        if has_seizure_fut: sz_tn += 1
                        else: bg_tn += 1
                    else:
                        fn += 1
                        if has_seizure_fut: sz_fn += 1
                        else: bg_fn += 1

        tot_harm = tn + fp
        tot_ben = tp + fn
        rej_rate = (tn / tot_harm * 100.0) if tot_harm > 0 else 100.0
        prec = (tp / (tp + fp) * 100.0) if (tp + fp) > 0 else 0.0
        row = {
            'patient_id': pid,
            'sampled_candidates': tn + fp + tp + fn,
            'harmful_blocked_TN': tn,
            'harmful_leaked_FP': fp,
            'beneficial_accepted_TP': tp,
            'beneficial_suppressed_FN': fn,
            'harm_rejection_rate_pct': round(rej_rate, 2),
            'gate_precision_pct': round(prec, 2),
            'seizure_harm_blocked': sz_tn,
            'seizure_harm_leaked': sz_fp,
            'seizure_ben_accepted': sz_tp,
            'seizure_ben_suppressed': sz_fn,
            'bg_harm_blocked': bg_tn,
            'bg_harm_leaked': bg_fp,
            'bg_ben_accepted': bg_tp,
            'bg_ben_suppressed': bg_fn,
            'mean_delta_acc': round(float(np.mean(deltas_acc)), 6) if deltas_acc else 0.0,
            'mean_delta_rej': round(float(np.mean(deltas_rej)), 6) if deltas_rej else 0.0,
            'elapsed_sec': round(time.time() - t0, 1)
        }
        write_hdr = not os.path.exists(patient_csv)
        pd.DataFrame([row]).to_csv(patient_csv, mode='a' if not write_hdr else 'w', header=write_hdr, index=False)
        print(f"  {pid} ({row['elapsed_sec']}s): Sampled={row['sampled_candidates']} | HarmRej={rej_rate:.2f}% ({tn}/{tot_harm}) | Prec={prec:.2f}% | SzHarmLeak={sz_fp}")

    # Aggregate 14-patient summary + CIs
    df = pd.read_csv(patient_csv)
    tot_tn = int(df['harmful_blocked_TN'].sum())
    tot_fp = int(df['harmful_leaked_FP'].sum())
    tot_tp = int(df['beneficial_accepted_TP'].sum())
    tot_fn = int(df['beneficial_suppressed_FN'].sum())

    summary = {
        'patients_evaluated': len(df),
        'total_candidates_sampled': int(df['sampled_candidates'].sum()),
        'pooled_harmful_blocked_TN': tot_tn,
        'pooled_harmful_leaked_FP': tot_fp,
        'pooled_beneficial_accepted_TP': tot_tp,
        'pooled_beneficial_suppressed_FN': tot_fn,
        'pooled_harm_rejection_rate_pct': round(tot_tn / (tot_tn + tot_fp) * 100.0, 2),
        'pooled_harm_leakage_rate_pct': round(tot_fp / (tot_tn + tot_fp) * 100.0, 2),
        'pooled_gate_precision_pct': round(tot_tp / (tot_tp + tot_fp) * 100.0, 2),
        'macro_harm_rejection_mean_pct': round(float(df['harm_rejection_rate_pct'].mean()), 2),
        'macro_harm_rejection_ci95': bootstrap_ci(df['harm_rejection_rate_pct'].values),
        'macro_gate_precision_mean_pct': round(float(df['gate_precision_pct'].mean()), 2),
        'macro_gate_precision_ci95': bootstrap_ci(df['gate_precision_pct'].values),
        'seizure_context_harm_blocked': int(df['seizure_harm_blocked'].sum()),
        'seizure_context_harm_leaked': int(df['seizure_harm_leaked'].sum()),
        'bg_context_harm_blocked': int(df['bg_harm_blocked'].sum()),
        'bg_context_harm_leaked': int(df['bg_harm_leaked'].sum())
    }
    with open(summary_json, 'w', encoding='utf-8') as f:
        json.dump(summary, f, indent=2)
    print("\n14-PATIENT PREQUENTIAL HARM AUDIT COMPLETE:")
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
