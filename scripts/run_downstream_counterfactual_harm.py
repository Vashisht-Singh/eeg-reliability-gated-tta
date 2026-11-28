"""
Downstream Prequential Counterfactual Harm, Secondary Cross-Patient Streaming,
and Alarm Post-Processing Evaluation (Parts D, I, J).

1. Prequential Downstream Harm (Offline Post-Hoc):
   Evaluates candidate updates on future windows t+1..t+H (H=5 windows = 20s horizon),
   never on the training window t itself. Strictly isolated from online adaptation.
2. Secondary Continuous Cross-Patient Streaming:
   Streams PN00 -> PN05 -> PN06 -> PN12 sequentially WITHOUT resetting parameters,
   quantifying distribution-shift shock at patient transitions vs patient-wise reset.
3. Label-Free Alarm Post-Processing:
   Evaluates 4s (1-win), 8s (2-win), and 12s (3-win) minimum consecutive alarm durations.
"""

import os
import sys
import copy
import json
import time
import numpy as np
import torch
import torch.nn as nn

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from scripts.run_complete_siena_patientwise_benchmark import CompleteSienaBenchmark
from src.adaptation.chronological_runner import ReliabilityGatedAdapter
from src.evaluation.event_metrics import merge_window_alarms, compute_event_metrics


def build_window_gt(bench: CompleteSienaBenchmark, patient_id: str, windows_meta: list) -> np.ndarray:
    y_true = []
    for w in windows_meta:
        true_szs = bench.ground_truth_events.get(w['recording_id'], [])
        w_start, w_end = w['start_sec'], w['end_sec']
        is_sz = 0
        for sz in true_szs:
            overlap = max(0.0, min(w_end, sz['offset_sec']) - max(w_start, sz['onset_sec']))
            if overlap / (w_end - w_start) >= 0.5:
                is_sz = 1
                break
        y_true.append(is_sz)
    return np.array(y_true, dtype=int)


def bce_loss_scalar(prob: float, y: int, eps: float = 1e-6) -> float:
    p = min(max(prob, eps), 1.0 - eps)
    return -(y * np.log(p) + (1 - y) * np.log(1.0 - p))


def run_downstream_harm_experiment(bench: CompleteSienaBenchmark, patients=("PN00", "PN05", "PN06", "PN12"), horizon: int = 5):
    print("\n" + "=" * 80)
    print(f"PART J: DOWNSTREAM PREQUENTIAL COUNTERFACTUAL HARM (H={horizon} future windows)")
    print("=" * 80)

    tn_harm_blocked, fp_harm_leaked, tp_ben_accepted, fn_ben_suppressed = 0, 0, 0, 0
    loss_deltas_accepted, loss_deltas_rejected = [], []

    for pid in patients:
        win_list = []
        for w in bench.stream_patient_windows(pid):
            win_list.append({
                'x': w['x'].cpu(),
                'recording_id': w['recording_id'],
                'start_sec': w['start_sec'],
                'end_sec': w['end_sec'],
                'quality_metrics': w['quality_metrics']
            })
        y_true = build_window_gt(bench, pid, win_list)

        model = bench._load_source_model()
        adapter = ReliabilityGatedAdapter(
            model, lr=1e-4, entropy_min=0.10, entropy_max=0.45,
            max_divergence=0.05, max_parameter_delta=0.05, device=str(bench.device)
        )
        # Keep a reference copy for pre-update evaluation
        pre_model = copy.deepcopy(model).to(bench.device)
        pre_params = pre_model.get_adaptable_parameters()
        pre_model.eval()

        n_win = len(win_list)
        for t in range(0, n_win - horizon):
            # Save pre-step incumbent weights
            for pp, pi in zip(pre_params, adapter.incumbent_adaptable):
                pp.data.copy_(pi.data)

            x_t = win_list[t]['x'].to(bench.device)
            _ = adapter.predict(x_t)
            adapt_info = adapter.adapt(x_t, quality_metrics=win_list[t]['quality_metrics'])
            accepted = adapt_info['updated']

            # Sample every 3rd window across stream for exact H=5 future horizon counterfactual
            if t % 3 == 0:
                x_fut = torch.cat([win_list[t + k]['x'] for k in range(1, horizon + 1)], dim=0).to(bench.device)
                y_fut = y_true[t + 1: t + 1 + horizon]

                adapter.candidate_model.eval()
                with torch.no_grad():
                    p_inc_fut = pre_model.predict_proba(x_fut).squeeze(-1).cpu().numpy()
                    p_cand_fut = adapter.candidate_model.predict_proba(x_fut).squeeze(-1).cpu().numpy()

                loss_inc = float(np.mean([bce_loss_scalar(float(p_inc_fut[k]), int(y_fut[k])) for k in range(horizon)]))
                loss_cand = float(np.mean([bce_loss_scalar(float(p_cand_fut[k]), int(y_fut[k])) for k in range(horizon)]))
                delta_loss = loss_cand - loss_inc  # >0 = harmful

                is_harmful = (delta_loss > 0.0)
                if accepted:
                    loss_deltas_accepted.append(delta_loss)
                    if is_harmful:
                        fp_harm_leaked += 1
                    else:
                        tp_ben_accepted += 1
                else:
                    loss_deltas_rejected.append(delta_loss)
                    if is_harmful:
                        tn_harm_blocked += 1
                    else:
                        fn_ben_suppressed += 1

    total_eval = tn_harm_blocked + fp_harm_leaked + tp_ben_accepted + fn_ben_suppressed
    total_harmful = tn_harm_blocked + fp_harm_leaked
    total_beneficial = tp_ben_accepted + fn_ben_suppressed
    harm_rej_rate = (tn_harm_blocked / total_harmful * 100.0) if total_harmful > 0 else 0.0
    harm_leak_rate = (fp_harm_leaked / total_harmful * 100.0) if total_harmful > 0 else 0.0
    gate_prec = (tp_ben_accepted / (tp_ben_accepted + fp_harm_leaked) * 100.0) if (tp_ben_accepted + fp_harm_leaked) > 0 else 0.0
    ben_acc_rate = (tp_ben_accepted / total_beneficial * 100.0) if total_beneficial > 0 else 0.0

    harm_report = {
        'patients_evaluated': list(patients),
        'future_horizon_windows': horizon,
        'future_horizon_sec': horizon * 4.0,
        'total_candidates_sampled': total_eval,
        'total_harmful_candidates': total_harmful,
        'total_beneficial_candidates': total_beneficial,
        'harmful_blocked_TN': tn_harm_blocked,
        'harmful_leaked_FP': fp_harm_leaked,
        'beneficial_accepted_TP': tp_ben_accepted,
        'beneficial_suppressed_FN': fn_ben_suppressed,
        'harmful_rejection_rate_pct': round(harm_rej_rate, 2),
        'harmful_leakage_rate_pct': round(harm_leak_rate, 2),
        'beneficial_acceptance_rate_pct': round(ben_acc_rate, 2),
        'gate_precision_pct': round(gate_prec, 2),
        'mean_future_loss_delta_accepted': round(float(np.mean(loss_deltas_accepted)), 6) if loss_deltas_accepted else 0.0,
        'mean_future_loss_delta_rejected': round(float(np.mean(loss_deltas_rejected)), 6) if loss_deltas_rejected else 0.0
    }
    print("\nDownstream Counterfactual Harm Summary:")
    for k, v in harm_report.items():
        print(f"  {k}: {v}")
    return harm_report


def run_secondary_continuous_stream(bench: CompleteSienaBenchmark, patients=("PN00", "PN05", "PN06", "PN12")):
    print("\n" + "=" * 80)
    print("PART D (ITEM 7): SECONDARY CONTINUOUS CROSS-PATIENT STREAMING (NO RESET)")
    print("=" * 80)

    model = bench._load_source_model()
    adapter = ReliabilityGatedAdapter(
        model, lr=1e-4, entropy_min=0.10, entropy_max=0.45,
        max_divergence=0.05, max_parameter_delta=0.05, device=str(bench.device)
    )

    per_patient_continuous = []
    for pid in patients:
        preds = []
        acc_before = adapter.stats['accepted_updates']
        rb_before = adapter.stats['rollbacks']
        for win in bench.stream_patient_windows(pid):
            prob, info = adapter.step(win['x'], timestamp=win['start_sec'])
            preds.append({
                'patient_id': pid,
                'recording_id': win['recording_id'],
                'start_sec': win['start_sec'],
                'end_sec': win['end_sec'],
                'probability': prob,
                'updated': info.get('updated', False)
            })
        res = bench._evaluate_patient_predictions(pid, preds)
        res['accepted_in_segment'] = adapter.stats['accepted_updates'] - acc_before
        res['rollbacks_in_segment'] = adapter.stats['rollbacks'] - rb_before
        per_patient_continuous.append(res)
        print(f"  Continuous -> {pid}: AUROC={res['auroc']:.4f} | AUPRC={res['auprc']:.4f} | EvSens={res['event_sens']*100:.1f}% ({res['detected_seizures']}/{res['total_seizures']}) | FA/h={res['fa_per_hour']:.2f} | Acc={res['accepted_in_segment']} | RB={res['rollbacks_in_segment']}")

    return per_patient_continuous


def run_alarm_postproc_study(bench: CompleteSienaBenchmark, patients=("PN00", "PN05", "PN06", "PN12")):
    print("\n" + "=" * 80)
    print("PART I (ITEM 16): LABEL-FREE ALARM POST-PROCESSING STUDY (E0_Frozen)")
    print("=" * 80)
    model = bench._load_source_model()
    model.eval()

    all_preds_by_rec = {}
    all_recs_meta = {}
    for pid in patients:
        for rec in bench.recordings_by_patient[pid]:
            all_recs_meta[rec['recording_id']] = rec
        for win in bench.stream_patient_windows(pid):
            with torch.no_grad():
                p = float(model.predict_proba(win['x']).item())
            all_preds_by_rec.setdefault(win['recording_id'], []).append({
                'patient_id': pid, 'recording_id': win['recording_id'],
                'start_sec': win['start_sec'], 'end_sec': win['end_sec'],
                'probability': p
            })

    total_h = sum(float(r['duration_hours']) for r in all_recs_meta.values())
    postproc_results = []
    for min_dur in [4.0, 8.0, 12.0, 16.0]:
        det_sz, tot_sz, tot_fa = 0, 0, 0
        lats = []
        for rec_name, preds in all_preds_by_rec.items():
            true_szs = bench.ground_truth_events.get(rec_name, [])
            rec_h = float(all_recs_meta[rec_name]['duration_hours'])
            alarms = merge_window_alarms(preds, prob_threshold=0.5, min_event_duration_sec=min_dur, merge_tolerance_sec=10.0)
            met = compute_event_metrics(alarms, true_szs, rec_h)
            det_sz += met['detected_events']
            tot_sz += met['total_true_events']
            tot_fa += met['false_alarm_events']
            if met['detected_events'] > 0:
                lats.append(met['mean_latency_sec'])

        row = {
            'min_alarm_duration_sec': min_dur,
            'consecutive_windows_at_4s': int(min_dur / 4.0),
            'seizures_detected': det_sz,
            'total_seizures': tot_sz,
            'event_sensitivity_pct': round(det_sz / tot_sz * 100.0, 2) if tot_sz > 0 else 0.0,
            'false_alarms_total': tot_fa,
            'fa_per_hour': round(tot_fa / total_h, 2),
            'mean_latency_sec': round(float(np.mean(lats)), 2) if lats else None
        }
        postproc_results.append(row)
        print(f"  MinDur={min_dur:4.1f}s ({int(min_dur/4)} win): EvSens={row['event_sensitivity_pct']:5.1f}% ({det_sz}/{tot_sz}) | FA/h={row['fa_per_hour']:5.2f} | Lat={row['mean_latency_sec']}s")

    return postproc_results


def main():
    ckpt = os.path.join(PROJECT_ROOT, "models", "source_calibrated", "best_model.pt")
    bench = CompleteSienaBenchmark(source_ckpt=ckpt, stride_sec=4.0)

    harm_report = run_downstream_harm_experiment(bench, patients=("PN00", "PN05", "PN06", "PN12"), horizon=5)
    cont_results = run_secondary_continuous_stream(bench, patients=("PN00", "PN05", "PN06", "PN12"))
    postproc_results = run_alarm_postproc_study(bench, patients=("PN00", "PN05", "PN06", "PN12"))

    out_path = os.path.join(PROJECT_ROOT, "experiments", "metrics", "complete_siena_safety_and_harm_report.json")
    with open(out_path, 'w', encoding='utf-8') as f:
        json.dump({
            'downstream_counterfactual_harm': harm_report,
            'secondary_continuous_stream': cont_results,
            'alarm_postprocessing_study': postproc_results
        }, f, indent=2)
    print(f"\nSaved complete safety, continuous stream, and postprocessing report to: {out_path}")


if __name__ == '__main__':
    main()
