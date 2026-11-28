"""
Secondary Experiment (Part D, Item 7) & Alarm Post-Processing Investigation (Part I, Item 16).
1. Continuous Cross-Patient Streaming (PN00 -> PN05 -> PN06 -> PN12, no reset at patient boundary)
   vs Patient-Wise Independent Reset.
2. Alarm Post-Processing (2-window / 8s consecutive-positive persistence rule, selected label-free)
   evaluated on E0_Frozen and E8_ProposedFull across the 4-patient stream.
"""

import os
import sys
import json
import time
import numpy as np
import torch

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from scripts.run_complete_siena_patientwise_benchmark import CompleteSienaBenchmark
from src.adaptation.chronological_runner import ReliabilityGatedAdapter
from src.evaluation.event_metrics import merge_window_alarms, compute_event_metrics


def run_secondary_cross_patient_stream():
    ckpt = os.path.join(PROJECT_ROOT, "models", "source_calibrated", "best_model.pt")
    bench = CompleteSienaBenchmark(source_ckpt=ckpt, stride_sec=4.0)
    stream_patients = ["PN00", "PN05", "PN06", "PN12"]

    # 1. Continuous Cross-Patient Streaming (NO reset between patients)
    model = bench._load_source_model()
    adapter = ReliabilityGatedAdapter(
        model, lr=1e-4, entropy_min=0.10, entropy_max=0.45,
        max_divergence=0.05, max_parameter_delta=0.05, device=str(bench.device)
    )

    continuous_results = []
    for pid in stream_patients:
        preds = []
        acc, rej, rb = 0, 0, 0
        for win in bench.stream_patient_windows(pid):
            prob, info = adapter.step(win['x'], timestamp=win['start_sec'])
            if info.get('updated', False):
                acc += 1
            else:
                rej += 1
            if info.get('rollback_triggered', False):
                rb += 1
            preds.append({
                'patient_id': pid, 'recording_id': win['recording_id'],
                'start_sec': win['start_sec'], 'end_sec': win['end_sec'],
                'probability': prob, 'updated': info.get('updated', False)
            })
        ev = bench._evaluate_patient_predictions(pid, preds)
        ev['accepted_updates'] = acc
        ev['rejected_updates'] = rej
        ev['rollbacks'] = rb
        ev['protocol'] = 'Continuous_Cross_Patient'
        continuous_results.append(ev)
        print(f"[Continuous Stream] {pid}: AUROC={ev['auroc']:.4f}, AUPRC={ev['auprc']:.4f}, EvSens={ev['event_sens']*100:.1f}%, FA/h={ev['fa_per_hour']:.2f}, Acc={acc}, RB={rb}")

        # Also evaluate 2-window (8s) persistence post-processing on this patient's predictions
        rec_names = sorted(list(set(p['recording_id'] for p in preds)))
        tot_h = ev['total_duration_hours']
        det_8s, fa_8s = 0, 0
        for rn in rec_names:
            rp = [p for p in preds if p['recording_id'] == rn]
            szs = bench.ground_truth_events.get(rn, [])
            alarms_8s = merge_window_alarms(rp, prob_threshold=0.5, min_event_duration_sec=8.0, merge_tolerance_sec=10.0)
            m8 = compute_event_metrics(alarms_8s, szs, tot_h)
            det_8s += m8['detected_events']
            fa_8s += m8['false_alarm_events']
        ev['fa_per_hour_8s_persist'] = round(fa_8s / max(1e-4, tot_h), 2)
        ev['event_sens_8s_persist'] = round(det_8s / max(1, ev['total_seizures']) * 100.0, 2)

    # 2. Also test 8s persistence on E0_Frozen for the same 4 patients
    frozen_8s = []
    for pid in stream_patients:
        m_f = bench._load_source_model()
        m_f.eval()
        preds_f = []
        for win in bench.stream_patient_windows(pid):
            with torch.no_grad():
                pr = float(m_f.predict_proba(win['x']).item())
            preds_f.append({
                'patient_id': pid, 'recording_id': win['recording_id'],
                'start_sec': win['start_sec'], 'end_sec': win['end_sec'],
                'probability': pr, 'updated': False
            })
        ev_f = bench._evaluate_patient_predictions(pid, preds_f)
        rec_names = sorted(list(set(p['recording_id'] for p in preds_f)))
        tot_h = ev_f['total_duration_hours']
        det_8s, fa_8s = 0, 0
        for rn in rec_names:
            rp = [p for p in preds_f if p['recording_id'] == rn]
            szs = bench.ground_truth_events.get(rn, [])
            alarms_8s = merge_window_alarms(rp, prob_threshold=0.5, min_event_duration_sec=8.0, merge_tolerance_sec=10.0)
            m8 = compute_event_metrics(alarms_8s, szs, tot_h)
            det_8s += m8['detected_events']
            fa_8s += m8['false_alarm_events']
        frozen_8s.append({
            'patient_id': pid,
            'fa_per_hour_4s': round(ev_f['fa_per_hour'], 2),
            'fa_per_hour_8s_persist': round(fa_8s / max(1e-4, tot_h), 2),
            'event_sens_4s': round(ev_f['event_sens'] * 100.0, 2),
            'event_sens_8s_persist': round(det_8s / max(1, ev_f['total_seizures']) * 100.0, 2)
        })

    out = {
        'continuous_cross_patient_stream': continuous_results,
        'frozen_alarm_persistence_comparison': frozen_8s
    }
    out_path = os.path.join(PROJECT_ROOT, "experiments", "metrics", "secondary_streaming_and_postproc_report.json")
    with open(out_path, 'w', encoding='utf-8') as f:
        json.dump(out, f, indent=2)
    print(f"Saved secondary & post-processing report: {out_path}")


if __name__ == '__main__':
    run_secondary_cross_patient_stream()
