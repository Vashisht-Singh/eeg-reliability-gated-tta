"""
Fair 4-Way 8-Second Persistence Comparison, Calibration (ECE/Brier), and Common-Seizure Latency
Across All 14 Siena Patients (41 Recordings, 141.02 Hours, 47 Seizures) on Calibrated Source Model.
"""

import os
import sys
import json
import time
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import brier_score_loss

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from scripts.run_calibrated_cohort_benchmark import FastCalibratedBenchmark
from src.adaptation.chronological_runner import ReliabilityGatedAdapter
from src.data.edf_loader import IncrementalEDFLoader
from src.data.channel_mapper import ChannelMapper
from src.evaluation.event_metrics import merge_window_alarms, compute_event_metrics


def compute_ece(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> float:
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y_true)
    for i in range(n_bins):
        mask = (y_prob >= bins[i]) & (y_prob < bins[i + 1] if i < n_bins - 1 else y_prob <= bins[i + 1])
        if np.any(mask):
            acc = float(np.mean(y_true[mask]))
            conf = float(np.mean(y_prob[mask]))
            ece += (np.sum(mask) / n) * abs(acc - conf)
    return float(ece)


def eval_predictions_full(bench, pid, preds):
    """Compute calibration + 4s & 8s persistence event metrics + per-seizure outcomes."""
    rec_names = sorted(list(set(p['recording_id'] for p in preds)))
    y_true, y_prob = [], []
    for rec_name in rec_names:
        true_szs = bench.ground_truth_events.get(rec_name, [])
        for p in [x for x in preds if x['recording_id'] == rec_name]:
            w_s, w_e = p['start_sec'], p['end_sec']
            is_sz = 0
            for sz in true_szs:
                if max(0.0, min(w_e, sz['offset_sec']) - max(w_s, sz['onset_sec'])) / (w_e - w_s) >= 0.5:
                    is_sz = 1
                    break
            y_true.append(is_sz)
            y_prob.append(p['probability'])
    y_true = np.array(y_true, dtype=int)
    y_prob = np.array(y_prob, dtype=float)

    ece = compute_ece(y_true, y_prob, n_bins=10)
    brier = float(brier_score_loss(y_true, y_prob))

    out = {'patient_id': pid, 'ece': round(ece, 4), 'brier': round(brier, 4)}
    per_seizure = {}

    for min_dur, tag in [(4.0, '4s'), (8.0, '8s')]:
        det_tot, sz_tot, fa_tot = 0, 0, 0
        tot_h = 0.0
        lats = []
        per_seizure[tag] = []
        for rec_name in rec_names:
            rec_preds = [x for x in preds if x['recording_id'] == rec_name]
            true_szs = bench.ground_truth_events.get(rec_name, [])
            rec_h = float([r['duration_hours'] for r in bench.recordings_by_patient[pid] if r['recording_id'] == rec_name][0])
            tot_h += rec_h
            alarms = merge_window_alarms(rec_preds, prob_threshold=0.5, min_event_duration_sec=min_dur, merge_tolerance_sec=10.0)
            met = compute_event_metrics(alarms, true_szs, rec_h)
            det_tot += met['detected_events']
            sz_tot += met['total_true_events']
            fa_tot += met['false_alarm_events']

            # Per-seizure latency tracking
            for s_idx, sz in enumerate(true_szs):
                s_s, s_e = sz['onset_sec'], sz['offset_sec']
                lat = None
                for al in alarms:
                    if max(0.0, min(al['offset_sec'], s_e) - max(al['onset_sec'], s_s)) > 0.0:
                        lat = max(0.0, al['onset_sec'] - s_s)
                        break
                per_seizure[tag].append({
                    'seizure_key': f"{rec_name}_sz{s_idx+1}",
                    'detected': lat is not None,
                    'latency_sec': round(lat, 2) if lat is not None else None
                })
                if lat is not None:
                    lats.append(lat)

        out[f'det_{tag}'] = det_tot
        out[f'tot_{tag}'] = sz_tot
        out[f'ev_sens_{tag}'] = round(det_tot / sz_tot * 100.0, 2) if sz_tot > 0 else 0.0
        out[f'fa_events_{tag}'] = fa_tot
        out[f'fa_hr_{tag}'] = round(fa_tot / tot_h, 2) if tot_h > 0 else 0.0
        out[f'mean_lat_{tag}'] = round(float(np.mean(lats)), 2) if lats else None
        out[f'med_lat_{tag}'] = round(float(np.median(lats)), 2) if lats else None

    return out, per_seizure


def main():
    ckpt = os.path.join(PROJECT_ROOT, "models", "source_calibrated", "best_model.pt")
    bench = FastCalibratedBenchmark(source_ckpt=ckpt, stride_sec=4.0)
    patients = ["PN00", "PN01", "PN03", "PN05", "PN06", "PN07", "PN09", "PN10", "PN11", "PN12", "PN13", "PN14", "PN16", "PN17"]

    out_dir = os.path.join(PROJECT_ROOT, "experiments", "metrics")
    os.makedirs(out_dir, exist_ok=True)
    out_csv = os.path.join(out_dir, "persistence_and_calibration_14patients.csv")
    sz_json = os.path.join(out_dir, "persistence_seizure_maps.json")

    done_pairs = set()
    all_rows = []
    if os.path.exists(out_csv):
        df_prev = pd.read_csv(out_csv)
        all_rows = df_prev.to_dict('records')
        done_pairs = set(zip(df_prev['method'], df_prev['patient_id']))

    seizure_maps = {'E0_Frozen': {}, 'E8_ProposedFull': {}}
    if os.path.exists(sz_json):
        with open(sz_json, 'r') as f:
            raw_sm = json.load(f)
            for m_k, items in raw_sm.items():
                seizure_maps[m_k] = {tuple(k.split('||')): v for k, v in items.items()}

    def save_checkpoint(row):
        all_rows.append(row)
        pd.DataFrame(all_rows).drop_duplicates(subset=['method', 'patient_id'], keep='last').to_csv(out_csv, index=False)
        ser_sm = {m_k: {f"{k[0]}||{k[1]}": v for k, v in m_d.items()} for m_k, m_d in seizure_maps.items()}
        with open(sz_json, 'w') as f:
            json.dump(ser_sm, f)

    # 1. E0_Frozen (fast batched)
    print("=== Running E0_Frozen (14 patients) for 4s/8s Persistence & ECE/Brier ===", flush=True)
    for pid in patients:
        if ('E0_Frozen', pid) in done_pairs:
            print(f"  E0 {pid}: already done.", flush=True)
            continue
        model = bench._load_source_model()
        model.eval()
        preds = []
        hop = int(bench.stride_sec * bench.fs_target)
        for rec in bench.recordings_by_patient[pid]:
            edf_name = rec['recording_id']
            loader = IncrementalEDFLoader(os.path.join(bench.siena_dir, pid, edf_name))
            mapper = ChannelMapper(loader.labels)
            req_idx = mapper.get_required_channel_indices()
            orig_fs = loader.get_sampling_rate(req_idx[0])
            for cs in range(0, int(loader.total_duration_sec), 600):
                dur = min(600.0, loader.total_duration_sec - cs)
                raw = loader.read_window_sec(float(cs), float(dur), req_idx)
                resamp = bench.preprocessor.resample(bench.preprocessor.filter(mapper.transform(raw)), orig_fs=orig_fs)
                max_w = resamp.shape[1] - bench.win_samples
                if max_w < 0:
                    continue
                bx, bm = [], []
                for wi in range(0, max_w + 1, hop):
                    bx.append(bench.preprocessor.normalize(resamp[:, wi:wi + bench.win_samples]))
                    st = cs + wi / bench.fs_target
                    bm.append((st, st + bench.window_sec))
                    if len(bx) == 128:
                        with torch.no_grad():
                            pr = model.predict_proba(torch.from_numpy(np.stack(bx)).to(bench.device)).squeeze(-1).cpu().numpy()
                        for (s, e), p in zip(bm, pr):
                            preds.append({'recording_id': edf_name, 'start_sec': s, 'end_sec': e, 'probability': float(p)})
                        bx.clear(); bm.clear()
                if bx:
                    with torch.no_grad():
                        pr = model.predict_proba(torch.from_numpy(np.stack(bx)).to(bench.device)).squeeze(-1).cpu().numpy()
                    for (s, e), p in zip(bm, pr):
                        preds.append({'recording_id': edf_name, 'start_sec': s, 'end_sec': e, 'probability': float(p)})
        row, pmap = eval_predictions_full(bench, pid, preds)
        row['method'] = 'E0_Frozen'
        for tag in ['4s', '8s']:
            for item in pmap[tag]:
                seizure_maps['E0_Frozen'][(tag, item['seizure_key'])] = item
        save_checkpoint(row)
        print(f"  E0 {pid}: ECE={row['ece']:.4f} Brier={row['brier']:.4f} | 4s: {row['det_4s']}/{row['tot_4s']} FA/h={row['fa_hr_4s']} | 8s: {row['det_8s']}/{row['tot_8s']} FA/h={row['fa_hr_8s']}", flush=True)

    # 2. E8_ProposedFull (14 patients)
    print("\n=== Running E8_ProposedFull (14 patients) for 4s/8s Persistence & ECE/Brier ===", flush=True)
    for pid in patients:
        if ('E8_ProposedFull', pid) in done_pairs:
            print(f"  E8 {pid}: already done.", flush=True)
            continue
        model = bench._load_source_model()
        adapter = ReliabilityGatedAdapter(model, lr=1e-4, entropy_min=0.10, entropy_max=0.45, max_divergence=0.05, max_parameter_delta=0.05, device=str(bench.device))
        preds = []
        for w in bench.stream_patient_windows(pid):
            prob, _ = adapter.step(w['x'], timestamp=w['start_sec'])
            preds.append({'recording_id': w['recording_id'], 'start_sec': w['start_sec'], 'end_sec': w['end_sec'], 'probability': prob})
        row, pmap = eval_predictions_full(bench, pid, preds)
        row['method'] = 'E8_ProposedFull'
        for tag in ['4s', '8s']:
            for item in pmap[tag]:
                seizure_maps['E8_ProposedFull'][(tag, item['seizure_key'])] = item
        save_checkpoint(row)
        print(f"  E8 {pid}: ECE={row['ece']:.4f} Brier={row['brier']:.4f} | 4s: {row['det_4s']}/{row['tot_4s']} FA/h={row['fa_hr_4s']} | 8s: {row['det_8s']}/{row['tot_8s']} FA/h={row['fa_hr_8s']}", flush=True)

    df_out = pd.read_csv(out_csv)

    # Common-seizure latency comparison
    common_summary = {}
    for tag in ['4s', '8s']:
        e0_all_lats, e8_all_lats = [], []
        e0_comm_lats, e8_comm_lats = [], []
        for (t, sk), item0 in seizure_maps['E0_Frozen'].items():
            if t != tag:
                continue
            item8 = seizure_maps['E8_ProposedFull'].get((t, sk))
            if item0['detected']:
                e0_all_lats.append(item0['latency_sec'])
            if item8 and item8['detected']:
                e8_all_lats.append(item8['latency_sec'])
            if item0['detected'] and item8 and item8['detected']:
                e0_comm_lats.append(item0['latency_sec'])
                e8_comm_lats.append(item8['latency_sec'])
        common_summary[tag] = {
            'common_detected_count': len(e0_comm_lats),
            'e0_common_mean_lat': round(float(np.mean(e0_comm_lats)), 2) if e0_comm_lats else None,
            'e0_common_median_lat': round(float(np.median(e0_comm_lats)), 2) if e0_comm_lats else None,
            'e8_common_mean_lat': round(float(np.mean(e8_comm_lats)), 2) if e8_comm_lats else None,
            'e8_common_median_lat': round(float(np.median(e8_comm_lats)), 2) if e8_comm_lats else None,
            'e0_all_det': len(e0_all_lats),
            'e8_all_det': len(e8_all_lats)
        }

    # Aggregate 4-way summary
    total_h = sum(float(r['duration_hours']) for p in patients for r in bench.recordings_by_patient[p])
    summary_4way = []
    for m in ['E0_Frozen', 'E8_ProposedFull']:
        sub = df_out[df_out['method'] == m]
        for tag in ['4s', '8s']:
            det = int(sub[f'det_{tag}'].sum())
            tot = int(sub[f'tot_{tag}'].sum())
            fa_ev = int(sub[f'fa_events_{tag}'].sum())
            summary_4way.append({
                'config': f"{m} ({tag})",
                'macro_ece': round(float(sub['ece'].mean()), 4),
                'macro_brier': round(float(sub['brier'].mean()), 4),
                'seizures_detected': det,
                'total_seizures': tot,
                'pooled_event_sens_pct': round(det / tot * 100.0, 2),
                'pooled_fa_per_hour': round(fa_ev / total_h, 2),
                'common_det_count': common_summary[tag]['common_detected_count'],
                'common_mean_lat_sec': common_summary[tag]['e0_common_mean_lat' if m == 'E0_Frozen' else 'e8_common_mean_lat'],
                'common_median_lat_sec': common_summary[tag]['e0_common_median_lat' if m == 'E0_Frozen' else 'e8_common_median_lat']
            })

    with open(os.path.join(out_dir, "persistence_4way_summary.json"), 'w') as f:
        json.dump({'summary_4way': summary_4way, 'common_seizure_latency': common_summary}, f, indent=2)
    print("\n4-WAY SUMMARY:")
    print(pd.DataFrame(summary_4way).to_string())


if __name__ == '__main__':
    main()
