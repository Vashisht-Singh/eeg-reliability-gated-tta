"""
1. Re-runs E2_EATA and E3_SAR across all 14 Siena patients with the fixed eval() mode
   (eliminating batch_size=1 BN running-stat corruption on rejected steps).
2. Evaluates Frozen at higher source-only thresholds (tau=0.70, 0.80, 0.90) AND at the
   post-hoc matched-TIA threshold (yielding 5.81% pooled TIA, matching Full 5-Gate)
   to test whether threshold adjustment alone explains Full 5-Gate's FA reduction.
"""

import os
import sys
import time
import numpy as np
import pandas as pd
import torch

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from scripts.run_calibrated_cohort_benchmark import FastCalibratedBenchmark, recompute_summary
from scripts.run_expanded_baselines_14patients import evaluate_predictions_with_threshold
from src.data.edf_loader import IncrementalEDFLoader
from src.data.channel_mapper import ChannelMapper


def collect_frozen_predictions(bench: FastCalibratedBenchmark, patients: list, batch_size: int = 128) -> dict:
    """Fast batched inference returning per-patient prediction lists."""
    model = bench._load_source_model()
    model.eval()
    hop = int(bench.stride_sec * bench.fs_target)
    chunk_sec = 600.0
    preds_by_patient = {}

    for pid in patients:
        p_recs = bench.recordings_by_patient.get(pid, [])
        predictions = []
        for rec in p_recs:
            edf_name = rec['recording_id']
            edf_path = os.path.join(bench.siena_dir, rec['patient_id'], edf_name)
            loader = IncrementalEDFLoader(edf_path)
            mapper = ChannelMapper(loader.labels)
            req_idx = mapper.get_required_channel_indices()
            orig_fs = loader.get_sampling_rate(req_idx[0])
            total_sec = loader.total_duration_sec

            for chunk_start in range(0, int(total_sec), int(chunk_sec)):
                dur = min(chunk_sec, total_sec - chunk_start)
                raw = loader.read_window_sec(start_sec=float(chunk_start), duration_sec=float(dur), channel_indices=req_idx)
                mont = mapper.transform(raw)
                filt = bench.preprocessor.filter(mont)
                resamp = bench.preprocessor.resample(filt, orig_fs=orig_fs)
                max_w_start = resamp.shape[1] - bench.win_samples
                if max_w_start < 0:
                    continue

                batch_x, batch_meta = [], []
                for w_idx in range(0, max_w_start + 1, hop):
                    w = resamp[:, w_idx:w_idx + bench.win_samples]
                    w_norm = bench.preprocessor.normalize(w)
                    start_time = chunk_start + (w_idx / bench.fs_target)
                    batch_x.append(w_norm)
                    batch_meta.append((start_time, start_time + bench.window_sec))
                    if len(batch_x) == batch_size:
                        x_t = torch.from_numpy(np.stack(batch_x, axis=0)).to(bench.device)
                        with torch.no_grad():
                            probs = model.predict_proba(x_t).squeeze(-1).cpu().numpy()
                        for (st, en), pr in zip(batch_meta, probs):
                            predictions.append({
                                'patient_id': pid, 'recording_id': edf_name,
                                'start_sec': st, 'end_sec': en, 'probability': float(pr), 'updated': False,
                            })
                        batch_x.clear()
                        batch_meta.clear()

                if batch_x:
                    x_t = torch.from_numpy(np.stack(batch_x, axis=0)).to(bench.device)
                    with torch.no_grad():
                        probs = model.predict_proba(x_t).squeeze(-1).cpu().numpy()
                    for (st, en), pr in zip(batch_meta, probs):
                        predictions.append({
                            'patient_id': pid, 'recording_id': edf_name,
                            'start_sec': st, 'end_sec': en, 'probability': float(pr), 'updated': False,
                        })
        preds_by_patient[pid] = predictions
    return preds_by_patient


def eval_frozen_thresholds(bench: FastCalibratedBenchmark, patients: list):
    print("\n>>> Running Matched-Threshold Frozen Baselines (Batched) <<<", flush=True)
    preds_by_patient = collect_frozen_predictions(bench, patients)

    # Collect all negative-window probabilities to find exact post-hoc 5.81% TIA threshold
    neg_probs = []
    for pid in patients:
        for rec in bench.recordings_by_patient[pid]:
            rec_name = rec['recording_id']
            true_szs = bench.ground_truth_events.get(rec_name, [])
            for p in preds_by_patient[pid]:
                if p['recording_id'] != rec_name:
                    continue
                is_sz = any(
                    max(0.0, min(p['end_sec'], sz['offset_sec']) - max(p['start_sec'], sz['onset_sec'])) / (p['end_sec'] - p['start_sec']) >= 0.5
                    for sz in true_szs
                )
                if not is_sz:
                    neg_probs.append(p['probability'])
    neg_probs = np.array(neg_probs, dtype=float)
    tau_tia_581 = float(np.quantile(neg_probs, 1.0 - 0.05811254))
    print(f"Post-hoc Frozen threshold matching 5.81% pooled TIA: tau = {tau_tia_581:.4f}", flush=True)

    thresholds = [
        ("Frozen_tau0.70", 0.70),
        ("Frozen_tau0.80", 0.80),
        ("Frozen_tau0.90", 0.90),
        ("Frozen_PostHocMatchedTIA", tau_tia_581),
    ]

    rows = []
    for name, tau in thresholds:
        p_rows = []
        for pid in patients:
            m = evaluate_predictions_with_threshold(bench, pid, preds_by_patient[pid], prob_threshold=tau)
            m['method'] = name
            m['tau'] = tau
            p_rows.append(m)
        df = pd.DataFrame(p_rows)
        tot_sz = df['total_seizures'].sum()
        det_sz = df['detected_seizures'].sum()
        tot_fa = df['false_alarm_events'].sum()
        tot_hrs = df['total_hours'].sum()
        pooled_tia = 100.0 * np.sum((1.0 - df['window_spec'].values) * df['neg_windows'].values) / np.sum(df['neg_windows'].values)
        macro_tia = 100.0 * np.mean(1.0 - df['window_spec'].values)
        print(
            f"  {name} (tau={tau:.4f}): AUROC={df['auroc'].mean():.4f} | AUPRC={df['auprc'].mean():.4f} | "
            f"WinSpec={df['window_spec'].mean():.4f} | PooledTIA={pooled_tia:.2f}% | MacroTIA={macro_tia:.2f}% | "
            f"EvSens={100*det_sz/tot_sz:.2f}% ({det_sz}/{tot_sz}) | FA/hr={tot_fa/tot_hrs:.2f}",
            flush=True,
        )
        rows.extend(p_rows)

    out_df = pd.DataFrame(rows)
    out_df.to_csv(r"D:\EEG_Research\experiments\metrics\frozen_matched_thresholds_14patients.csv", index=False)


def main():
    source_ckpt = r"D:\EEG_Research\models\source_calibrated\best_model.pt"
    results_csv = r"D:\EEG_Research\experiments\metrics\calibrated_patient_wise_results.csv"
    summary_csv = r"D:\EEG_Research\experiments\metrics\calibrated_overall_summary.csv"

    bench = FastCalibratedBenchmark(source_ckpt=source_ckpt, stride_sec=4.0)
    patients = sorted(bench.recordings_by_patient.keys())

    # 1. Matched-threshold Frozen baselines (skip if already saved)
    if not os.path.exists(r"D:\EEG_Research\experiments\metrics\frozen_matched_thresholds_14patients.csv"):
        eval_frozen_thresholds(bench, patients)

    # 2. Re-run E2_EATA and E3_SAR in fixed eval() mode across all 14 patients
    existing = pd.read_csv(results_csv)
    # Remove old buggy E2_EATA and E3_SAR rows
    cleaned = existing[~existing['method'].isin(['E2_EATA', 'E3_SAR'])].copy()
    cleaned.to_csv(results_csv, index=False)

    for method in ['E2_EATA', 'E3_SAR']:
        print(f"\n>>> Re-running {method} in eval() mode across 14 patients <<<", flush=True)
        for pid in patients:
            res = bench.run_patient_evaluation(pid, method)
            res['method'] = method
            print(
                f"  [{pid}] AUROC={res['auroc']:.4f} | Spec={res['window_spec']:.4f} | "
                f"EvSens={res['detected_seizures']}/{res['total_seizures']} | "
                f"FA/hr={res['fa_per_hour']:.2f} | Upd={res['accepted_updates']}/{res['total_windows']}",
                flush=True,
            )
            pd.DataFrame([res]).to_csv(results_csv, mode='a', header=False, index=False)

    recompute_summary(results_csv, summary_csv)


if __name__ == "__main__":
    main()
