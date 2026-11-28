"""
Complete 14-Patient Siena Cohort Benchmark on the Calibrated Source Model.
Evaluates E0_Frozen (batched for speed), E1_TENT, E2_EATA, E3_SAR, and E8_ProposedFull
across all 14 Siena patients (41 recordings, 141.02 hours, 47 clinical seizures).
Saves incremental patient-wise results and unified cohort summary.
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

from scripts.run_complete_siena_patientwise_benchmark import CompleteSienaBenchmark
from src.data.edf_loader import IncrementalEDFLoader
from src.data.channel_mapper import ChannelMapper


class FastCalibratedBenchmark(CompleteSienaBenchmark):

    def run_frozen_batched(self, patient_id: str, batch_size: int = 128):
        """Fast batched inference for E0_Frozen in strict eval() mode."""
        model = self._load_source_model()
        model.eval()
        p_recs = self.recordings_by_patient.get(patient_id, [])
        predictions = []
        t_start = time.time()

        chunk_sec = 600.0
        hop = int(self.stride_sec * self.fs_target)

        for rec in p_recs:
            edf_name = rec['recording_id']
            edf_path = os.path.join(self.siena_dir, rec['patient_id'], edf_name)
            loader = IncrementalEDFLoader(edf_path)
            mapper = ChannelMapper(loader.labels)
            req_idx = mapper.get_required_channel_indices()
            orig_fs = loader.get_sampling_rate(req_idx[0])
            total_sec = loader.total_duration_sec

            for chunk_start in range(0, int(total_sec), int(chunk_sec)):
                dur = min(chunk_sec, total_sec - chunk_start)
                raw = loader.read_window_sec(start_sec=float(chunk_start), duration_sec=float(dur), channel_indices=req_idx)
                mont = mapper.transform(raw)
                filt = self.preprocessor.filter(mont)
                resamp = self.preprocessor.resample(filt, orig_fs=orig_fs)
                max_w_start = resamp.shape[1] - self.win_samples
                if max_w_start < 0:
                    continue

                batch_x, batch_meta = [], []
                for w_idx in range(0, max_w_start + 1, hop):
                    w = resamp[:, w_idx:w_idx + self.win_samples]
                    w_norm = self.preprocessor.normalize(w)
                    start_time = chunk_start + (w_idx / self.fs_target)
                    batch_x.append(w_norm)
                    batch_meta.append((start_time, start_time + self.window_sec))

                    if len(batch_x) == batch_size:
                        x_t = torch.from_numpy(np.stack(batch_x, axis=0)).to(self.device)
                        with torch.no_grad():
                            probs = model.predict_proba(x_t).squeeze(-1).cpu().numpy()
                        for (st, en), pr in zip(batch_meta, probs):
                            predictions.append({
                                'patient_id': patient_id, 'recording_id': edf_name,
                                'start_sec': st, 'end_sec': en, 'probability': float(pr), 'updated': False
                            })
                        batch_x.clear()
                        batch_meta.clear()

                if batch_x:
                    x_t = torch.from_numpy(np.stack(batch_x, axis=0)).to(self.device)
                    with torch.no_grad():
                        probs = model.predict_proba(x_t).squeeze(-1).cpu().numpy()
                    for (st, en), pr in zip(batch_meta, probs):
                        predictions.append({
                            'patient_id': patient_id, 'recording_id': edf_name,
                            'start_sec': st, 'end_sec': en, 'probability': float(pr), 'updated': False
                        })

        t_elapsed = time.time() - t_start
        eval_metrics = self._evaluate_patient_predictions(patient_id, predictions)
        eval_metrics['fps'] = len(predictions) / max(1e-4, t_elapsed)
        eval_metrics['t_elapsed_sec'] = t_elapsed
        eval_metrics.update({
            'total_windows': len(predictions),
            'accepted_updates': 0,
            'rejected_updates': 0,
            'rollbacks': 0
        })
        return eval_metrics


def recompute_summary(results_csv: str, summary_csv: str):
    df = pd.read_csv(results_csv).drop_duplicates(subset=['patient_id', 'method'], keep='last')
    df.to_csv(results_csv, index=False)

    methods_order = ["E0_Frozen", "E1_TENT", "E2_EATA", "E3_SAR", "E8_ProposedFull"]
    rows = []
    for method in methods_order:
        m_df = df[df['method'] == method]
        if len(m_df) == 0:
            continue
        lats = m_df['mean_latency_sec'].dropna().values
        tot_sz = int(m_df['total_seizures'].sum())
        det_sz = int(m_df['detected_seizures'].sum())
        tot_h = float(m_df['total_duration_hours'].sum())
        tot_fa = int(m_df['false_alarm_events'].sum())
        tot_cand = int(m_df['total_windows'].sum())
        tot_acc = int(m_df['accepted_updates'].sum())
        tot_rej = int(m_df['rejected_updates'].sum())
        tot_rb = int(m_df['rollbacks'].sum())

        rows.append({
            'method': method,
            'patients_evaluated': len(m_df),
            'macro_auroc_mean': round(float(m_df['auroc'].mean()), 4),
            'macro_auroc_std': round(float(m_df['auroc'].std(ddof=0)), 4),
            'macro_auprc_mean': round(float(m_df['auprc'].mean()), 4),
            'macro_auprc_std': round(float(m_df['auprc'].std(ddof=0)), 4),
            'macro_bal_acc_mean': round(float(m_df['balanced_acc'].mean()), 4),
            'macro_window_sens_mean': round(float(m_df['window_sens'].mean()), 4),
            'macro_window_spec_mean': round(float(m_df['window_spec'].mean()), 4),
            'pooled_event_sens_pct': round(float(det_sz / tot_sz * 100.0), 2) if tot_sz > 0 else 0.0,
            'total_seizures_evaluated': tot_sz,
            'total_seizures_detected': det_sz,
            'macro_event_sens_mean_pct': round(float(m_df['event_sens'].mean() * 100.0), 2),
            'pooled_fa_per_hour': round(float(tot_fa / tot_h), 2) if tot_h > 0 else 0.0,
            'macro_fa_per_hour_mean': round(float(m_df['fa_per_hour'].mean()), 2),
            'mean_detection_latency_sec': round(float(np.mean(lats)), 2) if len(lats) > 0 else None,
            'median_detection_latency_sec': round(float(np.median(lats)), 2) if len(lats) > 0 else None,
            'total_candidate_windows': tot_cand,
            'total_accepted_updates': tot_acc,
            'total_rejected_updates': tot_rej,
            'acceptance_rate_pct': round(float(tot_acc / tot_cand * 100.0), 2) if tot_cand > 0 else 0.0,
            'total_rollbacks': tot_rb
        })
    pd.DataFrame(rows).to_csv(summary_csv, index=False)


def main():
    ckpt = os.path.join(PROJECT_ROOT, "models", "source_calibrated", "best_model.pt")
    bench = FastCalibratedBenchmark(source_ckpt=ckpt, stride_sec=4.0)

    out_dir = os.path.join(PROJECT_ROOT, "experiments", "metrics")
    results_csv = os.path.join(out_dir, "calibrated_patient_wise_results.csv")
    summary_csv = os.path.join(out_dir, "calibrated_overall_summary.csv")

    done_pairs = set()
    if os.path.exists(results_csv):
        df_done = pd.read_csv(results_csv)
        done_pairs = set(zip(df_done['method'], df_done['patient_id']))

    all_patients = ["PN00", "PN01", "PN03", "PN05", "PN06", "PN07", "PN09", "PN10", "PN11", "PN12", "PN13", "PN14", "PN16", "PN17"]
    methods = ["E0_Frozen", "E1_TENT", "E2_EATA", "E3_SAR", "E8_ProposedFull"]

    for method in methods:
        print(f"\n=== CALIBRATED COHORT RUN: {method} ===")
        for pid in all_patients:
            if (method, pid) in done_pairs:
                print(f"  {pid}: already done, skipping.")
                continue
            print(f"  -> {pid} ...", end=" ", flush=True)
            if method == "E0_Frozen":
                res = bench.run_frozen_batched(pid)
            else:
                res = bench.run_patient_evaluation(pid, method)
            res['method'] = method

            write_header = not os.path.exists(results_csv)
            pd.DataFrame([res]).to_csv(results_csv, mode='a' if not write_header else 'w', header=write_header, index=False)
            lat_s = f"{res['mean_latency_sec']:.1f}s" if res['mean_latency_sec'] is not None else "--"
            print(f"Done ({res['t_elapsed_sec']:.1f}s, {res['fps']:.1f} win/s) | AUROC={res['auroc']:.4f} | AUPRC={res['auprc']:.4f} | BalAcc={res['balanced_acc']:.4f} | EvSens={res['event_sens']*100:.1f}% ({res['detected_seizures']}/{res['total_seizures']}) | FA/h={res['fa_per_hour']:.2f} | Lat={lat_s}")

        recompute_summary(results_csv, summary_csv)

    print("\nALL CALIBRATED 14-PATIENT COHORT BENCHMARKS COMPLETE!")


if __name__ == '__main__':
    main()
