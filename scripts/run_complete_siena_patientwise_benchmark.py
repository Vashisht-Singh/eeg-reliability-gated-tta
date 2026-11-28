"""
Complete Patient-Wise Benchmark Pipeline for the Siena Scalp EEG Cohort.
Evaluates Frozen Source Model, TENT, EATA, SAR, and Proposed Reliability-Gated TTA
across all 14 Siena patients (PN00 - PN17) and 41 EDF recordings (141.02 hours).

Enforces:
1. Strict Target-Label Isolation: No ground-truth annotations accessed during streaming adaptation.
2. Patient-Wise Independent Protocol: Model reset to CHB-MIT source checkpoint before each patient.
3. Chronological Predict-First Streaming: Prediction generated before unsupervised candidate update.
4. Comprehensive Metric Suite: Window-level AUROC, AUPRC, BalAcc; Clinical Event Sensitivity,
   False Alarms/hour, Detection Latency (mean & median); Adaptation Safety & Rollbacks.
"""

import os
import sys
import copy
import time
import json
import csv
import argparse
import numpy as np
import torch
import torch.nn as nn
from typing import Dict, List, Any, Tuple
from sklearn.metrics import roc_auc_score, precision_recall_curve, auc, balanced_accuracy_score, confusion_matrix

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from src.models.eeg_cnn import EEG1DCNN
from src.data.edf_loader import IncrementalEDFLoader
from src.data.channel_mapper import ChannelMapper
from src.data.preprocessing import EEGPreprocessor
from src.adaptation.tent_adapter import TentAdapter, binary_entropy
from src.adaptation.eata_adapter import EataAdapter
from src.adaptation.sar_adapter import SarAdapter
from src.adaptation.chronological_runner import ReliabilityGatedAdapter
from src.adaptation.reliability_gate import ReliabilityGate
from src.adaptation.rollback_manager import RollbackManager
from src.evaluation.event_metrics import merge_window_alarms, compute_event_metrics


class CompleteSienaBenchmark:

    def __init__(
        self,
        siena_dir: str = r"D:\Sandhu_Siena_EEG",
        source_ckpt: str = os.path.join(PROJECT_ROOT, "models", "source", "best_model.pt"),
        device: str = "cuda" if torch.cuda.is_available() else "cpu",
        stride_sec: float = 2.0,
        window_sec: float = 4.0
    ):
        self.siena_dir = os.path.abspath(siena_dir)
        self.source_ckpt = os.path.abspath(source_ckpt)
        self.device = torch.device(device)
        self.stride_sec = stride_sec
        self.window_sec = window_sec
        self.fs_target = 256.0
        self.win_samples = int(self.window_sec * self.fs_target)  # 1024

        self.preprocessor = EEGPreprocessor(
            target_fs=self.fs_target,
            low_cutoff=0.5,
            high_cutoff=45.0,
            notch_freq=50.0,
            causal=True
        )

        # Load inventory and ground truth
        self.inventory_csv = os.path.join(PROJECT_ROOT, "data", "metadata", "siena_dataset_inventory.csv")
        self.gt_json_path = os.path.join(PROJECT_ROOT, "data", "evaluation_annotations", "siena_ground_truth_events.json")

        with open(self.gt_json_path, 'r', encoding='utf-8') as f:
            self.ground_truth_events = json.load(f)

        self.recordings_by_patient = {}
        with open(self.inventory_csv, 'r', encoding='utf-8') as f:
            for row in csv.DictReader(f):
                pid = row['patient_id']
                self.recordings_by_patient.setdefault(pid, []).append(row)

        print(f"Loaded Siena Cohort: {len(self.recordings_by_patient)} patients, {sum(len(v) for v in self.recordings_by_patient.values())} recordings.")
        print(f"Device: {self.device} | Stride: {self.stride_sec}s | Window: {self.window_sec}s")

    def _load_source_model(self) -> EEG1DCNN:
        """Load fresh instance of source model."""
        model = EEG1DCNN().to(self.device)
        state = torch.load(self.source_ckpt, map_location=self.device)
        if 'model_state_dict' in state:
            model.load_state_dict(state['model_state_dict'])
        elif 'state_dict' in state:
            model.load_state_dict(state['state_dict'])
        else:
            model.load_state_dict(state)
        return model

    def stream_patient_windows(
        self,
        patient_id: str,
        chunk_sec: float = 600.0,
        max_windows_per_rec: int = None
    ):
        """
        Chronological generator of preprocessed EEG windows for a single patient.
        STRICTLY UNLABELED: yields only (x_tensor, recording_id, start_sec, end_sec, quality_metrics).
        """
        p_recs = self.recordings_by_patient.get(patient_id, [])

        for rec in p_recs:
            edf_name = rec['recording_id']
            edf_path = os.path.join(self.siena_dir, rec['patient_id'], edf_name)

            loader = IncrementalEDFLoader(edf_path)
            mapper = ChannelMapper(loader.labels)
            req_idx = mapper.get_required_channel_indices()
            orig_fs = loader.get_sampling_rate(req_idx[0])
            total_sec = loader.total_duration_sec

            hop = int(self.stride_sec * self.fs_target)
            win_count = 0

            for chunk_start in range(0, int(total_sec), int(chunk_sec)):
                dur = min(chunk_sec, total_sec - chunk_start)
                raw = loader.read_window_sec(start_sec=float(chunk_start), duration_sec=float(dur), channel_indices=req_idx)
                mont = mapper.transform(raw)
                filt = self.preprocessor.filter(mont)
                resamp = self.preprocessor.resample(filt, orig_fs=orig_fs)

                max_w_start = resamp.shape[1] - self.win_samples
                if max_w_start < 0:
                    continue

                for w_idx in range(0, max_w_start + 1, hop):
                    w = resamp[:, w_idx:w_idx + self.win_samples]
                    is_valid, q_met = self.preprocessor.check_signal_quality(w)
                    w_norm = self.preprocessor.normalize(w)

                    start_time = chunk_start + (w_idx / self.fs_target)
                    end_time = start_time + self.window_sec

                    yield {
                        'x': torch.from_numpy(w_norm).unsqueeze(0).to(self.device),
                        'recording_id': edf_name,
                        'patient_id': patient_id,
                        'start_sec': start_time,
                        'end_sec': end_time,
                        'is_valid_quality': is_valid,
                        'quality_metrics': q_met
                    }
                    win_count += 1
                    if max_windows_per_rec and win_count >= max_windows_per_rec:
                        break
                if max_windows_per_rec and win_count >= max_windows_per_rec:
                    break

    def run_patient_evaluation(
        self,
        patient_id: str,
        method_name: str,
        max_windows_per_rec: int = None
    ) -> Dict[str, Any]:
        """
        Execute independent streaming adaptation and post-hoc evaluation on a single patient.
        """
        # Step 1: Initialize model fresh from source checkpoint
        model = self._load_source_model()

        # Step 2: Configure adapter
        adapter = None
        if method_name == "E0_Frozen":
            model.eval()
            adapter = None  # No adaptation, pure inference
        elif method_name == "E1_TENT":
            adapter = TentAdapter(model, lr=1e-4, device=str(self.device))
        elif method_name == "E2_EATA":
            adapter = EataAdapter(model, lr=1e-4, entropy_margin_e0=0.40, fisher_weight=200.0, device=str(self.device))
        elif method_name == "E3_SAR":
            adapter = SarAdapter(model, lr=1e-4, margin_e0=0.40, rho=0.05, device=str(self.device))
        elif method_name == "E4_NoRollback":
            adapter = ReliabilityGatedAdapter(model, lr=1e-4, max_divergence=0.40, max_parameter_delta=0.20, device=str(self.device))
            adapter.rollback_mgr.max_consecutive_rejections = 999999
            adapter.rollback_mgr.max_entropy_explosion = 999.0
        elif method_name == "E5_NoDivergence":
            adapter = ReliabilityGatedAdapter(model, lr=1e-4, max_divergence=999.0, max_parameter_delta=0.20, device=str(self.device))
        elif method_name == "E6_EntropyOnly":
            adapter = ReliabilityGatedAdapter(model, lr=1e-4, max_divergence=999.0, max_parameter_delta=999.0, device=str(self.device))
            adapter.rollback_mgr.max_consecutive_rejections = 999999
            adapter.rollback_mgr.max_entropy_explosion = 999.0
        elif method_name == "E7_NoParamDelta":
            adapter = ReliabilityGatedAdapter(model, lr=1e-4, max_divergence=0.40, max_parameter_delta=999.0, device=str(self.device))
        elif method_name == "E8_ProposedFull":
            adapter = ReliabilityGatedAdapter(model, lr=1e-4, entropy_min=0.10, entropy_max=0.45, max_divergence=0.05, max_parameter_delta=0.05, device=str(self.device))
        else:
            raise ValueError(f"Unknown method: {method_name}")

        # Step 3: Stream unlabeled windows chronologically (Predict-First)
        predictions = []
        adaptation_stats = {
            'total_windows': 0,
            'accepted_updates': 0,
            'rejected_updates': 0,
            'rollbacks': 0
        }

        t_start = time.time()
        for win in self.stream_patient_windows(patient_id, max_windows_per_rec=max_windows_per_rec):
            x = win['x']
            timestamp = win['start_sec']

            if adapter is None:
                # Frozen source inference
                with torch.no_grad():
                    prob = float(model.predict_proba(x).item())
                updated = False
            else:
                # Predict First, Adapt Second
                prob, adapt_info = adapter.step(x, timestamp=timestamp)
                updated = adapt_info.get('updated', False)
                if updated:
                    adaptation_stats['accepted_updates'] += 1
                else:
                    adaptation_stats['rejected_updates'] += 1
                if adapt_info.get('rollback_triggered', False):
                    adaptation_stats['rollbacks'] += 1

            adaptation_stats['total_windows'] += 1
            predictions.append({
                'patient_id': patient_id,
                'recording_id': win['recording_id'],
                'start_sec': win['start_sec'],
                'end_sec': win['end_sec'],
                'probability': prob,
                'updated': updated
            })

        t_elapsed = time.time() - t_start
        fps = len(predictions) / max(1e-4, t_elapsed)

        # Step 4: Strict Post-Hoc Evaluation (Isolated from adaptation)
        eval_metrics = self._evaluate_patient_predictions(patient_id, predictions)
        eval_metrics['fps'] = fps
        eval_metrics['t_elapsed_sec'] = t_elapsed
        eval_metrics.update(adaptation_stats)

        return eval_metrics

    def _evaluate_patient_predictions(
        self,
        patient_id: str,
        predictions: List[Dict[str, Any]]
    ) -> Dict[str, Any]:
        """
        Isolated evaluation against true annotations.
        """
        if not predictions:
            return {'auroc': 0.5, 'auprc': 0.0, 'balanced_acc': 0.5, 'event_sens': 0.0, 'fa_per_hour': 0.0}

        # Build window ground truth
        y_true = []
        y_pred = []
        all_true_seizures = []

        rec_names = sorted(list(set(p['recording_id'] for p in predictions)))
        total_duration_hours = sum(
            float(rec['duration_hours'])
            for rec in self.recordings_by_patient[patient_id]
            if rec['recording_id'] in rec_names
        )

        for rec_name in rec_names:
            true_szs = self.ground_truth_events.get(rec_name, [])
            all_true_seizures.extend(true_szs)
            rec_preds = [p for p in predictions if p['recording_id'] == rec_name]

            for p in rec_preds:
                w_start = p['start_sec']
                w_end = p['end_sec']
                is_sz = 0
                for sz in true_szs:
                    overlap = max(0.0, min(w_end, sz['offset_sec']) - max(w_start, sz['onset_sec']))
                    if overlap / (w_end - w_start) >= 0.5:
                        is_sz = 1
                        break
                y_true.append(is_sz)
                y_pred.append(p['probability'])

        y_true = np.array(y_true, dtype=int)
        y_pred = np.array(y_pred, dtype=float)

        # Window metrics
        pos_windows = int(np.sum(y_true == 1))
        neg_windows = int(np.sum(y_true == 0))

        if pos_windows > 0 and neg_windows > 0:
            auroc = float(roc_auc_score(y_true, y_pred))
            prec_arr, rec_arr, _ = precision_recall_curve(y_true, y_pred)
            auprc = float(auc(rec_arr, prec_arr))
        else:
            auroc = 0.5
            auprc = 0.0

        y_bin = (y_pred >= 0.5).astype(int)
        bal_acc = float(balanced_accuracy_score(y_true, y_bin))
        tn, fp, fn, tp = confusion_matrix(y_true, y_bin, labels=[0, 1]).ravel()
        win_sens = float(tp / (tp + fn)) if (tp + fn) > 0 else 0.0
        win_spec = float(tn / (tn + fp)) if (tn + fp) > 0 else 0.0

        # Clinical event metrics (per recording)
        matched_seizures_total = 0
        false_alarms_total = 0
        latencies_all = []

        for rec_name in rec_names:
            rec_preds = [p for p in predictions if p['recording_id'] == rec_name]
            true_szs = self.ground_truth_events.get(rec_name, [])
            rec_dur_h = float([r['duration_hours'] for r in self.recordings_by_patient[patient_id] if r['recording_id'] == rec_name][0])

            merged_alarms = merge_window_alarms(
                rec_preds,
                prob_threshold=0.5,
                min_event_duration_sec=4.0,
                merge_tolerance_sec=10.0
            )

            rec_event_met = compute_event_metrics(
                alarms=merged_alarms,
                true_seizures=true_szs,
                total_recording_hours=rec_dur_h
            )

            matched_seizures_total += rec_event_met['detected_events']
            false_alarms_total += rec_event_met['false_alarm_events']
            if rec_event_met['detected_events'] > 0 and rec_event_met['mean_latency_sec'] > 0:
                latencies_all.append(rec_event_met['mean_latency_sec'])

        tot_sz = len(all_true_seizures)
        event_sens = (matched_seizures_total / tot_sz) if tot_sz > 0 else 1.0
        fa_per_hour = false_alarms_total / max(1e-4, total_duration_hours)
        mean_latency = float(np.mean(latencies_all)) if latencies_all else (0.0 if matched_seizures_total > 0 else None)
        median_latency = float(np.median(latencies_all)) if latencies_all else (0.0 if matched_seizures_total > 0 else None)

        return {
            'patient_id': patient_id,
            'total_seizures': tot_sz,
            'detected_seizures': matched_seizures_total,
            'missed_seizures': tot_sz - matched_seizures_total,
            'total_duration_hours': total_duration_hours,
            'pos_windows': pos_windows,
            'neg_windows': neg_windows,
            'seizure_window_pct': (pos_windows / len(y_true) * 100.0) if len(y_true) > 0 else 0.0,
            'auroc': auroc,
            'auprc': auprc,
            'balanced_acc': bal_acc,
            'window_sens': win_sens,
            'window_spec': win_spec,
            'event_sens': float(event_sens),
            'false_alarm_events': false_alarms_total,
            'fa_per_hour': float(fa_per_hour),
            'mean_latency_sec': mean_latency,
            'median_latency_sec': median_latency
        }

    def run_cohort_benchmark(
        self,
        methods: List[str] = None,
        patient_list: List[str] = None,
        max_windows_per_rec: int = None
    ) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
        """
        Executes complete benchmark across specified methods and patients.
        """
        all_methods = methods or ["E0_Frozen", "E1_TENT", "E2_EATA", "E3_SAR", "E8_ProposedFull"]
        patients = patient_list or sorted(list(self.recordings_by_patient.keys()))

        out_dir = os.path.join(PROJECT_ROOT, "experiments", "metrics")
        os.makedirs(out_dir, exist_ok=True)
        results_csv = os.path.join(out_dir, "patient_wise_benchmark_results.csv")

        patient_results = []

        print("=" * 80)
        print(f"EXECUTING SIENA COHORT BENCHMARK ACROSS {len(patients)} PATIENTS")
        print(f"Methods: {all_methods}")
        print("=" * 80)

        for m_idx, method in enumerate(all_methods):
            print(f"\n[{m_idx+1}/{len(all_methods)}] METHOD: {method}")
            for p_idx, pid in enumerate(patients):
                print(f"  -> Patient [{p_idx+1}/{len(patients)}]: {pid} ...", end=" ", flush=True)
                t0 = time.time()
                res = self.run_patient_evaluation(pid, method, max_windows_per_rec=max_windows_per_rec)
                res['method'] = method
                patient_results.append(res)
                lat_str = f"{res['mean_latency_sec']:.2f}s" if res['mean_latency_sec'] is not None else "--"
                print(f"Done ({res['t_elapsed_sec']:.1f}s, {res['fps']:.1f} win/s) | AUROC={res['auroc']:.4f} | AUPRC={res['auprc']:.4f} | EventSens={res['event_sens']*100:.1f}% ({res['detected_seizures']}/{res['total_seizures']}) | FA/h={res['fa_per_hour']:.1f} | Lat={lat_str}")

                # Save incremental results
                fieldnames = list(res.keys())
                write_header = not os.path.exists(results_csv)
                with open(results_csv, 'a' if not write_header else 'w', newline='', encoding='utf-8') as f:
                    writer = csv.DictWriter(f, fieldnames=fieldnames)
                    if write_header:
                        writer.writeheader()
                    writer.writerow(res)

        # Compute cohort summaries
        summary = self._compute_cohort_summary(patient_results, all_methods)
        summary_csv = os.path.join(out_dir, "overall_siena_benchmark_summary.csv")

        summary_fieldnames = list(summary[0].keys())
        with open(summary_csv, 'w', newline='', encoding='utf-8') as f:
            writer = csv.DictWriter(f, fieldnames=summary_fieldnames)
            writer.writeheader()
            writer.writerows(summary)

        print(f"\nCohort summary written to: {summary_csv}")
        return patient_results, summary

    def _compute_cohort_summary(
        self,
        patient_results: List[Dict[str, Any]],
        methods: List[str]
    ) -> List[Dict[str, Any]]:
        """
        Compute pooled and macro-averaged metrics across patients for each method.
        """
        summary_rows = []
        for method in methods:
            m_res = [r for r in patient_results if r['method'] == method]
            if not m_res:
                continue

            aurocs = [r['auroc'] for r in m_res]
            auprcs = [r['auprc'] for r in m_res]
            bal_accs = [r['balanced_acc'] for r in m_res]
            win_sens = [r['window_sens'] for r in m_res]
            win_specs = [r['window_spec'] for r in m_res]
            event_sens = [r['event_sens'] for r in m_res]
            fa_hrs = [r['fa_per_hour'] for r in m_res]
            lats = [r['mean_latency_sec'] for r in m_res if r['mean_latency_sec'] is not None]

            tot_sz = sum(r['total_seizures'] for r in m_res)
            det_sz = sum(r['detected_seizures'] for r in m_res)
            tot_h = sum(r['total_duration_hours'] for r in m_res)
            tot_fa = sum(r['false_alarm_events'] for r in m_res)

            tot_cand = sum(r.get('total_windows', 0) for r in m_res)
            tot_acc = sum(r.get('accepted_updates', 0) for r in m_res)
            tot_rej = sum(r.get('rejected_updates', 0) for r in m_res)
            tot_rb = sum(r.get('rollbacks', 0) for r in m_res)

            summary_rows.append({
                'method': method,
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
                'mean_detection_latency_sec': round(float(np.mean(lats)), 2) if lats else None,
                'median_detection_latency_sec': round(float(np.median(lats)), 2) if lats else None,
                'total_candidate_windows': tot_cand,
                'total_accepted_updates': tot_acc,
                'total_rejected_updates': tot_rej,
                'acceptance_rate_pct': round(float(tot_acc / tot_cand * 100.0), 2) if tot_cand > 0 else 0.0,
                'total_rollbacks': tot_rb
            })
        return summary_rows


def main():
    parser = argparse.ArgumentParser(description="Run complete Siena dataset patient-wise evaluation.")
    parser.add_argument("--siena-dir", type=str, default=r"D:\Sandhu_Siena_EEG")
    parser.add_argument("--stride", type=float, default=2.0)
    parser.add_argument("--methods", nargs="+", default=["E0_Frozen", "E1_TENT", "E2_EATA", "E3_SAR", "E8_ProposedFull"])
    parser.add_argument("--patients", nargs="+", default=None)
    parser.add_argument("--max-windows", type=int, default=None)
    args = parser.parse_args()

    bench = CompleteSienaBenchmark(
        siena_dir=args.siena_dir,
        stride_sec=args.stride
    )

    bench.run_cohort_benchmark(
        methods=args.methods,
        patient_list=args.patients,
        max_windows_per_rec=args.max_windows
    )


if __name__ == '__main__':
    main()
