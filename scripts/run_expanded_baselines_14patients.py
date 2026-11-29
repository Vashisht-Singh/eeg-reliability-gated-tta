"""
Expanded 14-Patient Siena Cohort Baselines & Sensitivity-Preserving Gated TTA.
Addresses Reviewer Problem 1 (retaining seizure sensitivity while reducing false alarms)
and Problem 3 (adding T3A, SHOT, CoTTA, Quality-Gated Frozen, and Calibrated-Threshold Frozen).

Strictly target-label-free during adaptation and threshold selection.
Saves incremental patient-wise results to experiments/metrics/expanded_baselines_14patients.csv
and cohort summary (with 95% patient-level bootstrap CIs and paired Wilcoxon tests) to
experiments/metrics/expanded_baselines_summary.csv.
"""

import os
import sys
import copy
import time
from collections import deque
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score, precision_recall_curve, auc, balanced_accuracy_score, confusion_matrix
from scipy.stats import wilcoxon

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from scripts.run_calibrated_cohort_benchmark import FastCalibratedBenchmark
from src.adaptation.chronological_runner import ReliabilityGatedAdapter
from src.evaluation.event_metrics import merge_window_alarms, compute_event_metrics


def evaluate_predictions_with_threshold(
    bench: FastCalibratedBenchmark,
    patient_id: str,
    predictions: list,
    prob_threshold: float = 0.5,
) -> dict:
    """Isolated post-hoc evaluation supporting custom source-calibrated thresholds."""
    if not predictions:
        return {
            'auroc': 0.5, 'auprc': 0.0, 'balanced_acc': 0.5,
            'window_sens': 0.0, 'window_spec': 1.0,
            'event_sens': 0.0, 'detected_seizures': 0, 'total_seizures': 0,
            'false_alarm_events': 0, 'fa_per_hour': 0.0,
            'mean_latency_sec': None, 'median_latency_sec': None,
        }

    y_true, y_pred = [], []
    all_true_seizures = []
    rec_names = sorted(list(set(p['recording_id'] for p in predictions)))
    total_duration_hours = sum(
        float(rec['duration_hours'])
        for rec in bench.recordings_by_patient[patient_id]
        if rec['recording_id'] in rec_names
    )

    for rec_name in rec_names:
        true_szs = bench.ground_truth_events.get(rec_name, [])
        all_true_seizures.extend(true_szs)
        rec_preds = [p for p in predictions if p['recording_id'] == rec_name]
        for p in rec_preds:
            w_start, w_end = p['start_sec'], p['end_sec']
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
    pos_windows = int(np.sum(y_true == 1))
    neg_windows = int(np.sum(y_true == 0))

    if pos_windows > 0 and neg_windows > 0:
        auroc = float(roc_auc_score(y_true, y_pred))
        prec_arr, rec_arr, _ = precision_recall_curve(y_true, y_pred)
        auprc = float(auc(rec_arr, prec_arr))
    else:
        auroc = 0.5
        auprc = 0.0

    y_bin = (y_pred >= prob_threshold).astype(int)
    bal_acc = float(balanced_accuracy_score(y_true, y_bin))
    tn, fp, fn, tp = confusion_matrix(y_true, y_bin, labels=[0, 1]).ravel()
    win_sens = float(tp / (tp + fn)) if (tp + fn) > 0 else 0.0
    win_spec = float(tn / (tn + fp)) if (tn + fp) > 0 else 0.0

    matched_seizures_total = 0
    false_alarms_total = 0
    latencies_all = []

    for rec_name in rec_names:
        rec_preds = [p for p in predictions if p['recording_id'] == rec_name]
        true_szs = bench.ground_truth_events.get(rec_name, [])
        rec_dur_h = float([
            r['duration_hours'] for r in bench.recordings_by_patient[patient_id]
            if r['recording_id'] == rec_name
        ][0])

        merged_alarms = merge_window_alarms(
            rec_preds,
            prob_threshold=prob_threshold,
            min_event_duration_sec=4.0,
            merge_tolerance_sec=10.0,
        )
        ev_res = compute_event_metrics(merged_alarms, true_szs, rec_dur_h)
        matched_seizures_total += ev_res['detected_events']
        false_alarms_total += ev_res['false_alarm_events']
        if ev_res['detected_events'] > 0 and ev_res['mean_latency_sec'] > 0:
            latencies_all.append(ev_res['mean_latency_sec'])

    total_sz = len(all_true_seizures)
    event_sens = float(matched_seizures_total / total_sz) if total_sz > 0 else 1.0
    fa_per_hour = float(false_alarms_total / total_duration_hours) if total_duration_hours > 0 else 0.0

    return {
        'patient_id': patient_id,
        'total_hours': total_duration_hours,
        'pos_windows': pos_windows,
        'neg_windows': neg_windows,
        'auroc': auroc,
        'auprc': auprc,
        'balanced_acc': bal_acc,
        'window_sens': win_sens,
        'window_spec': win_spec,
        'event_sens': event_sens,
        'detected_seizures': matched_seizures_total,
        'total_seizures': total_sz,
        'false_alarm_events': false_alarms_total,
        'fa_per_hour': fa_per_hour,
        'mean_latency_sec': float(np.mean(latencies_all)) if latencies_all else None,
        'median_latency_sec': float(np.median(latencies_all)) if latencies_all else None,
    }


def run_batched_frozen_variant(
    bench: FastCalibratedBenchmark,
    patient_id: str,
    prob_threshold: float = 0.5,
    quality_gate: bool = False,
    batch_size: int = 128,
) -> dict:
    """Fast batched frozen inference with optional quality gating or calibrated threshold."""
    from src.data.edf_loader import IncrementalEDFLoader
    from src.data.channel_mapper import ChannelMapper

    model = bench._load_source_model()
    model.eval()
    p_recs = bench.recordings_by_patient.get(patient_id, [])
    predictions = []
    t_start = time.time()
    chunk_sec = 600.0
    hop = int(bench.stride_sec * bench.fs_target)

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
                is_valid = bench.preprocessor.check_signal_quality(w)[0] if quality_gate else True
                w_norm = bench.preprocessor.normalize(w)
                start_time = chunk_start + (w_idx / bench.fs_target)
                batch_x.append(w_norm)
                batch_meta.append((start_time, start_time + bench.window_sec, is_valid))

                if len(batch_x) == batch_size:
                    x_t = torch.from_numpy(np.stack(batch_x, axis=0)).to(bench.device)
                    with torch.no_grad():
                        probs = model.predict_proba(x_t).squeeze(-1).cpu().numpy()
                    for (st, en, is_ok), pr in zip(batch_meta, probs):
                        predictions.append({
                            'patient_id': patient_id, 'recording_id': edf_name,
                            'start_sec': st, 'end_sec': en,
                            'probability': float(pr) if is_ok else 0.0,
                            'updated': False,
                        })
                    batch_x.clear()
                    batch_meta.clear()

            if batch_x:
                x_t = torch.from_numpy(np.stack(batch_x, axis=0)).to(bench.device)
                with torch.no_grad():
                    probs = model.predict_proba(x_t).squeeze(-1).cpu().numpy()
                for (st, en, is_ok), pr in zip(batch_meta, probs):
                    predictions.append({
                        'patient_id': patient_id, 'recording_id': edf_name,
                        'start_sec': st, 'end_sec': en,
                        'probability': float(pr) if is_ok else 0.0,
                        'updated': False,
                    })

    t_elapsed = time.time() - t_start
    eval_metrics = evaluate_predictions_with_threshold(bench, patient_id, predictions, prob_threshold=prob_threshold)
    eval_metrics['fps'] = len(predictions) / max(1e-4, t_elapsed)
    eval_metrics['t_elapsed_sec'] = t_elapsed
    eval_metrics.update({
        'total_windows': len(predictions),
        'accepted_updates': 0,
        'rejected_updates': 0,
        'rollbacks': 0,
    })
    return eval_metrics


class T3AAdapter:
    """
    Test-Time Classifier Adjustment Module (Iwasawa & Matsuo, NeurIPS 2021).
    Adapts the final linear decision boundary via class-conditional feature prototypes
    without backpropagation.
    """

    def __init__(self, model: nn.Module, filter_k: int = 20, device: str = "cuda"):
        self.model = model
        self.model.eval()
        self.device = device
        self.filter_k = filter_k

        # Extract linear head weights from classifier[4] (Linear(128, 1))
        lin_head = self.model.classifier[4]
        w = lin_head.weight.detach().squeeze(0)  # (128,)
        self.logit_scale = float(torch.norm(w).item())
        w_pos = F.normalize(w, dim=0)
        w_neg = -w_pos

        # Each support set holds tuples of (entropy, normalized_feature)
        self.supports = {
            0: [(0.0, w_neg.clone())],
            1: [(0.0, w_pos.clone())],
        }

    def step(self, x: torch.Tensor) -> tuple:
        with torch.no_grad():
            z = self.model.global_pool(self.model.features(x)).squeeze(-1)
            h = self.model.classifier[:3](z)  # (1, 128) after LayerNorm + GELU
            h_norm = F.normalize(h, dim=-1).squeeze(0)

            c0 = F.normalize(torch.stack([item[1] for item in self.supports[0]], dim=0).mean(dim=0), dim=0)
            c1 = F.normalize(torch.stack([item[1] for item in self.supports[1]], dim=0).mean(dim=0), dim=0)

            logit = self.logit_scale * (torch.dot(h_norm, c1) - torch.dot(h_norm, c0))
            prob = float(torch.sigmoid(logit).item())

            p_clamped = np.clip(prob, 1e-6, 1.0 - 1e-6)
            entropy = float(-(p_clamped * np.log(p_clamped) + (1.0 - p_clamped) * np.log(1.0 - p_clamped)))
            yhat = 1 if prob >= 0.5 else 0

            self.supports[yhat].append((entropy, h_norm.detach().clone()))
            if len(self.supports[yhat]) > self.filter_k:
                self.supports[yhat].sort(key=lambda item: item[0])
                self.supports[yhat] = self.supports[yhat][:self.filter_k]

        return prob, {'updated': True, 'rollback_triggered': False}


class SHOTAdapter:
    """
    Source Hypothesis Transfer (Liang et al., ICML 2020), online chronological TTA.
    Minimizes prediction entropy + marginal class-diversity regularization on BN affine params.
    """

    def __init__(self, model: nn.Module, lr: float = 1e-4, ema_alpha: float = 0.95, device: str = "cuda"):
        self.model = model
        self.model.eval()
        self.device = device
        self.ema_alpha = ema_alpha
        self.running_mean_p = 0.1

        for p in self.model.parameters():
            p.requires_grad_(False)
        adapt_params = self.model.get_adaptable_parameters()
        for p in adapt_params:
            p.requires_grad_(True)
        self.optimizer = torch.optim.Adam(adapt_params, lr=lr)

    def step(self, x: torch.Tensor) -> tuple:
        with torch.no_grad():
            prob_pred = float(self.model.predict_proba(x).item())

        self.optimizer.zero_grad()
        logits = self.model(x).squeeze(-1)
        p = torch.sigmoid(logits).clamp(1e-6, 1.0 - 1e-6)
        ent = -(p * torch.log(p) + (1.0 - p) * torch.log(1.0 - p)).mean()

        # Differentiable marginal diversity term (maximizes H(mean_p), prevents collapse)
        p_bar = self.ema_alpha * self.running_mean_p + (1.0 - self.ema_alpha) * p.mean()
        p_bar = p_bar.clamp(1e-6, 1.0 - 1e-6)
        div = (p_bar * torch.log(p_bar) + (1.0 - p_bar) * torch.log(1.0 - p_bar))
        loss = ent + div
        loss.backward()
        self.optimizer.step()

        self.running_mean_p = float(p_bar.detach().item())
        return prob_pred, {'updated': True, 'rollback_triggered': False}


class CoTTAAdapter:
    """
    Continual Test-Time Adaptation (Wang et al., CVPR 2022).
    Uses EMA teacher pseudo-labeling with augmentation consistency and stochastic restoration.
    """

    def __init__(self, model: nn.Module, lr: float = 1e-4, ema_alpha: float = 0.999, restore_p: float = 0.01, device: str = "cuda"):
        self.student = model
        self.student.eval()
        self.teacher = copy.deepcopy(model).to(device)
        self.teacher.eval()
        self.device = device
        self.ema_alpha = ema_alpha
        self.restore_p = restore_p

        for p in self.teacher.parameters():
            p.requires_grad_(False)
        for p in self.student.parameters():
            p.requires_grad_(False)
        self.adapt_params = self.student.get_adaptable_parameters()
        self.source_params = [p.detach().clone() for p in self.adapt_params]
        for p in self.adapt_params:
            p.requires_grad_(True)
        self.optimizer = torch.optim.Adam(self.adapt_params, lr=lr)

    def step(self, x: torch.Tensor) -> tuple:
        with torch.no_grad():
            p_teacher = self.teacher.predict_proba(x).clamp(1e-6, 1.0 - 1e-6)
            prob_pred = float(p_teacher.item())

        # Mild EEG augmentation: Gaussian jitter + channel gain perturbation
        noise = 0.05 * torch.randn_like(x)
        scale = 1.0 + 0.05 * torch.randn((x.shape[0], x.shape[1], 1), device=x.device)
        x_aug = x * scale + noise

        self.optimizer.zero_grad()
        p_student = torch.sigmoid(self.student(x_aug).squeeze(-1)).clamp(1e-6, 1.0 - 1e-6)
        # Symmetric cross-entropy consistency
        loss = -(p_teacher * torch.log(p_student) + (1.0 - p_teacher) * torch.log(1.0 - p_student)).mean()
        loss.backward()
        self.optimizer.step()

        # EMA teacher update & stochastic parameter restoration
        with torch.no_grad():
            for pt, ps in zip(self.teacher.get_adaptable_parameters(), self.adapt_params):
                pt.data.mul_(self.ema_alpha).add_(ps.data, alpha=1.0 - self.ema_alpha)
            for ps, p0 in zip(self.adapt_params, self.source_params):
                mask = torch.rand_like(ps.data) < self.restore_p
                ps.data[mask] = p0.data[mask]

        return prob_pred, {'updated': True, 'rollback_triggered': False}


class QualityEntropyFisherAdapter(ReliabilityGatedAdapter):
    """
    Sensitivity-preserving gated TTA: retains only Quality + Entropy [0.10, 0.45] gates
    and optionally adds a Fisher/L2 parameter anchor toward source weights.
    """

    def __init__(self, model: nn.Module, lr: float = 1e-4, fisher_weight: float = 0.0, device: str = "cuda"):
        super().__init__(
            model=model,
            lr=lr,
            entropy_min=0.10,
            entropy_max=0.45,
            max_divergence=999.0,
            max_parameter_delta=999.0,
            device=device,
        )
        # Disable prevalence gate & rollback (matches A3_QualityEntropy)
        self.gate.max_positive_rate = 1.0
        self.gate.min_positive_rate = 0.0
        self.rollback_mgr.max_consecutive_rejections = 999999
        self.rollback_mgr.max_entropy_explosion = 999.0
        self.fisher_weight = fisher_weight
        self.source_adapt_params = [p.detach().clone() for p in self.model.get_adaptable_parameters()]
        if self.fisher_weight > 0.0:
            for p in self.incumbent_adaptable:
                p.requires_grad_(True)
            self.incumbent_optimizer = torch.optim.Adam(self.incumbent_adaptable, lr=lr)

    def step(self, x: torch.Tensor, timestamp: float = 0.0, quality_metrics: dict = None) -> tuple:
        if self.fisher_weight <= 0.0:
            prob = self.predict(x)
            adapt_info = self.adapt(x, quality_metrics=quality_metrics)
            return prob, adapt_info

        # Predict-First
        self.model.eval()
        with torch.no_grad():
            prob_t = self.model.predict_proba(x)
            prob = float(prob_t.item())
        self.gate.recent_predictions.append(prob)

        is_valid = (quality_metrics or {}).get('is_valid_quality', 1.0) == 1.0
        p_clamped = max(1e-6, min(1.0 - 1e-6, prob))
        entropy = -(p_clamped * np.log(p_clamped) + (1.0 - p_clamped) * np.log(1.0 - p_clamped))

        # Gate 1 (Quality) + Gate 2 (Entropy [0.10, 0.45])
        if not is_valid or not (0.10 <= entropy <= 0.45):
            return prob, {'updated': False, 'rollback_triggered': False}

        # Anchored adaptation step
        self.incumbent_optimizer.zero_grad()
        logits = self.model(x).squeeze(-1)
        p = torch.sigmoid(logits).clamp(1e-6, 1.0 - 1e-6)
        ent_loss = -(p * torch.log(p) + (1.0 - p) * torch.log(1.0 - p)).mean()
        anchor_loss = 0.0
        for p_cur, p_src in zip(self.incumbent_adaptable, self.source_adapt_params):
            anchor_loss = anchor_loss + torch.sum((p_cur - p_src) ** 2)
        loss = ent_loss + self.fisher_weight * anchor_loss
        loss.backward()
        self.incumbent_optimizer.step()

        return prob, {'updated': True, 'rollback_triggered': False}


def run_streaming_method(bench: FastCalibratedBenchmark, patient_id: str, method_name: str) -> dict:
    model = bench._load_source_model()
    if method_name == "B3_T3A":
        adapter = T3AAdapter(model, filter_k=20, device=str(bench.device))
    elif method_name == "B4_SHOT":
        adapter = SHOTAdapter(model, lr=1e-4, device=str(bench.device))
    elif method_name == "B5_CoTTA":
        adapter = CoTTAAdapter(model, lr=1e-4, device=str(bench.device))
    elif method_name == "E8_QualityEntropy":
        adapter = QualityEntropyFisherAdapter(model, lr=1e-4, fisher_weight=0.0, device=str(bench.device))
    elif method_name == "E8_QualityEntropy_Fisher":
        adapter = QualityEntropyFisherAdapter(model, lr=1e-4, fisher_weight=200.0, device=str(bench.device))
    else:
        raise ValueError(f"Unknown streaming method: {method_name}")

    predictions = []
    stats = {'total_windows': 0, 'accepted_updates': 0, 'rejected_updates': 0, 'rollbacks': 0}
    t_start = time.time()

    for win in bench.stream_patient_windows(patient_id):
        x = win['x']
        if isinstance(adapter, QualityEntropyFisherAdapter):
            prob, info = adapter.step(x, timestamp=win['start_sec'], quality_metrics=win['quality_metrics'])
        else:
            prob, info = adapter.step(x)

        updated = info.get('updated', False)
        if updated:
            stats['accepted_updates'] += 1
        else:
            stats['rejected_updates'] += 1
        if info.get('rollback_triggered', False):
            stats['rollbacks'] += 1
        stats['total_windows'] += 1

        predictions.append({
            'patient_id': patient_id,
            'recording_id': win['recording_id'],
            'start_sec': win['start_sec'],
            'end_sec': win['end_sec'],
            'probability': prob,
            'updated': updated,
        })

    t_elapsed = time.time() - t_start
    eval_metrics = evaluate_predictions_with_threshold(bench, patient_id, predictions, prob_threshold=0.5)
    eval_metrics['fps'] = len(predictions) / max(1e-4, t_elapsed)
    eval_metrics['t_elapsed_sec'] = t_elapsed
    eval_metrics.update(stats)
    return eval_metrics


def bootstrap_ci(values: np.ndarray, n_boot: int = 2000, seed: int = 42) -> tuple:
    rng = np.random.default_rng(seed)
    vals = np.asarray(values, dtype=float)
    vals = vals[~np.isnan(vals)]
    if len(vals) == 0:
        return (np.nan, np.nan)
    boots = [np.mean(rng.choice(vals, size=len(vals), replace=True)) for _ in range(n_boot)]
    return (float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5)))


def compute_summary(results_csv: str, ref_csv: str, summary_csv: str):
    df = pd.read_csv(results_csv).drop_duplicates(subset=['patient_id', 'method'], keep='last')
    ref_df = pd.read_csv(ref_csv).drop_duplicates(subset=['patient_id', 'method'], keep='last')
    e0_ref = ref_df[ref_df['method'] == 'E0_Frozen'].sort_values('patient_id')
    e8_ref = ref_df[ref_df['method'] == 'E8_ProposedFull'].sort_values('patient_id')

    rows = []
    for method, grp in df.groupby('method', sort=False):
        grp_s = grp.sort_values('patient_id')
        tot_sz = grp['total_seizures'].sum()
        det_sz = grp['detected_seizures'].sum()
        tot_fa = grp['false_alarm_events'].sum()
        tot_hrs = grp['total_hours'].sum()

        auroc_lo, auroc_hi = bootstrap_ci(grp['auroc'].values)
        fa_lo, fa_hi = bootstrap_ci(grp['fa_per_hour'].values)

        p_auroc_vs_e0 = np.nan
        p_fa_vs_e0 = np.nan
        if len(grp_s) == len(e0_ref) and list(grp_s['patient_id']) == list(e0_ref['patient_id']):
            try:
                _, p_auroc_vs_e0 = wilcoxon(grp_s['auroc'].values, e0_ref['auroc'].values)
            except Exception:
                pass
            try:
                _, p_fa_vs_e0 = wilcoxon(grp_s['fa_per_hour'].values, e0_ref['fa_per_hour'].values)
            except Exception:
                pass

        rows.append({
            'method': method,
            'patients': len(grp),
            'mean_auroc': float(grp['auroc'].mean()),
            'auroc_ci95_lo': auroc_lo,
            'auroc_ci95_hi': auroc_hi,
            'mean_auprc': float(grp['auprc'].mean()),
            'mean_bal_acc': float(grp['balanced_acc'].mean()),
            'mean_win_sens': float(grp['window_sens'].mean()),
            'mean_win_spec': float(grp['window_spec'].mean()),
            'micro_event_sens': float(det_sz / tot_sz) if tot_sz > 0 else 0.0,
            'detected_seizures': int(det_sz),
            'total_seizures': int(tot_sz),
            'micro_fa_per_hour': float(tot_fa / tot_hrs) if tot_hrs > 0 else 0.0,
            'macro_fa_per_hour': float(grp['fa_per_hour'].mean()),
            'fa_ci95_lo': fa_lo,
            'fa_ci95_hi': fa_hi,
            'total_false_alarms': int(tot_fa),
            'update_rate_pct': float(100.0 * grp['accepted_updates'].sum() / max(1, grp['total_windows'].sum())),
            'wilcoxon_p_auroc_vs_e0': float(p_auroc_vs_e0) if not np.isnan(p_auroc_vs_e0) else np.nan,
            'wilcoxon_p_fa_vs_e0': float(p_fa_vs_e0) if not np.isnan(p_fa_vs_e0) else np.nan,
        })

    sum_df = pd.DataFrame(rows)
    sum_df.to_csv(summary_csv, index=False)
    print("\n=== EXPANDED 14-PATIENT BASELINES SUMMARY ===")
    print(sum_df.to_string(index=False))


def main():
    source_ckpt = r"D:\EEG_Research\models\source_calibrated\best_model.pt"
    results_csv = r"D:\EEG_Research\experiments\metrics\expanded_baselines_14patients.csv"
    ref_csv = r"D:\EEG_Research\experiments\metrics\calibrated_patient_wise_results.csv"
    summary_csv = r"D:\EEG_Research\experiments\metrics\expanded_baselines_summary.csv"

    bench = FastCalibratedBenchmark(source_ckpt=source_ckpt, stride_sec=4.0)
    patients = sorted(bench.recordings_by_patient.keys())

    methods = [
        "B1_Frozen_CalibratedTau",
        "B2_Frozen_QualityGated",
        "B3_T3A",
        "B4_SHOT",
        "B5_CoTTA",
        "E8_QualityEntropy",
        "E8_QualityEntropy_Fisher",
    ]

    done_pairs = set()
    if os.path.exists(results_csv):
        existing = pd.read_csv(results_csv)
        for _, r in existing.iterrows():
            done_pairs.add((str(r['patient_id']), str(r['method'])))

    for method in methods:
        print(f"\n>>> Running {method} across {len(patients)} Siena patients <<<", flush=True)
        for pid in patients:
            if (pid, method) in done_pairs:
                print(f"  [SKIP] {pid} - {method}", flush=True)
                continue

            if method == "B1_Frozen_CalibratedTau":
                res = run_batched_frozen_variant(bench, pid, prob_threshold=0.4406, quality_gate=False)
            elif method == "B2_Frozen_QualityGated":
                res = run_batched_frozen_variant(bench, pid, prob_threshold=0.50, quality_gate=True)
            else:
                res = run_streaming_method(bench, pid, method)

            res['method'] = method
            print(
                f"  [{pid}] AUROC={res['auroc']:.4f} | AUPRC={res['auprc']:.4f} | "
                f"EvSens={res['detected_seizures']}/{res['total_seizures']} | "
                f"FA/hr={res['fa_per_hour']:.2f} | Upd={res['accepted_updates']}/{res['total_windows']}",
                flush=True,
            )

            row_df = pd.DataFrame([res])
            header = not os.path.exists(results_csv)
            row_df.to_csv(results_csv, mode='a', header=header, index=False)

    compute_summary(results_csv, ref_csv, summary_csv)


if __name__ == "__main__":
    main()
