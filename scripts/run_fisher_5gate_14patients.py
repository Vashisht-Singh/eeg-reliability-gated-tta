"""
Tests Critical Reviewer Question C:
Does combining Fisher regularization (lambda=200) with the Full 5-Gate + Rollback
framework (E8_ProposedFull_Fisher) yield a better sensitivity vs. false-alarm
operating point across all 14 Siena patients?
Appends results to experiments/metrics/expanded_baselines_14patients.csv.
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

from scripts.run_calibrated_cohort_benchmark import FastCalibratedBenchmark
from scripts.run_expanded_baselines_14patients import evaluate_predictions_with_threshold, compute_summary
from src.adaptation.chronological_runner import ReliabilityGatedAdapter
from src.adaptation.tent_adapter import binary_entropy


class ProposedFullFisherAdapter(ReliabilityGatedAdapter):
    """Full 5-Gate + Rollback with Fisher/L2 source anchor (lambda=200) in candidate updates."""

    def __init__(self, model, lr=1e-4, fisher_weight=200.0, device="cuda"):
        super().__init__(
            model=model,
            lr=lr,
            entropy_min=0.10,
            entropy_max=0.45,
            max_divergence=0.05,
            max_parameter_delta=0.05,
            device=device,
        )
        self.fisher_weight = fisher_weight
        self.source_adapt_params = [p.detach().clone() for p in self.model.get_adaptable_parameters()]

    def adapt(self, x: torch.Tensor, quality_metrics=None) -> dict:
        self.stats['total_candidates'] += 1
        quality_metrics = quality_metrics or {'is_valid_quality': 1.0}

        # Sync candidate to incumbent
        for p_c, p_i in zip(self.candidate_adaptable, self.incumbent_adaptable):
            p_c.data.copy_(p_i.data)

        self.candidate_model.eval()
        x_tensor = x.to(self.device)
        if x_tensor.ndim == 2:
            x_tensor = x_tensor.unsqueeze(0)

        self.candidate_optimizer.zero_grad()
        cand_logits = self.candidate_model(x_tensor)
        cand_prob = torch.sigmoid(cand_logits)
        ent_loss = binary_entropy(cand_prob).mean()
        anchor_loss = 0.0
        for p_c, p_src in zip(self.candidate_adaptable, self.source_adapt_params):
            anchor_loss = anchor_loss + torch.sum((p_c - p_src) ** 2)
        cand_loss = ent_loss + self.fisher_weight * anchor_loss
        cand_loss.backward()
        self.candidate_optimizer.step()

        accepted, decision_reason, signals = self.gate.evaluate_candidate(
            x_window=x_tensor,
            incumbent_model=self.model,
            candidate_model=self.candidate_model,
            candidate_params=self.candidate_adaptable,
            incumbent_params=self.incumbent_adaptable,
            quality_metrics=quality_metrics,
        )

        if accepted:
            for p_i, p_c in zip(self.incumbent_adaptable, self.candidate_adaptable):
                p_i.data.copy_(p_c.data)
            self.stats['accepted_updates'] += 1
        else:
            self.stats['rejected_updates'] += 1

        needs_rb, rb_reason = self.rollback_mgr.register_step(
            self.model, accepted, signals, timestamp=float(self.stats['total_candidates'])
        )
        if needs_rb:
            to_src = (rb_reason is not None and "rolling_entropy_explosion" in rb_reason)
            self.rollback_mgr.execute_rollback(self.model, to_source=to_src)
            self.stats['rollbacks'] += 1

        return {
            'updated': accepted,
            'decision_reason': decision_reason,
            'rollback_triggered': needs_rb,
        }


def main():
    source_ckpt = r"D:\EEG_Research\models\source_calibrated\best_model.pt"
    results_csv = r"D:\EEG_Research\experiments\metrics\expanded_baselines_14patients.csv"
    ref_csv = r"D:\EEG_Research\experiments\metrics\calibrated_patient_wise_results.csv"
    summary_csv = r"D:\EEG_Research\experiments\metrics\expanded_baselines_summary.csv"

    bench = FastCalibratedBenchmark(source_ckpt=source_ckpt, stride_sec=4.0)
    patients = sorted(bench.recordings_by_patient.keys())
    method = "E8_ProposedFull_Fisher"

    done_pairs = set()
    if os.path.exists(results_csv):
        existing = pd.read_csv(results_csv)
        for _, r in existing.iterrows():
            done_pairs.add((str(r['patient_id']), str(r['method'])))

    print(f"\n>>> Running {method} across {len(patients)} Siena patients <<<", flush=True)
    for pid in patients:
        if (pid, method) in done_pairs:
            print(f"  [SKIP] {pid} - {method}", flush=True)
            continue

        model = bench._load_source_model()
        adapter = ProposedFullFisherAdapter(model, lr=1e-4, fisher_weight=200.0, device=str(bench.device))
        predictions = []
        stats = {'total_windows': 0, 'accepted_updates': 0, 'rejected_updates': 0, 'rollbacks': 0}
        t_start = time.time()

        for win in bench.stream_patient_windows(pid):
            x = win['x']
            prob = adapter.predict(x)
            info = adapter.adapt(x, quality_metrics=win['quality_metrics'])
            updated = info.get('updated', False)
            if updated:
                stats['accepted_updates'] += 1
            else:
                stats['rejected_updates'] += 1
            if info.get('rollback_triggered', False):
                stats['rollbacks'] += 1
            stats['total_windows'] += 1
            predictions.append({
                'patient_id': pid,
                'recording_id': win['recording_id'],
                'start_sec': win['start_sec'],
                'end_sec': win['end_sec'],
                'probability': prob,
                'updated': updated,
            })

        t_elapsed = time.time() - t_start
        res = evaluate_predictions_with_threshold(bench, pid, predictions, prob_threshold=0.5)
        res['fps'] = len(predictions) / max(1e-4, t_elapsed)
        res['t_elapsed_sec'] = t_elapsed
        res.update(stats)
        res['method'] = method

        print(
            f"  [{pid}] AUROC={res['auroc']:.4f} | EvSens={res['detected_seizures']}/{res['total_seizures']} | "
            f"FA/hr={res['fa_per_hour']:.2f} | Upd={res['accepted_updates']}/{res['total_windows']} | RB={res['rollbacks']}",
            flush=True,
        )
        row_df = pd.DataFrame([res])
        row_df.to_csv(results_csv, mode='a', header=False, index=False)

    compute_summary(results_csv, ref_csv, summary_csv)


if __name__ == "__main__":
    main()
