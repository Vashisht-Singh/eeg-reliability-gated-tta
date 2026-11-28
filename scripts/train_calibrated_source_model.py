"""
Separate Source-Model Development Experiment (Part L, Item 22).
Trains a properly calibrated CHB-MIT source model without modifying models/source/best_model.pt.
Fixes two defects identified in the original source training script:
  1. Stratified background sampling across ALL training patients (not only chb01).
  2. Unweighted BCEWithLogitsLoss on the 1:1 balanced training set (eliminating extreme +logit bias).
Validates strict patient-level split (including chb01/chb21 binding) and reports
CHB-MIT validation calibration, Youden threshold, and held-out source_test performance.
"""

import os
import sys
import csv
import json
import time
import random
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from sklearn.metrics import roc_auc_score, average_precision_score, balanced_accuracy_score, roc_curve, brier_score_loss

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from src.models.eeg_cnn import EEG1DCNN
from src.data.source_dataset import CHBMITWindowDataset


def set_seed(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def eval_loader(model, loader, device):
    model.eval()
    y_true, y_prob = [], []
    with torch.no_grad():
        for batch in loader:
            x, y = batch[0].to(device), batch[1]
            p = model.predict_proba(x).squeeze(-1).cpu().numpy()
            y_prob.extend(p.tolist())
            y_true.extend(y.numpy().tolist())
    y_true = np.array(y_true, dtype=int)
    y_prob = np.array(y_prob, dtype=float)
    auroc = float(roc_auc_score(y_true, y_prob))
    auprc = float(average_precision_score(y_true, y_prob))
    bal_acc_05 = float(balanced_accuracy_score(y_true, (y_prob >= 0.5).astype(int)))
    tpr_05 = float((y_prob[y_true == 1] >= 0.5).mean())
    fpr_05 = float((y_prob[y_true == 0] >= 0.5).mean())
    brier = float(brier_score_loss(y_true, y_prob))
    fpr, tpr, thresh = roc_curve(y_true, y_prob)
    best_idx = int(np.argmax(tpr - fpr))
    youden_tau = float(thresh[best_idx])
    return {
        'auroc': auroc,
        'auprc': auprc,
        'bal_acc_05': bal_acc_05,
        'tpr_05': tpr_05,
        'fpr_05': fpr_05,
        'brier': brier,
        'youden_tau': youden_tau,
        'youden_tpr': float(tpr[best_idx]),
        'youden_fpr': float(fpr[best_idx])
    }


def main():
    set_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Training Calibrated CHB-MIT Source Model on {device}...")

    manifest_file = os.path.join(PROJECT_ROOT, "data", "manifests", "source_window_manifest.csv")
    with open(manifest_file, 'r', encoding='utf-8') as f:
        all_rows = list(csv.DictReader(f))

    train_rows = [w for w in all_rows if w.get('split') == 'train']
    val_rows = [w for w in all_rows if w.get('split') == 'val']
    test_rows = [w for w in all_rows if w.get('split') == 'source_test']

    # Verify patient-level independence (chb01 and chb21 both in train)
    train_subjs = set(w['subject_id'] for w in train_rows)
    val_subjs = set(w['subject_id'] for w in val_rows)
    test_subjs = set(w['subject_id'] for w in test_rows)
    assert len(train_subjs & val_subjs) == 0, "Train/Val patient overlap!"
    assert len(train_subjs & test_subjs) == 0, "Train/Test patient overlap!"
    assert 'chb01' in train_subjs and 'chb21' in train_subjs, "chb01/chb21 must be bound in train!"
    print(f"Patient splits verified: Train={len(train_subjs)} subjs, Val={len(val_subjs)} subjs, Test={len(test_subjs)} subjs")

    # Stratified balanced sampling across ALL train patients
    train_pos = [w for w in train_rows if str(w.get('label')) == '1']
    train_neg = [w for w in train_rows if str(w.get('label')) != '1']
    rng = random.Random(42)
    train_neg_sample = rng.sample(train_neg, min(len(train_pos), len(train_neg)))
    train_balanced = train_pos + train_neg_sample
    rng.shuffle(train_balanced)

    # Stratified val and test subsets (preserve all seizures + 3x background for realistic evaluation)
    val_pos = [w for w in val_rows if str(w.get('label')) == '1']
    val_neg = rng.sample([w for w in val_rows if str(w.get('label')) != '1'], min(len(val_pos) * 4, len(val_rows) - len(val_pos)))
    val_eval = val_pos + val_neg

    test_pos = [w for w in test_rows if str(w.get('label')) == '1']
    test_neg = rng.sample([w for w in test_rows if str(w.get('label')) != '1'], min(len(test_pos) * 4, len(test_rows) - len(test_pos)))
    test_eval = test_pos + test_neg

    print(f"Train balanced: {len(train_pos)} pos + {len(train_neg_sample)} neg = {len(train_balanced)}")
    print(f"Val eval: {len(val_pos)} pos + {len(val_neg)} neg = {len(val_eval)}")
    print(f"Source Test eval: {len(test_pos)} pos + {len(test_neg)} neg = {len(test_eval)}")

    train_ds = CHBMITWindowDataset(train_balanced, cache_in_memory=False)
    val_ds = CHBMITWindowDataset(val_eval, cache_in_memory=False)
    test_ds = CHBMITWindowDataset(test_eval, cache_in_memory=False)

    train_dl = DataLoader(train_ds, batch_size=64, shuffle=True, drop_last=True, num_workers=0, pin_memory=(device.type == 'cuda'))
    val_dl = DataLoader(val_ds, batch_size=128, shuffle=False, num_workers=0, pin_memory=(device.type == 'cuda'))
    test_dl = DataLoader(test_ds, batch_size=128, shuffle=False, num_workers=0, pin_memory=(device.type == 'cuda'))

    model = EEG1DCNN().to(device)
    criterion = nn.BCEWithLogitsLoss()  # Unweighted since train set is 1:1 balanced
    optimizer = torch.optim.AdamW(model.parameters(), lr=5e-4, weight_decay=1e-4)
    epochs = 6
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-5)

    out_dir = os.path.join(PROJECT_ROOT, "models", "source_calibrated")
    os.makedirs(out_dir, exist_ok=True)
    best_auroc = -1.0
    best_metrics = None
    history = []

    for ep in range(1, epochs + 1):
        t0 = time.time()
        model.train()
        total_loss = 0.0
        for batch in train_dl:
            x, y = batch[0].to(device), batch[1].float().unsqueeze(-1).to(device)
            optimizer.zero_grad()
            logits = model(x)
            loss = criterion(logits, y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            total_loss += float(loss.item())
        scheduler.step()

        val_met = eval_loader(model, val_dl, device)
        val_met['epoch'] = ep
        val_met['train_loss'] = total_loss / len(train_dl)
        val_met['elapsed_sec'] = round(time.time() - t0, 1)
        history.append(val_met)
        print(f"Epoch {ep}/{epochs} ({val_met['elapsed_sec']}s) | Loss={val_met['train_loss']:.4f} | Val AUROC={val_met['auroc']:.4f} | Val AUPRC={val_met['auprc']:.4f} | BalAcc@0.5={val_met['bal_acc_05']:.4f} (TPR={val_met['tpr_05']:.3f}, FPR={val_met['fpr_05']:.3f}) | Brier={val_met['brier']:.4f}")

        if val_met['auroc'] > best_auroc:
            best_auroc = val_met['auroc']
            best_metrics = val_met
            torch.save({'model_state_dict': model.state_dict(), 'epoch': ep, 'val_metrics': val_met}, os.path.join(out_dir, "best_model.pt"))

    # Evaluate best checkpoint on held-out source_test
    best_state = torch.load(os.path.join(out_dir, "best_model.pt"), map_location=device)
    model.load_state_dict(best_state['model_state_dict'])
    test_met = eval_loader(model, test_dl, device)
    print("\nHeld-Out CHB-MIT Source Test Metrics (chb12, chb13, chb17, chb24):")
    for k, v in test_met.items():
        print(f"  {k}: {v:.4f}" if isinstance(v, float) else f"  {k}: {v}")

    report = {
        'train_samples': len(train_balanced),
        'val_samples': len(val_eval),
        'test_samples': len(test_eval),
        'best_val_metrics': best_metrics,
        'source_test_metrics': test_met,
        'history': history
    }
    with open(os.path.join(out_dir, "source_validation_report.json"), 'w', encoding='utf-8') as f:
        json.dump(report, f, indent=2)
    print(f"Saved calibrated source checkpoint and report to {out_dir}")


if __name__ == '__main__':
    main()
