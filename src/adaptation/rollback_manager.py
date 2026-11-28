"""
Rollback and Model Recovery Manager.
Maintains stable checkpoints and restores model weights when online divergence is detected.
"""

import copy
import torch
import torch.nn as nn
from typing import Dict, Any, Optional, Tuple


class RollbackManager:
    """
    Monitors online adaptation stability and restores stable checkpoints
    without accessing target domain labels.
    """

    def __init__(
        self,
        model: nn.Module,
        checkpoint_interval: int = 50,
        max_consecutive_rejections: int = 500,
        max_entropy_explosion: float = 0.65
    ):
        self.source_params = [p.clone().detach() for p in model.get_adaptable_parameters()]
        self.last_stable_params = [p.clone().detach() for p in model.get_adaptable_parameters()]
        self.checkpoint_interval = checkpoint_interval
        self.max_consecutive_rejections = max_consecutive_rejections
        self.max_entropy_explosion = max_entropy_explosion

        self.consecutive_rejections = 0
        self.accepted_updates_since_checkpoint = 0
        self.total_accepted_updates = 0
        self.total_rollbacks = 0
        self.rolling_entropies = []
        self.rollback_history = []

    def register_step(
        self,
        model: nn.Module,
        was_accepted: bool,
        signals: Dict[str, float],
        timestamp: float
    ) -> Tuple[bool, Optional[str]]:
        """
        Record step outcome and determine if rollback is triggered.
        Returns: (needs_rollback, reason)
        """
        if was_accepted:
            self.consecutive_rejections = 0
            self.accepted_updates_since_checkpoint += 1
            self.total_accepted_updates += 1

            # Update stable checkpoint after sustained successful adaptation
            if self.accepted_updates_since_checkpoint >= self.checkpoint_interval:
                self.last_stable_params = [p.clone().detach() for p in model.get_adaptable_parameters()]
                self.accepted_updates_since_checkpoint = 0
        else:
            self.consecutive_rejections += 1

        # Track rolling entropy over last 50 windows
        ent = signals.get('candidate_entropy', 0.0)
        self.rolling_entropies.append(ent)
        if len(self.rolling_entropies) > 50:
            self.rolling_entropies.pop(0)

        # Check Instability Condition 1: Sustained rolling entropy explosion after adaptation
        if self.total_accepted_updates > 0 and len(self.rolling_entropies) >= 50:
            mean_ent = sum(self.rolling_entropies) / len(self.rolling_entropies)
            if mean_ent >= self.max_entropy_explosion:
                self.total_rollbacks += 1
                reason = f"rolling_entropy_explosion_{mean_ent:.4f}_ge_{self.max_entropy_explosion}"
                self.rollback_history.append({'timestamp': timestamp, 'reason': reason, 'type': 'to_source'})
                self.rolling_entropies.clear()
                self.total_accepted_updates = 0
                return True, reason

        # Check Instability Condition 2: Extreme sustained rejection anomaly (>500 consecutive windows)
        if self.total_accepted_updates > 0 and self.consecutive_rejections >= self.max_consecutive_rejections:
            self.total_rollbacks += 1
            reason = f"sustained_anomaly_rejections_{self.consecutive_rejections}"
            self.rollback_history.append({'timestamp': timestamp, 'reason': reason, 'type': 'to_last_stable'})
            self.consecutive_rejections = 0
            return True, reason

        return False, None

    def execute_rollback(self, model: nn.Module, to_source: bool = False):
        """Restore model weights to stable or source checkpoint."""
        target_params = self.source_params if to_source else self.last_stable_params
        for p, p_saved in zip(model.get_adaptable_parameters(), target_params):
            p.data.copy_(p_saved.data)
