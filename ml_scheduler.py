import pandas as pd

from riscv_scheduler import RiscvScheduler
from dataset_utils import extract_features, FEATURE_COLUMNS


# ============================================================
# ML-GUIDED A* SCHEDULER
# ============================================================

class MLHeuristicScheduler(RiscvScheduler):
    """
    Extend the RISC-V instruction scheduler with an ML-based
    heuristic that predicts the remaining pipeline stalls.
    """

    def __init__(self, instructions, model,
                 features=FEATURE_COLUMNS, scaler=None):

        super().__init__(instructions)

        self.model = model
        self.features = features
        self.scaler = scaler

        # Track heuristic evaluations
        self.heuristic_calls = 0

    def heuristic(self, state):
        """
        Estimate the remaining scheduling cost as the number
        of unscheduled instructions plus the predicted number
        of remaining stalls.
        """

        self.heuristic_calls += 1

        remaining = len(self.instrs) - len(state)

        # Goal state
        if remaining == 0:
            return 0

        # Extract state-level features
        state_features = extract_features(self, state)

        # Preserve training feature order
        X = pd.DataFrame(
            [state_features],
            columns=self.features
        )

        # Scale features when required
        if self.scaler is not None:
            X = self.scaler.transform(X)

        # Predict remaining stalls
        predicted_stalls = float(self.model.predict(X)[0])

        # Remaining stalls cannot be negative
        predicted_stalls = max(0.0, predicted_stalls)

        return remaining + predicted_stalls
