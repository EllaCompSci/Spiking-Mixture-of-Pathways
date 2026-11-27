import numpy as np

from typing import Optional
from ml_genn.communicators import Communicator
from ml_genn.metrics import Metric, MetricState


class _AccuracyState(MetricState):
    def __init__(self):
        self.total = 0
        self.correct = 0

    @property
    def result(self):
        return None if self.total == 0 else self.correct / self.total


class ResponseAccuracy(Metric):
    """Trial-level accuracy for per-timestep labels
    (0 = fixation, 1..C = response class, -1 = padding):
    argmax of the readout vs. each trial's response class."""
    def update(self, state: MetricState, y_true: np.ndarray,
               y_pred: np.ndarray, communicator: Optional[Communicator]):
        y_true = np.asarray(y_true)
        label = np.where(y_true > 0, y_true, 0).max(axis=1) - 1
        batch_correct = np.sum(np.argmax(y_pred, axis=1) == label)
        batch_total = len(label)

        if communicator is not None:
            batch_correct = communicator.reduce_sum(batch_correct)
            batch_total = communicator.reduce_sum(batch_total)

        state.correct += batch_correct
        state.total += batch_total

    def create_state(self) -> MetricState:
        return _AccuracyState()


class _NoState(MetricState):
    @property
    def result(self):
        return None


class NoMetric(Metric):
    """Skips metric calculation (e.g. when evaluating with one-hot Y_t)."""
    def update(self, state, y_true, y_pred, communicator):
        pass

    def create_state(self) -> MetricState:
        return _NoState()
