"""Internal callbacks shared by CREsted training and prediction."""

from __future__ import annotations

import gc

import keras


class TorchGarbageCollector(keras.callbacks.Callback):
    """Bound autograd cycles retained by Keras' torch batch iterators."""

    def __init__(self, every_n_batches: int = 10):
        super().__init__()
        self.every_n_batches = every_n_batches

    def _collect_at_interval(self, batch: int) -> None:
        if (batch + 1) % self.every_n_batches == 0:
            gc.collect()

    def on_train_batch_end(self, batch, logs=None):
        """Collect unreachable training graphs at a bounded interval."""
        self._collect_at_interval(batch)

    def on_test_batch_end(self, batch, logs=None):
        """Collect unreachable validation and test graphs."""
        self._collect_at_interval(batch)

    def on_predict_batch_end(self, batch, logs=None):
        """Collect unreachable prediction graphs."""
        self._collect_at_interval(batch)

    def on_epoch_end(self, epoch, logs=None):
        """Release graphs remaining after a training epoch."""
        gc.collect()

    def on_predict_end(self, logs=None):
        """Release graphs remaining after the final prediction batch."""
        gc.collect()
