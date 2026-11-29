"""Recurrent network models (sussillo_rnn, sussillo_trainer, ei_rnn, losses)."""

from .sussillo_trainer import (
    CCA_INTERVAL_EPOCHS,
    EARLY_STOPPING_MIN_DELTA,
    SussilloTrainConfig,
    build_rnn_from_config,
    load_state_dict_checkpoint,
)

__all__ = [
    "CCA_INTERVAL_EPOCHS",
    "EARLY_STOPPING_MIN_DELTA",
    "SussilloTrainConfig",
    "build_rnn_from_config",
    "load_state_dict_checkpoint",
]
