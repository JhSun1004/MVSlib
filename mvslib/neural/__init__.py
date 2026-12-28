"""Optional PyTorch research API. Install MVSlib with the torch extra."""

from .contracts import MVSBatch, Prediction, StagePrediction
from .registry import register, resolve
from .models import build_model

__all__ = ["MVSBatch", "Prediction", "StagePrediction", "register", "resolve", "build_model"]
