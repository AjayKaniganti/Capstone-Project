"""
src/classifier/__init__.py
"""
from .dataset import CameraTrapsDataset, get_train_transforms, get_val_transforms
from .model import SpeciesClassifier, ModelFactory
from .train import Trainer
from .evaluate import Evaluator

__all__ = [
    "CameraTrapsDataset", "get_train_transforms", "get_val_transforms",
    "SpeciesClassifier", "ModelFactory",
    "Trainer", "Evaluator",
]
