"""
src/classifier/train.py
========================
Training script for the O2 EfficientNet-B0 baseline classifier.

Two-phase fine-tuning:
  Phase 1: Train head only (frozen backbone) for `freeze_backbone_epochs` epochs
  Phase 2: Fine-tune entire network at lower LR until convergence / early stop

Outputs:
  models/best_model.pth          — best val-accuracy checkpoint
  logs/training_log.json         — per-epoch metrics
  evidence/baseline/training_summary.json

Usage:
    python src/classifier/train.py --config experiments/baseline_config.yaml
"""

import json
import time
import random
import argparse
from pathlib import Path
from datetime import datetime

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, WeightedRandomSampler
import yaml
from loguru import logger
from tqdm import tqdm

from .dataset import CameraTrapsDataset, get_train_transforms, get_val_transforms
from .model import SpeciesClassifier


# ------------------------------------------------------------------ #
# Reproducibility
# ------------------------------------------------------------------ #
def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


# ------------------------------------------------------------------ #
# Trainer
# ------------------------------------------------------------------ #
class Trainer:

    def __init__(self, cfg: dict):
        self.cfg = cfg
        set_seed(cfg["experiment"]["seed"])
        self.device = torch.device("cpu")  # CPU-only as per user setup
        logger.info(f"Device: {self.device}")

        splits_dir = Path(cfg["data"]["splits_dir"])
        class_index_path = splits_dir / "class_index.json"

        # Datasets
        self.train_ds = CameraTrapsDataset(
            splits_dir / "train",
            class_index_path,
            transform=get_train_transforms(cfg["data"]["image_size"]),
        )
        self.val_ds = CameraTrapsDataset(
            splits_dir / "val",
            class_index_path,
            transform=get_val_transforms(cfg["data"]["image_size"]),
        )

        logger.info(f"Train: {self.train_ds.describe()}")
        logger.info(f"Val:   {self.val_ds.describe()}")

        # Weighted sampler for mild class balance (reference baseline)
        sample_weights = self.train_ds.get_sample_weights()
        sampler = WeightedRandomSampler(
            weights=sample_weights,
            num_samples=len(sample_weights),
            replacement=True,
        )

        self.train_loader = DataLoader(
            self.train_ds,
            batch_size=cfg["training"]["batch_size"],
            sampler=sampler,
            num_workers=0,
            pin_memory=False,
        )
        self.val_loader = DataLoader(
            self.val_ds,
            batch_size=cfg["training"]["batch_size"],
            shuffle=False,
            num_workers=0,
        )

        # Model
        self.model = SpeciesClassifier(
            num_classes=self.train_ds.num_classes,
            pretrained=cfg["model"]["pretrained"],
            dropout=cfg["model"]["dropout"],
        ).to(self.device)

        # Loss
        self.criterion = nn.CrossEntropyLoss()

        # Phase 1 optimizer (head only)
        self.model.freeze_backbone()
        self.optimizer = self._make_optimizer(cfg["training"]["lr_head"])
        self.scheduler = self._make_scheduler()

        # Tracking
        self.best_val_acc = 0.0
        self.best_epoch = 0
        self.patience_counter = 0
        self.history: list[dict] = []

        Path(cfg["training"]["checkpoint_dir"]).mkdir(parents=True, exist_ok=True)
        Path(cfg["training"]["log_dir"]).mkdir(parents=True, exist_ok=True)
        Path(cfg["evaluation"]["report_dir"]).mkdir(parents=True, exist_ok=True)

    def _make_optimizer(self, lr: float) -> torch.optim.Optimizer:
        return torch.optim.Adam(
            filter(lambda p: p.requires_grad, self.model.parameters()),
            lr=lr,
            weight_decay=self.cfg["training"]["weight_decay"],
        )

    def _make_scheduler(self):
        return torch.optim.lr_scheduler.CosineAnnealingLR(
            self.optimizer,
            T_max=self.cfg["training"]["epochs"],
            eta_min=1e-6,
        )

    # ---------------------------------------------------------------- #
    def train_epoch(self, epoch: int) -> dict:
        self.model.train()
        total_loss, correct, total = 0.0, 0, 0

        for imgs, labels in tqdm(self.train_loader, desc=f"Epoch {epoch} [train]", leave=False):
            imgs, labels = imgs.to(self.device), labels.to(self.device)
            self.optimizer.zero_grad()
            outputs = self.model(imgs)
            loss = self.criterion(outputs, labels)
            loss.backward()
            self.optimizer.step()

            total_loss += loss.item() * imgs.size(0)
            preds = outputs.argmax(dim=1)
            correct += (preds == labels).sum().item()
            total += imgs.size(0)

        return {
            "loss": total_loss / total if total else 0,
            "accuracy": correct / total if total else 0,
        }

    def val_epoch(self, epoch: int) -> dict:
        self.model.eval()
        total_loss, correct, total = 0.0, 0, 0
        all_preds, all_labels = [], []

        with torch.no_grad():
            for imgs, labels in tqdm(self.val_loader, desc=f"Epoch {epoch} [val]", leave=False):
                imgs, labels = imgs.to(self.device), labels.to(self.device)
                outputs = self.model(imgs)
                loss = self.criterion(outputs, labels)

                total_loss += loss.item() * imgs.size(0)
                preds = outputs.argmax(dim=1)
                correct += (preds == labels).sum().item()
                total += imgs.size(0)
                all_preds.extend(preds.cpu().tolist())
                all_labels.extend(labels.cpu().tolist())

        acc = correct / total if total else 0
        return {
            "loss": total_loss / total if total else 0,
            "accuracy": acc,
        }

    def save_checkpoint(self, epoch: int, val_acc: float, is_best: bool) -> None:
        ckpt_dir = Path(self.cfg["training"]["checkpoint_dir"])
        checkpoint = {
            "epoch": epoch,
            "model_state_dict": self.model.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "val_accuracy": val_acc,
            "config": self.cfg,
        }
        torch.save(checkpoint, ckpt_dir / "last_model.pth")
        if is_best:
            torch.save(checkpoint, ckpt_dir / "best_model.pth")
            logger.success(f"  ✓ Best checkpoint saved (epoch {epoch}, val_acc={val_acc:.4f})")

    def run(self) -> dict:
        cfg = self.cfg
        epochs = cfg["training"]["epochs"]
        freeze_at = cfg["model"]["freeze_backbone_epochs"]
        unfreeze_at = cfg["model"]["unfreeze_at_epoch"]
        patience = cfg["training"]["patience"]
        phase_switched = False

        logger.info(f"Training for {epochs} epochs | Freeze phase ends at epoch {freeze_at}")
        t_start = time.time()

        for epoch in range(1, epochs + 1):
            # Phase switch
            if epoch == unfreeze_at + 1 and not phase_switched:
                self.model.unfreeze_backbone()
                self.optimizer = self._make_optimizer(cfg["training"]["lr_finetune"])
                self.scheduler = self._make_scheduler()
                phase_switched = True
                logger.info(f"Epoch {epoch}: switched to Phase 2 (full fine-tune)")

            train_metrics = self.train_epoch(epoch)
            val_metrics = self.val_epoch(epoch)
            self.scheduler.step()

            val_acc = val_metrics["accuracy"]
            is_best = val_acc > self.best_val_acc

            if is_best:
                self.best_val_acc = val_acc
                self.best_epoch = epoch
                self.patience_counter = 0
            else:
                self.patience_counter += 1

            self.save_checkpoint(epoch, val_acc, is_best)

            epoch_record = {
                "epoch": epoch,
                "train_loss": round(train_metrics["loss"], 4),
                "train_acc": round(train_metrics["accuracy"], 4),
                "val_loss": round(val_metrics["loss"], 4),
                "val_acc": round(val_acc, 4),
                "phase": 2 if phase_switched else 1,
                "lr": self.scheduler.get_last_lr()[0],
            }
            self.history.append(epoch_record)

            logger.info(
                f"Epoch {epoch:3d}/{epochs} | "
                f"train_loss={train_metrics['loss']:.4f} "
                f"train_acc={train_metrics['accuracy']:.4f} | "
                f"val_loss={val_metrics['loss']:.4f} "
                f"val_acc={val_acc:.4f}"
                + (" ← BEST" if is_best else "")
            )

            if self.patience_counter >= patience:
                logger.info(f"Early stopping at epoch {epoch} (patience={patience})")
                break

        elapsed = time.time() - t_start

        # Save training log
        log_path = Path(cfg["training"]["log_dir"]) / "training_log.json"
        with open(log_path, "w") as f:
            json.dump(self.history, f, indent=2)

        summary = {
            "experiment": cfg["experiment"]["name"],
            "best_epoch": self.best_epoch,
            "best_val_accuracy": round(self.best_val_acc, 4),
            "total_epochs_run": len(self.history),
            "training_time_seconds": round(elapsed, 1),
            "device": str(self.device),
            "timestamp": datetime.utcnow().isoformat() + "Z",
        }

        summary_path = Path(cfg["evaluation"]["report_dir"]) / "training_summary.json"
        with open(summary_path, "w") as f:
            json.dump(summary, f, indent=2)

        logger.success(f"Training complete. Best val_acc={self.best_val_acc:.4f} @ epoch {self.best_epoch}")
        logger.info(f"Next step → python src/classifier/evaluate.py --checkpoint models/best_model.pth")
        return summary


# ------------------------------------------------------------------ #
# CLI
# ------------------------------------------------------------------ #
def main():
    parser = argparse.ArgumentParser(description="Train EfficientNet-B0 species classifier (O2)")
    parser.add_argument("--config", type=Path,
                        default=Path("experiments/baseline_config.yaml"))
    args = parser.parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    trainer = Trainer(cfg)
    trainer.run()


if __name__ == "__main__":
    main()
