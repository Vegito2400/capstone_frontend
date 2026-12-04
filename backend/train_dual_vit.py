# -*- coding: utf-8 -*-
"""
train_dual_vit.py -- Training script for the Dual-ViT MRI forgery detector
with anti-overfitting measures.

Dataset layout expected under --data_dir:
    train/
        real/
            glioma/      *.jpg / *.png
            meningioma/
            pituitary/
        fake/
            glioma/
            meningioma/
            pituitary/
    val/
        real/ ...
        fake/ ...

Sub-folders inside real/ and fake/ are optional -- the script recurses
into them automatically, so both flat and nested layouts work.

Two-phase training with Selective Unfreezing
--------------------------------------------
Phase 1 (warmup, epochs 1..warmup_epochs):
    Both ViT encoders are 100% FROZEN. Only the fusion head is trained.

Phase 2 (controlled fine-tuning, remaining epochs):
    Only the top N transformer blocks (default: 1) are unfrozen to prevent
    overfitting 172M parameters on ~3k images.
    Differential LR:
        fusion head : lr (e.g. 2e-5)
        top ViT block: lr / 20 (e.g. 1e-6)
"""

from __future__ import annotations

import argparse
import logging
import os
import sys
from collections import Counter
from pathlib import Path
from typing import List, Tuple

import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
from transformers import AutoImageProcessor, ViTModel  # type: ignore

try:
    import torchvision.transforms.v2 as T
except ImportError:
    import torchvision.transforms as T

sys.path.insert(0, str(Path(__file__).resolve().parent))
from model_service import DualViTClassifier  # noqa: E402
from ela import generate_ela_image           # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)

# Data Augmentation to prevent memorization
train_transforms = T.Compose([
    T.RandomHorizontalFlip(p=0.5),
    T.RandomRotation(degrees=10),
])

# ---------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------

class DualViTDataset(Dataset):
    """
    Loads images from root/{split}/{real,fake}/**/*.ext recursively.
    Supports both flat and nested subtype folders.
    """

    EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tiff", ".tif", ".webp"}
    LABEL_MAP = {"real": 1, "fake": 0}

    def __init__(self, root: str, split: str, processor, is_train: bool = False) -> None:
        self.processor = processor
        self.is_train = is_train
        self.samples: List[Tuple[Path, int]] = []

        split_dir = Path(root) / split
        for class_name, label in self.LABEL_MAP.items():
            class_dir = split_dir / class_name
            if not class_dir.is_dir():
                logger.warning("Missing directory: %s  (skipping)", class_dir)
                continue

            subfolder_counts: dict = {}
            for p in sorted(class_dir.rglob("*")):
                if p.is_file() and p.suffix.lower() in self.EXTENSIONS:
                    self.samples.append((p, label))
                    sub = p.parent.name if p.parent != class_dir else "_root_"
                    subfolder_counts[sub] = subfolder_counts.get(sub, 0) + 1

            logger.info(
                "  %s/%s: %s",
                split,
                class_name,
                "  ".join(f"{k}={v}" for k, v in sorted(subfolder_counts.items())),
            )

        if not self.samples:
            raise FileNotFoundError(
                f"No images found under {split_dir}. "
                "Expected: {split}/real/ and {split}/fake/"
            )

        counts = Counter(label for _, label in self.samples)
        logger.info(
            "%s split total: %d samples  (fake=%d  real=%d)",
            split, len(self.samples), counts[0], counts[1],
        )

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor, int]:
        path, label = self.samples[idx]
        try:
            image = Image.open(path).convert("RGB")
        except Exception as exc:
            logger.warning("Could not open %s: %s -- using blank image.", path, exc)
            image = Image.new("RGB", (224, 224), color=0)

        if self.is_train:
            image = train_transforms(image)

        ela_img = generate_ela_image(image).convert("RGB")

        t_orig = self.processor(images=image,   return_tensors="pt")["pixel_values"].squeeze(0)
        t_ela  = self.processor(images=ela_img, return_tensors="pt")["pixel_values"].squeeze(0)

        return t_orig, t_ela, label


# ---------------------------------------------------------------------------
# Weighted sampler
# ---------------------------------------------------------------------------

def make_weighted_sampler(dataset: DualViTDataset) -> WeightedRandomSampler:
    labels = [label for _, label in dataset.samples]
    counts = Counter(labels)
    total  = len(labels)
    weight_per_class = {cls: total / count for cls, count in counts.items()}
    sample_weights = [weight_per_class[label] for label in labels]
    return WeightedRandomSampler(
        weights=sample_weights,
        num_samples=len(sample_weights),
        replacement=True,
    )


# ---------------------------------------------------------------------------
# Training helpers
# ---------------------------------------------------------------------------

def set_selective_frozen(model: DualViTClassifier, num_blocks: int = 0) -> None:
    """Freeze all layers except top N transformer blocks to prevent overfitting."""
    for enc in [model.encoder_orig, model.encoder_ela]:
        for p in enc.parameters():
            p.requires_grad = False
        if num_blocks > 0:
            blocks = enc.layers if hasattr(enc, "layers") else enc.encoder.layer
            for layer in blocks[-num_blocks:]:
                for p in layer.parameters():
                    p.requires_grad = True
            if hasattr(enc, "layernorm"):
                for p in enc.layernorm.parameters():
                    p.requires_grad = True
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad) / 1e6
    logger.info("Encoders: top %d blocks unfrozen. Trainable params: %.2fM", num_blocks, trainable)


def build_optimizer(model: DualViTClassifier, lr: float, encoder_lr: float, num_blocks: int = 0, weight_decay: float = 0.01):
    head_params = list(model.fusion_head.parameters())
    if num_blocks == 0:
        return torch.optim.AdamW([{"params": head_params, "lr": lr}], weight_decay=weight_decay)
    enc_params = [p for enc in [model.encoder_orig, model.encoder_ela] for p in enc.parameters() if p.requires_grad]
    return torch.optim.AdamW([
        {"params": head_params, "lr": lr},
        {"params": enc_params,  "lr": encoder_lr},
    ], weight_decay=weight_decay)


def compute_class_weights(dataset: DualViTDataset, device: torch.device) -> torch.Tensor:
    labels = [label for _, label in dataset.samples]
    counts = Counter(labels)
    n_classes = 2
    total = len(labels)
    weights = [total / (n_classes * counts[cls]) for cls in range(n_classes)]
    logger.info("Class weights: fake=%.3f  real=%.3f", weights[0], weights[1])
    return torch.tensor(weights, dtype=torch.float32, device=device)


def run_epoch(
    model: DualViTClassifier,
    loader: DataLoader,
    criterion: nn.Module,
    optimizer=None,
    device: torch.device = torch.device("cpu"),
    train: bool = True,
) -> Tuple[float, float]:
    model.train(train)
    total_loss = correct = total = 0

    ctx = torch.enable_grad() if train else torch.inference_mode()
    with ctx:
        for t_orig, t_ela, labels in loader:
            t_orig  = t_orig.to(device)
            t_ela   = t_ela.to(device)
            labels  = labels.to(device)

            logits = model(pixel_values_orig=t_orig, pixel_values_ela=t_ela)
            loss   = criterion(logits, labels)

            if train:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

            total_loss += loss.item() * labels.size(0)
            preds       = logits.argmax(dim=-1)
            correct    += (preds == labels).sum().item()
            total      += labels.size(0)

    return total_loss / total, correct / total


# ---------------------------------------------------------------------------
# Main training function
# ---------------------------------------------------------------------------

def train(args: argparse.Namespace) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info("Training on: %s", device)

    backbone = "google/vit-base-patch16-224"
    logger.info("Loading ViT-Base backbone: %s", backbone)
    processor = AutoImageProcessor.from_pretrained(backbone)
    enc_orig  = ViTModel.from_pretrained(backbone)
    enc_ela   = ViTModel.from_pretrained(backbone)

    model = DualViTClassifier(enc_orig, enc_ela, hidden_dim=512, dropout=0.3)
    model.to(device)

    logger.info("Loading datasets from: %s", args.data_dir)
    train_ds = DualViTDataset(args.data_dir, "train", processor, is_train=True)
    val_ds   = DualViTDataset(args.data_dir, "val",   processor, is_train=False)

    sampler  = make_weighted_sampler(train_ds)
    train_dl = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        sampler=sampler,
        num_workers=args.workers,
        pin_memory=(device.type == "cuda"),
    )
    val_dl = DataLoader(
        val_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.workers,
        pin_memory=(device.type == "cuda"),
    )

    class_weights = compute_class_weights(train_ds, device)
    criterion = nn.CrossEntropyLoss(weight=class_weights, label_smoothing=args.label_smoothing)

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    best_val_acc = 0.0
    optimizer = scheduler = None

    for epoch in range(1, args.epochs + 1):

        if epoch == 1:
            set_selective_frozen(model, num_blocks=0)
            optimizer = build_optimizer(model, args.lr, args.encoder_lr, num_blocks=0, weight_decay=args.weight_decay)
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                optimizer, T_max=args.warmup_epochs
            )
            logger.info("--- Phase 1: Fusion-head warmup (%d epochs) ---", args.warmup_epochs)

        elif epoch == args.warmup_epochs + 1:
            set_selective_frozen(model, num_blocks=args.unfreeze_blocks)
            optimizer = build_optimizer(model, args.lr, args.encoder_lr, num_blocks=args.unfreeze_blocks, weight_decay=args.weight_decay)
            remaining = args.epochs - args.warmup_epochs
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                optimizer, T_max=remaining
            )
            logger.info("--- Phase 2: Fine-tuning top %d block(s) only (%d epochs) ---", args.unfreeze_blocks, remaining)

        train_loss, train_acc = run_epoch(
            model, train_dl, criterion, optimizer, device, train=True
        )
        scheduler.step()

        val_loss, val_acc = run_epoch(
            model, val_dl, criterion, device=device, train=False
        )

        logger.info(
            "Epoch %2d/%d | train loss=%.4f acc=%.3f | val loss=%.4f acc=%.3f",
            epoch, args.epochs, train_loss, train_acc, val_loss, val_acc,
        )

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            ckpt_path = output_dir / "dual_vit.pt"
            torch.save(model.state_dict(), str(ckpt_path))
            logger.info(
                "  >>> Best checkpoint saved (val_acc=%.3f) -> %s", val_acc, ckpt_path
            )

    processor.save_pretrained(str(output_dir))

    logger.info("=" * 60)
    logger.info("Training complete.  Best val_acc = %.3f", best_val_acc)
    logger.info("Checkpoint: %s", output_dir / "dual_vit.pt")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train Dual-ViT MRI forgery detector")
    p.add_argument("--data_dir", required=True)
    p.add_argument("--output_dir", default="models/dual_vit_checkpoint")
    p.add_argument("--epochs", type=int, default=15)
    p.add_argument("--warmup_epochs", type=int, default=3)
    p.add_argument("--unfreeze_blocks", type=int, default=1,
                   help="Number of top transformer blocks to unfreeze in Phase 2 (default 1 to prevent overfitting)")
    p.add_argument("--batch_size", type=int, default=16)
    p.add_argument("--lr", type=float, default=2e-5)
    p.add_argument("--encoder_lr", type=float, default=1e-6,
                   help="Gentle learning rate for unfrozen transformer blocks (default 1e-6)")
    p.add_argument("--weight_decay", type=float, default=0.01)
    p.add_argument("--label_smoothing", type=float, default=0.1)
    p.add_argument("--workers", type=int, default=0)
    return p.parse_args()


if __name__ == "__main__":
    train(parse_args())
