"""Reproducible PyTorch transfer-learning script for AI-generated image detection.

Supports CIFAKE (REAL vs FAKE) or any ImageFolder dataset structured as:
    data_dir/
      train/
        REAL/
        FAKE/
      test/
        REAL/
        FAKE/

Class mapping enforced: 0 = REAL, 1 = FAKE (AI-generated).
Saves the best checkpoint directly to backend/weights/best_model.pt and exports
full research metrics + plots to ml/outputs/.
"""

from __future__ import annotations

import argparse
import json
import random
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from torch.utils.data import DataLoader, Dataset, random_split
from torchvision import models, transforms
from tqdm import tqdm


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


class BinaryImageDataset(Dataset[tuple[torch.Tensor, int]]):
    """Explicitly enforces class index 0 = REAL, 1 = FAKE regardless of folder ordering."""

    REAL_NAMES = {"real", "nature", "authentic", "0_real"}
    FAKE_NAMES = {"fake", "ai", "ai_generated", "synthetic", "1_fake"}
    EXTS = {".jpg", ".jpeg", ".png", ".webp"}

    def __init__(self, root: Path, transform: Any = None, max_per_class: int | None = None) -> None:
        self.samples: list[tuple[Path, int]] = []
        self.transform = transform
        real_files: list[Path] = []
        fake_files: list[Path] = []

        for subdir in sorted(p for p in root.iterdir() if p.is_dir()):
            name = subdir.name.lower()
            target_list: list[Path] | None = None
            if name in self.REAL_NAMES:
                target_list = real_files
            elif name in self.FAKE_NAMES:
                target_list = fake_files
            if target_list is None:
                continue
            for img_path in subdir.rglob("*"):
                if img_path.suffix.lower() in self.EXTS:
                    target_list.append(img_path)

        if not real_files or not fake_files:
            raise ValueError(
                f"Expected REAL and FAKE subfolders with images under {root}. "
                f"Found real={len(real_files)}, fake={len(fake_files)}."
            )

        if max_per_class:
            real_files = sorted(real_files)[:max_per_class]
            fake_files = sorted(fake_files)[:max_per_class]

        self.samples.extend((p, 0) for p in real_files)
        self.samples.extend((p, 1) for p in fake_files)

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, int]:
        path, label = self.samples[idx]
        with Image.open(path) as img:
            rgb = img.convert("RGB")
        if self.transform is not None:
            rgb = self.transform(rgb)
        return rgb, label


def build_model(arch: str, pretrained: bool = True) -> nn.Module:
    if arch == "resnet50":
        model = models.resnet50(weights=models.ResNet50_Weights.DEFAULT if pretrained else None)
        in_features = model.fc.in_features
        model.fc = nn.Sequential(nn.Dropout(p=0.3), nn.Linear(in_features, 2))
        return model

    if arch == "efficientnet_b0":
        model = models.efficientnet_b0(
            weights=models.EfficientNet_B0_Weights.DEFAULT if pretrained else None
        )
        in_features = model.classifier[1].in_features
        model.classifier = nn.Sequential(nn.Dropout(p=0.3), nn.Linear(in_features, 2))
        return model

    raise ValueError(f"Unsupported architecture: {arch}. Use 'efficientnet_b0' or 'resnet50'.")


def compute_ece(probs_ai: np.ndarray, y_true: np.ndarray, n_bins: int = 10) -> float:
    """Expected Calibration Error measuring how well confidence matches accuracy."""
    confidences = np.maximum(probs_ai, 1.0 - probs_ai)
    preds = (probs_ai >= 0.5).astype(int)
    correct = (preds == y_true).astype(float)
    bin_edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        mask = (confidences > bin_edges[i]) & (confidences <= bin_edges[i + 1])
        if mask.any():
            ece += (mask.mean()) * abs(correct[mask].mean() - confidences[mask].mean())
    return float(ece)


@torch.no_grad()
def evaluate_loader(
    model: nn.Module,
    loader: DataLoader[tuple[torch.Tensor, int]],
    criterion: nn.Module,
    device: torch.device,
) -> dict[str, Any]:
    model.eval()
    total_loss = 0.0
    all_probs: list[float] = []
    all_targets: list[int] = []

    for images, labels in tqdm(loader, desc="Evaluating", leave=False):
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        logits = model(images)
        loss = criterion(logits, labels)
        total_loss += float(loss.item()) * images.size(0)
        probs = torch.softmax(logits, dim=1)[:, 1]
        all_probs.extend(probs.cpu().tolist())
        all_targets.extend(labels.cpu().tolist())

    y_prob = np.array(all_probs, dtype=np.float64)
    y_true = np.array(all_targets, dtype=int)
    y_pred = (y_prob >= 0.5).astype(int)

    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    fpr, tpr, _ = roc_curve(y_true, y_prob)

    return {
        "loss": round(total_loss / max(len(y_true), 1), 5),
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
        "f1": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
        "roc_auc": round(float(roc_auc_score(y_true, y_prob)), 4),
        "ece": round(compute_ece(y_prob, y_true), 4),
        "confusion_matrix": cm.tolist(),
        "num_samples": int(len(y_true)),
        "roc_curve": {
            "fpr": [round(float(x), 4) for x in fpr[:: max(1, len(fpr) // 100)]],
            "tpr": [round(float(x), 4) for x in tpr[:: max(1, len(tpr) // 100)]],
        },
    }


def save_plots(history: dict[str, list[float]], test_metrics: dict[str, Any], out_dir: Path) -> None:
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        return

    # Training curves
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    axes[0].plot(history["train_loss"], label="Train Loss")
    axes[0].plot(history["val_loss"], label="Val Loss")
    axes[0].set_title("Loss Curves")
    axes[0].set_xlabel("Epoch")
    axes[0].legend()
    axes[1].plot(history["train_acc"], label="Train Acc")
    axes[1].plot(history["val_acc"], label="Val Acc")
    axes[1].set_title("Accuracy Curves")
    axes[1].set_xlabel("Epoch")
    axes[1].legend()
    fig.tight_layout()
    fig.savefig(out_dir / "training_curves.png", dpi=150)
    plt.close(fig)

    # Confusion Matrix
    cm = np.array(test_metrics["confusion_matrix"])
    fig, ax = plt.subplots(figsize=(5, 4.5))
    im = ax.imshow(cm, cmap="Blues")
    fig.colorbar(im, ax=ax)
    ax.set_xticks([0, 1], labels=["Real", "AI-generated"])
    ax.set_yticks([0, 1], labels=["Real", "AI-generated"])
    ax.set_xlabel("Predicted Label")
    ax.set_ylabel("True Label")
    ax.set_title("Test Confusion Matrix")
    for i in range(2):
        for j in range(2):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center", color="black", fontsize=12)
    fig.tight_layout()
    fig.savefig(out_dir / "confusion_matrix.png", dpi=150)
    plt.close(fig)

    # ROC Curve
    fig, ax = plt.subplots(figsize=(5, 4.5))
    ax.plot(
        test_metrics["roc_curve"]["fpr"],
        test_metrics["roc_curve"]["tpr"],
        label=f"ROC-AUC = {test_metrics['roc_auc']:.4f}",
    )
    ax.plot([0, 1], [0, 1], linestyle="--", color="gray", label="Random baseline")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("Test ROC Curve")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_dir / "roc_curve.png", dpi=150)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train AI Image Detector on CIFAKE / ImageFolder")
    parser.add_argument("--data-dir", type=Path, required=True, help="Root folder containing train/ and test/")
    parser.add_argument("--arch", choices=["efficientnet_b0", "resnet50"], default="efficientnet_b0")
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--image-size", type=int, default=224)
    parser.add_argument("--val-split", type=float, default=0.15)
    parser.add_argument("--max-per-class", type=int, default=None, help="Optional cap for quick experiments")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument(
        "--weights-out",
        type=Path,
        default=Path(__file__).resolve().parent.parent / "backend" / "weights" / "best_model.pt",
    )
    parser.add_argument(
        "--outputs-dir",
        type=Path,
        default=Path(__file__).resolve().parent / "outputs",
    )
    args = parser.parse_args()

    seed_everything(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    args.weights_out.parent.mkdir(parents=True, exist_ok=True)
    args.outputs_dir.mkdir(parents=True, exist_ok=True)

    train_tf = transforms.Compose(
        [
            transforms.Resize((args.image_size, args.image_size)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.ColorJitter(brightness=0.1, contrast=0.1, saturation=0.05),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ]
    )
    eval_tf = transforms.Compose(
        [
            transforms.Resize((args.image_size, args.image_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ]
    )

    full_train = BinaryImageDataset(args.data_dir / "train", transform=train_tf, max_per_class=args.max_per_class)
    test_ds = BinaryImageDataset(args.data_dir / "test", transform=eval_tf, max_per_class=args.max_per_class)

    val_size = max(1, int(len(full_train) * args.val_split))
    train_size = len(full_train) - val_size
    train_ds, val_ds = random_split(
        full_train,
        [train_size, val_size],
        generator=torch.Generator().manual_seed(args.seed),
    )

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers, pin_memory=True)
    test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers, pin_memory=True)

    model = build_model(args.arch, pretrained=True).to(device)
    criterion = nn.CrossEntropyLoss(label_smoothing=0.05)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")

    history: dict[str, list[float]] = {
        "train_loss": [],
        "val_loss": [],
        "train_acc": [],
        "val_acc": [],
    }

    best_val_f1 = -1.0
    started = time.perf_counter()

    for epoch in range(1, args.epochs + 1):
        model.train()
        running_loss = 0.0
        correct = 0
        total = 0

        for images, labels in tqdm(train_loader, desc=f"Epoch {epoch}/{args.epochs}"):
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)

            with torch.amp.autocast("cuda", enabled=device.type == "cuda"):
                logits = model(images)
                loss = criterion(logits, labels)

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            running_loss += float(loss.item()) * images.size(0)
            preds = logits.argmax(dim=1)
            correct += int((preds == labels).sum().item())
            total += int(labels.size(0))

        scheduler.step()
        train_loss = running_loss / max(total, 1)
        train_acc = correct / max(total, 1)

        val_metrics = evaluate_loader(model, val_loader, criterion, device)
        history["train_loss"].append(round(train_loss, 5))
        history["train_acc"].append(round(train_acc, 4))
        history["val_loss"].append(val_metrics["loss"])
        history["val_acc"].append(val_metrics["accuracy"])

        print(
            f"Epoch {epoch}: train_loss={train_loss:.4f} train_acc={train_acc:.4f} | "
            f"val_loss={val_metrics['loss']:.4f} val_acc={val_metrics['accuracy']:.4f} "
            f"val_f1={val_metrics['f1']:.4f} val_auc={val_metrics['roc_auc']:.4f}"
        )

        if val_metrics["f1"] > best_val_f1:
            best_val_f1 = val_metrics["f1"]
            torch.save(
                {
                    "arch": args.arch,
                    "image_size": args.image_size,
                    "class_to_idx": {"REAL": 0, "FAKE": 1},
                    "best_val_f1": best_val_f1,
                    "model_state_dict": model.state_dict(),
                },
                args.weights_out,
            )

    # Load best checkpoint for unbiased test evaluation
    best_ckpt = torch.load(args.weights_out, map_location=device, weights_only=True)
    model.load_state_dict(best_ckpt["model_state_dict"])
    test_metrics = evaluate_loader(model, test_loader, criterion, device)

    payload = {
        "model_arch": args.arch,
        "dataset": args.data_dir.name,
        "image_size": args.image_size,
        "epochs": args.epochs,
        "train_samples": len(train_ds),
        "val_samples": len(val_ds),
        "test_samples": len(test_ds),
        "device": str(device),
        "training_minutes": round((time.perf_counter() - started) / 60.0, 2),
        "completed_at": datetime.now(timezone.utc).isoformat(),
        "test_metrics": test_metrics,
        "history": history,
        "cross_generator_results": [],
    }

    metrics_file = args.outputs_dir / "metrics.json"
    metrics_file.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    save_plots(history, test_metrics, args.outputs_dir)

    print(f"\nSaved best checkpoint to: {args.weights_out}")
    print(f"Saved metrics report to:  {metrics_file}")
    print(
        f"Test Accuracy={test_metrics['accuracy']:.4f} | "
        f"F1={test_metrics['f1']:.4f} | ROC-AUC={test_metrics['roc_auc']:.4f} | "
        f"ECE={test_metrics['ece']:.4f}"
    )


if __name__ == "__main__":
    main()
