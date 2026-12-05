import os
import sys
import json
import time
import argparse
import logging
from pathlib import Path
from typing import Dict, Any, Tuple, Optional

import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import ReduceLROnPlateau
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from config import (
    CIFAKE_DIR,
    MODELS_DIR,
    BEST_MODEL_PATH,
    TRAINING_HISTORY_PATH,
    BATCH_SIZE,
    NUM_EPOCHS,
    LEARNING_RATE,
    WEIGHT_DECAY,
    EARLY_STOPPING_PATIENCE,
    NUM_WORKERS,
    RANDOM_SEED,
    DEVICE,
    CLASS_NAMES,
    CLASS_TO_IDX,
    set_seed
)
from src.data.image_dataset import get_dataloaders
from src.training.model import build_efficientnet_b0

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("TrainImage")


def train_one_epoch(
    model: nn.Module,
    dataloader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    scaler: torch.amp.GradScaler,
    device: torch.device,
    use_amp: bool = True
) -> Tuple[float, float]:
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0

    for images, labels in tqdm(dataloader, desc="Training", leave=False):
        images, labels = images.to(device, non_blocking=True), labels.to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)

        with torch.amp.autocast(device_type="cuda", enabled=use_amp and device.type == "cuda"):
            outputs = model(images)
            loss = criterion(outputs, labels)

        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()

        running_loss += loss.item() * images.size(0)
        _, preds = outputs.max(1)
        correct += preds.eq(labels).sum().item()
        total += labels.size(0)

    epoch_loss = running_loss / max(total, 1)
    epoch_acc = correct / max(total, 1)
    return epoch_loss, epoch_acc


@torch.no_grad()
def evaluate_epoch(
    model: nn.Module,
    dataloader,
    criterion: nn.Module,
    device: torch.device,
    use_amp: bool = True
) -> Tuple[float, float]:
    model.eval()
    running_loss = 0.0
    correct = 0
    total = 0

    for images, labels in tqdm(dataloader, desc="Validating", leave=False):
        images, labels = images.to(device, non_blocking=True), labels.to(device, non_blocking=True)

        with torch.amp.autocast(device_type="cuda", enabled=use_amp and device.type == "cuda"):
            outputs = model(images)
            loss = criterion(outputs, labels)

        running_loss += loss.item() * images.size(0)
        _, preds = outputs.max(1)
        correct += preds.eq(labels).sum().item()
        total += labels.size(0)

    val_loss = running_loss / max(total, 1)
    val_acc = correct / max(total, 1)
    return val_loss, val_acc


def run_training(
    epochs: int = NUM_EPOCHS,
    batch_size: int = BATCH_SIZE,
    learning_rate: float = LEARNING_RATE,
    weight_decay: float = WEIGHT_DECAY,
    patience: int = EARLY_STOPPING_PATIENCE,
    smoke_test: bool = False,
    smoke_samples: int = 256,
    checkpoint_path: Path = BEST_MODEL_PATH,
    resume_from: Optional[str] = None
) -> Dict[str, Any]:
    set_seed(RANDOM_SEED)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    actual_epochs = 1 if smoke_test else epochs
    actual_samples = smoke_samples if smoke_test else None

    logger.info("Initializing DataLoaders (Smoke test: %s)...", smoke_test)
    train_loader, val_loader, _ = get_dataloaders(
        cifake_dir=CIFAKE_DIR,
        batch_size=batch_size,
        num_workers=NUM_WORKERS,
        smoke_test_samples=actual_samples
    )

    device = DEVICE
    logger.info("Using device: %s", device)

    model = build_efficientnet_b0(num_classes=len(CLASS_NAMES), pretrained=True)
    model.to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = AdamW(model.parameters(), lr=learning_rate, weight_decay=weight_decay)
    scheduler = ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=1)
    scaler = torch.amp.GradScaler(device="cuda", enabled=(device.type == "cuda"))

    start_epoch = 1
    best_val_loss = float("inf")
    best_val_acc = 0.0
    epochs_no_improve = 0

    if resume_from and Path(resume_from).exists():
        logger.info("Resuming training from checkpoint: %s", resume_from)
        chk = torch.load(resume_from, map_location=device)
        model.load_state_dict(chk["model_state_dict"])
        if "optimizer_state_dict" in chk:
            optimizer.load_state_dict(chk["optimizer_state_dict"])
        start_epoch = chk.get("epoch", 0) + 1
        best_val_loss = chk.get("val_loss", float("inf"))
        best_val_acc = chk.get("val_acc", 0.0)
        logger.info("Resumed from epoch %d with Best Val Loss: %.4f", start_epoch - 1, best_val_loss)

    history = {
        "train_loss": [],
        "train_acc": [],
        "val_loss": [],
        "val_acc": [],
        "learning_rates": []
    }

    target_checkpoint = MODELS_DIR / "smoke_test_model.pth" if smoke_test else checkpoint_path

    start_time = time.time()
    logger.info("Starting training loop from epoch %d to %d...", start_epoch, actual_epochs)

    for epoch in range(start_epoch, actual_epochs + 1):
        t0 = time.time()
        current_lr = optimizer.param_groups[0]["lr"]

        train_loss, train_acc = train_one_epoch(
            model=model,
            dataloader=train_loader,
            criterion=criterion,
            optimizer=optimizer,
            scaler=scaler,
            device=device,
            use_amp=(device.type == "cuda")
        )

        val_loss, val_acc = evaluate_epoch(
            model=model,
            dataloader=val_loader,
            criterion=criterion,
            device=device,
            use_amp=(device.type == "cuda")
        )

        scheduler.step(val_loss)

        elapsed = time.time() - t0
        logger.info(
            f"Epoch [{epoch:02d}/{actual_epochs:02d}] "
            f"Train Loss: {train_loss:.4f} | Train Acc: {train_acc*100:.2f}% | "
            f"Val Loss: {val_loss:.4f} | Val Acc: {val_acc*100:.2f}% | "
            f"LR: {current_lr:.6f} | Time: {elapsed:.1f}s"
        )

        history["train_loss"].append(train_loss)
        history["train_acc"].append(train_acc)
        history["val_loss"].append(val_loss)
        history["val_acc"].append(val_acc)
        history["learning_rates"].append(current_lr)

        # Checkpoint on best validation loss
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_val_acc = val_acc
            epochs_no_improve = 0

            checkpoint_data = {
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "val_loss": val_loss,
                "val_acc": val_acc,
                "class_names": CLASS_NAMES,
                "class_to_idx": CLASS_TO_IDX,
                "config": {
                    "model_name": "EfficientNet-B0",
                    "batch_size": batch_size,
                    "learning_rate": learning_rate,
                    "weight_decay": weight_decay,
                    "seed": RANDOM_SEED
                }
            }
            torch.save(checkpoint_data, target_checkpoint)
            logger.info("Saved best model checkpoint to %s (Val Loss: %.4f, Val Acc: %.2f%%)",
                        target_checkpoint, val_loss, val_acc * 100)
        else:
            epochs_no_improve += 1
            if epochs_no_improve >= patience and not smoke_test:
                logger.info("Early stopping triggered after %d epochs without improvement.", epoch)
                break

    total_time = time.time() - start_time
    logger.info("Training completed in %.1f seconds.", total_time)

    # Save training history
    history_file = MODELS_DIR / "smoke_history.json" if smoke_test else TRAINING_HISTORY_PATH
    with open(history_file, "w", encoding="utf-8") as f:
        json.dump(history, f, indent=4)

    return {
        "status": "success",
        "smoke_test": smoke_test,
        "epochs_trained": epoch,
        "best_val_loss": best_val_loss,
        "best_val_acc": best_val_acc,
        "total_time_seconds": total_time,
        "checkpoint_path": str(target_checkpoint),
        "history": history
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="DeepVerify AI Image Model Training")
    parser.add_argument("--smoke-test", action="store_true", help="Run a quick 1-epoch smoke test on a mini subset")
    parser.add_argument("--epochs", type=int, default=NUM_EPOCHS, help="Number of training epochs")
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE, help="Training batch size")
    parser.add_argument("--lr", type=float, default=LEARNING_RATE, help="Learning rate")
    parser.add_argument("--resume", type=str, default=None, help="Path to checkpoint to resume training from")
    args = parser.parse_args()

    run_training(
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.lr,
        smoke_test=args.smoke_test,
        resume_from=args.resume
    )
