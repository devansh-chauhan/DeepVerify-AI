import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from src.data.uadfv_dataset import build_uadfv_loaders
from src.training.model import build_efficientnet_b0


PROJECT_ROOT = Path(__file__).resolve().parents[2]

MODEL_PATH = PROJECT_ROOT / "models" / "uadfv_video_best.pth"
HISTORY_PATH = PROJECT_ROOT / "models" / "uadfv_video_training_history.json"

BATCH_SIZE = 8
MAX_EPOCHS = 20
PATIENCE = 5

BACKBONE_LR = 1e-5
CLASSIFIER_LR = 1e-4
WEIGHT_DECAY = 1e-4

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def video_level_validation(model, loader, device):
    model.eval()

    video_probabilities = defaultdict(list)
    video_labels = {}

    with torch.inference_mode():
        for images, labels, video_paths, pair_ids in loader:
            images = images.to(device, non_blocking=True)

            with torch.amp.autocast(
                device_type=device.type,
                enabled=(device.type == "cuda")
            ):
                logits = model(images)

            probabilities = torch.softmax(logits.float(), dim=1)
            fake_probabilities = probabilities[:, 1].cpu().tolist()
            labels = labels.cpu().tolist()

            for path, label, probability in zip(
                video_paths, labels, fake_probabilities
            ):
                video_probabilities[path].append(float(probability))

                if path in video_labels and video_labels[path] != label:
                    raise ValueError(
                        f"Inconsistent labels for video: {path}"
                    )

                video_labels[path] = int(label)

    y_true = []
    y_scores = []

    for video_path, probabilities in video_probabilities.items():
        y_true.append(video_labels[video_path])
        y_scores.append(float(np.mean(probabilities)))

    y_pred = [1 if score >= 0.5 else 0 for score in y_scores]

    if len(set(y_true)) != 2:
        raise ValueError("Validation must contain both REAL and FAKE videos.")

    metrics = {
        "video_count": len(y_true),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(
            precision_score(y_true, y_pred, zero_division=0)
        ),
        "recall": float(
            recall_score(y_true, y_pred, zero_division=0)
        ),
        "f1": float(
            f1_score(y_true, y_pred, zero_division=0)
        ),
        "roc_auc": float(roc_auc_score(y_true, y_scores)),
    }

    return metrics


def save_history(history):
    temporary_path = HISTORY_PATH.with_suffix(".json.tmp")

    temporary_path.write_text(
        json.dumps(history, indent=4),
        encoding="utf-8"
    )

    temporary_path.replace(HISTORY_PATH)


def main():
    if MODEL_PATH.exists() or HISTORY_PATH.exists():
        raise FileExistsError(
            "A UADFV training output already exists. "
            "Refusing to overwrite it."
        )

    print("=" * 55)
    print("DEEPVERIFY AI - UADFV VIDEO MODEL TRAINING")
    print("=" * 55)

    print("Device:", DEVICE)

    if DEVICE.type == "cuda":
        print("GPU:", torch.cuda.get_device_name(0))
        torch.cuda.reset_peak_memory_stats()

    train_loader, val_loader, _ = build_uadfv_loaders(
        batch_size=BATCH_SIZE
    )

    print("Training batches:", len(train_loader))
    print("Validation batches:", len(val_loader))

    print("\nInitializing ImageNet-pretrained EfficientNet-B0...")

    model = build_efficientnet_b0(
        num_classes=2,
        pretrained=True
    ).to(DEVICE)

    optimizer = torch.optim.AdamW(
        [
            {
                "params": model.features.parameters(),
                "lr": BACKBONE_LR,
            },
            {
                "params": model.classifier.parameters(),
                "lr": CLASSIFIER_LR,
            },
        ],
        weight_decay=WEIGHT_DECAY,
    )

    criterion = nn.CrossEntropyLoss()

    scaler = torch.amp.GradScaler(
        "cuda",
        enabled=(DEVICE.type == "cuda")
    )

    history = {
        "dataset": "UADFV",
        "architecture": "EfficientNet-B0",
        "initialization": "ImageNet pretrained",
        "batch_size": BATCH_SIZE,
        "maximum_epochs": MAX_EPOCHS,
        "selection_metric": "video_level_roc_auc",
        "aggregation": "mean_frame_fake_probability",
        "epochs": [],
    }

    best_score = (-1.0, -1.0)
    best_epoch = 0
    epochs_without_improvement = 0

    for epoch in range(1, MAX_EPOCHS + 1):
        model.train()

        running_loss = 0.0
        total_samples = 0

        for images, labels, video_paths, pair_ids in train_loader:
            images = images.to(DEVICE, non_blocking=True)
            labels = labels.to(DEVICE, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)

            with torch.amp.autocast(
                device_type=DEVICE.type,
                enabled=(DEVICE.type == "cuda")
            ):
                outputs = model(images)
                loss = criterion(outputs, labels)

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            batch_size = images.size(0)
            running_loss += loss.item() * batch_size
            total_samples += batch_size

        train_loss = running_loss / total_samples

        val_metrics = video_level_validation(
            model,
            val_loader,
            DEVICE
        )

        score = (
            val_metrics["roc_auc"],
            val_metrics["accuracy"]
        )

        epoch_record = {
            "epoch": epoch,
            "train_loss": float(train_loss),
            "validation": val_metrics,
        }

        history["epochs"].append(epoch_record)

        print(f"\nEpoch {epoch}/{MAX_EPOCHS}")
        print(f"Training loss: {train_loss:.4f}")
        print(f"Validation videos: {val_metrics['video_count']}")
        print(f"Video accuracy: {val_metrics['accuracy']:.4f}")
        print(f"Video precision: {val_metrics['precision']:.4f}")
        print(f"Video recall: {val_metrics['recall']:.4f}")
        print(f"Video F1: {val_metrics['f1']:.4f}")
        print(f"Video ROC-AUC: {val_metrics['roc_auc']:.4f}")

        if score > best_score:
            best_score = score
            best_epoch = epoch
            epochs_without_improvement = 0

            checkpoint = {
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "validation_metrics": val_metrics,
                "class_to_idx": {
                    "REAL": 0,
                    "FAKE": 1,
                },
                "architecture": "EfficientNet-B0",
                "dataset": "UADFV",
            }

            temporary_checkpoint = MODEL_PATH.with_suffix(".pth.tmp")
            torch.save(checkpoint, temporary_checkpoint)
            temporary_checkpoint.replace(MODEL_PATH)

            history["best_epoch"] = best_epoch
            history["best_validation_metrics"] = val_metrics

            print("New best checkpoint saved.")

        else:
            epochs_without_improvement += 1
            print(
                "No validation improvement:",
                epochs_without_improvement,
                "/",
                PATIENCE
            )

        save_history(history)

        if epochs_without_improvement >= PATIENCE:
            print("\nEarly stopping triggered.")
            break

    history["completed_epochs"] = len(history["epochs"])
    history["best_epoch"] = best_epoch
    history["best_validation_score"] = {
        "roc_auc": best_score[0],
        "accuracy": best_score[1],
    }

    save_history(history)

    print("\n" + "=" * 55)
    print("TRAINING FINISHED")
    print("=" * 55)
    print("Best epoch:", best_epoch)
    print("Best validation ROC-AUC:", round(best_score[0], 4))
    print("Checkpoint:", MODEL_PATH)
    print("History:", HISTORY_PATH)

    if DEVICE.type == "cuda":
        peak_memory = torch.cuda.max_memory_allocated() / 1024**2
        print("Peak GPU memory (MB):", round(peak_memory, 2))


if __name__ == "__main__":
    main()
