import os
import sys
import json
import logging
from pathlib import Path
from typing import Dict, Any, Optional

import torch
import numpy as np
import matplotlib
matplotlib.use("Agg")  # Non-interactive backend for headless rendering
import matplotlib.pyplot as plt
from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support,
    classification_report,
    confusion_matrix,
    roc_curve,
    roc_auc_score,
    ConfusionMatrixDisplay
)
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from config import (
    CIFAKE_DIR,
    BEST_MODEL_PATH,
    RESULTS_DIR,
    GRAPHS_DIR,
    CONFUSION_MATRIX_DIR,
    DEVICE,
    BATCH_SIZE,
    NUM_WORKERS,
    CLASS_NAMES,
    TRAINING_HISTORY_PATH
)
from src.data.image_dataset import get_dataloaders
from src.training.model import build_efficientnet_b0

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("EvaluateImage")


def plot_training_history(history: Dict[str, list], output_dir: Path):
    """Generates loss and accuracy progression plots."""
    epochs = range(1, len(history.get("train_loss", [])) + 1)
    if not epochs:
        return

    plt.figure(figsize=(12, 5))

    # Loss plot
    plt.subplot(1, 2, 1)
    plt.plot(epochs, history["train_loss"], "b-o", label="Train Loss")
    plt.plot(epochs, history["val_loss"], "r-o", label="Val Loss")
    plt.title("Training & Validation Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.legend()
    plt.grid(True, linestyle="--", alpha=0.5)

    # Accuracy plot
    plt.subplot(1, 2, 2)
    plt.plot(epochs, [a * 100 for a in history["train_acc"]], "b-o", label="Train Acc")
    plt.plot(epochs, [a * 100 for a in history["val_acc"]], "r-o", label="Val Acc")
    plt.title("Training & Validation Accuracy")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy (%)")
    plt.legend()
    plt.grid(True, linestyle="--", alpha=0.5)

    plt.tight_layout()
    output_path = output_dir / "training_history.png"
    plt.savefig(output_path, dpi=300)
    plt.close()
    logger.info("Saved training history plot to %s", output_path)


def plot_confusion_matrix(cm: np.ndarray, class_names: list, output_path: Path):
    """Plots and saves confusion matrix heatmap."""
    fig, ax = plt.subplots(figsize=(6, 5))
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=class_names)
    disp.plot(ax=ax, cmap="Blues", values_format="d")
    plt.title("Confusion Matrix")
    plt.tight_layout()
    plt.savefig(output_path, dpi=300)
    plt.close()
    logger.info("Saved confusion matrix to %s", output_path)


def plot_roc_curve(y_true: list, y_scores: list, auc_score: float, output_path: Path):
    """Plots and saves ROC curve."""
    fpr, tpr, _ = roc_curve(y_true, y_scores)
    plt.figure(figsize=(6, 5))
    plt.plot(fpr, tpr, color="darkorange", lw=2, label=f"ROC curve (AUC = {auc_score:.4f})")
    plt.plot([0, 1], [0, 1], color="navy", lw=2, linestyle="--")
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("Receiver Operating Characteristic (ROC)")
    plt.legend(loc="lower right")
    plt.grid(True, linestyle="--", alpha=0.5)
    plt.tight_layout()
    plt.savefig(output_path, dpi=300)
    plt.close()
    logger.info("Saved ROC curve to %s", output_path)


@torch.no_grad()
def run_evaluation(
    checkpoint_path: Path = BEST_MODEL_PATH,
    smoke_test: bool = False,
    smoke_samples: int = 128
) -> Dict[str, Any]:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    GRAPHS_DIR.mkdir(parents=True, exist_ok=True)
    CONFUSION_MATRIX_DIR.mkdir(parents=True, exist_ok=True)

    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Checkpoint not found at: {checkpoint_path}")

    logger.info("Loading model checkpoint from %s...", checkpoint_path)
    device = DEVICE
    checkpoint = torch.load(checkpoint_path, map_location=device)

    model = build_efficientnet_b0(num_classes=len(CLASS_NAMES), pretrained=False)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device)
    model.eval()

    if smoke_test:
        logger.info("Running SMOKE TEST evaluation using VALIDATION split (official test set is completely preserved and untouched).")
        _, eval_loader, _ = get_dataloaders(
            cifake_dir=CIFAKE_DIR,
            batch_size=BATCH_SIZE,
            num_workers=NUM_WORKERS,
            smoke_test_samples=smoke_samples
        )
    else:
        logger.info("Running FULL FINAL EVALUATION using official untouched test set (20,000 images).")
        _, _, eval_loader = get_dataloaders(
            cifake_dir=CIFAKE_DIR,
            batch_size=BATCH_SIZE,
            num_workers=NUM_WORKERS,
            smoke_test_samples=None
        )

    y_true = []
    y_pred = []
    y_scores = []

    partition_name = "Validation (Smoke Test)" if smoke_test else "Official Test Dataset"
    logger.info("Evaluating on %s (%d batches)...", partition_name, len(eval_loader))
    for images, labels in tqdm(eval_loader, desc="Evaluating", leave=False):
        images = images.to(device)
        outputs = model(images)
        probs = torch.softmax(outputs, dim=1)

        _, preds = outputs.max(1)

        y_true.extend(labels.cpu().tolist())
        y_pred.extend(preds.cpu().tolist())
        # Probability for class 1 (FAKE)
        y_scores.extend(probs[:, 1].cpu().tolist())

    acc = accuracy_score(y_true, y_pred)
    precision, recall, f1, _ = precision_recall_fscore_support(y_true, y_pred, average="binary", zero_division=0)
    p_class, r_class, f1_class, s_class = precision_recall_fscore_support(y_true, y_pred, average=None, zero_division=0)
    try:
        auc = roc_auc_score(y_true, y_scores)
    except ValueError:
        auc = 0.5  # Only one class present fallback
    cm = confusion_matrix(y_true, y_pred)
    report_text = classification_report(y_true, y_pred, target_names=CLASS_NAMES, zero_division=0)

    import datetime
    eval_date = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    logger.info(f"\n==========================================")
    logger.info(f"FINAL TEST EVALUATION SUMMARY ({eval_date})")
    logger.info(f"Checkpoint: {checkpoint_path} (Epoch {checkpoint.get('epoch', 'N/A')})")
    logger.info(f"Evaluated Samples: {len(y_true)}")
    logger.info(f"Overall Accuracy:  {acc*100:.2f}%")
    logger.info(f"Macro F1-Score:    {f1:.4f}")
    logger.info(f"ROC-AUC:           {auc:.4f}")
    logger.info(f"Per-Class Breakdown:")
    for idx, cname in enumerate(CLASS_NAMES):
        logger.info(f"  {cname}: Precision={p_class[idx]*100:.2f}%, Recall={r_class[idx]*100:.2f}%, F1={f1_class[idx]:.4f}, Support={s_class[idx]}")
    logger.info(f"Confusion Matrix (Rows=True, Cols=Pred):\n{cm}")
    logger.info(f"\nClassification Report:\n{report_text}")
    logger.info(f"==========================================")

    # File outputs
    suffix = "_smoke" if smoke_test else ""
    metrics = {
        "evaluation_date": eval_date,
        "checkpoint_path": str(checkpoint_path.resolve()),
        "checkpoint_best_epoch": checkpoint.get("epoch"),
        "checkpoint_val_loss": checkpoint.get("val_loss"),
        "checkpoint_val_acc": checkpoint.get("val_acc"),
        "test_samples_evaluated": len(y_true),
        "accuracy": float(acc),
        "precision": float(precision),
        "recall": float(recall),
        "f1_score": float(f1),
        "roc_auc": float(auc),
        "class_metrics": {
            CLASS_NAMES[i]: {
                "precision": float(p_class[i]),
                "recall": float(r_class[i]),
                "f1_score": float(f1_class[i]),
                "support": int(s_class[i])
            }
            for i in range(len(CLASS_NAMES))
        },
        "confusion_matrix": cm.tolist()
    }

    metrics_file = RESULTS_DIR / f"metrics{suffix}.json"
    with open(metrics_file, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=4)

    report_file = RESULTS_DIR / f"classification_report{suffix}.txt"
    with open(report_file, "w", encoding="utf-8") as f:
        f.write(report_text)

    cm_path = CONFUSION_MATRIX_DIR / f"confusion_matrix{suffix}.png"
    plot_confusion_matrix(cm, CLASS_NAMES, cm_path)

    roc_path = GRAPHS_DIR / f"roc_curve{suffix}.png"
    plot_roc_curve(y_true, y_scores, auc, roc_path)

    # Plot training history if history file exists
    history_file = (checkpoint_path.parent / "smoke_history.json") if smoke_test else TRAINING_HISTORY_PATH
    if history_file.exists():
        try:
            with open(history_file, "r", encoding="utf-8") as f:
                history = json.load(f)
            plot_training_history(history, GRAPHS_DIR)
        except Exception as e:
            logger.warning("Could not plot training history: %s", e)

    return metrics


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="DeepVerify AI Image Model Evaluation")
    parser.add_argument("--checkpoint", type=str, default=str(BEST_MODEL_PATH), help="Path to checkpoint .pth")
    parser.add_argument("--smoke-test", action="store_true", help="Run quick evaluation on mini subset")
    args = parser.parse_args()

    run_evaluation(
        checkpoint_path=Path(args.checkpoint),
        smoke_test=args.smoke_test
    )

