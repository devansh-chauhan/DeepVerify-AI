import os
import sys
import io
import json
import logging
from pathlib import Path
from typing import Dict, Any, List, Tuple, Optional

import torch
import numpy as np
from PIL import Image, ImageFilter
from torch.utils.data import Dataset, DataLoader
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support,
    roc_auc_score
)
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from config import (
    CIFAKE_DIR,
    BEST_MODEL_PATH,
    ROBUSTNESS_DIR,
    DEVICE,
    BATCH_SIZE,
    NUM_WORKERS,
    CLASS_NAMES,
    CLASS_TO_IDX
)
from src.data.image_dataset import get_eval_transforms, _scan_folder
from src.training.model import build_efficientnet_b0

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("RobustnessImage")


def apply_distortion(image: Image.Image, distortion_type: str, severity: Any) -> Image.Image:
    """
    Applies in-memory image perturbations without modifying files on disk.
    """
    if distortion_type == "baseline":
        return image

    elif distortion_type == "jpeg":
        # Severity is JPEG quality factor (1-100)
        buffer = io.BytesIO()
        image.save(buffer, format="JPEG", quality=int(severity))
        buffer.seek(0)
        return Image.open(buffer).convert("RGB")

    elif distortion_type == "blur":
        # Severity is blur radius
        return image.filter(ImageFilter.GaussianBlur(radius=float(severity)))

    elif distortion_type == "resize":
        # Severity is downscale resolution (e.g. 24, 16, 12)
        orig_w, orig_h = image.size
        down = image.resize((int(severity), int(severity)), Image.Resampling.BILINEAR)
        return down.resize((orig_w, orig_h), Image.Resampling.BILINEAR)

    elif distortion_type == "noise":
        # Severity is noise standard deviation (e.g. 0.02, 0.05, 0.10)
        arr = np.array(image, dtype=np.float32)
        noise = np.random.normal(0, float(severity) * 255.0, arr.shape)
        noisy = np.clip(arr + noise, 0, 255).astype(np.uint8)
        return Image.fromarray(noisy)

    return image


class RobustnessDataset(Dataset):
    """
    Applies a given distortion on-the-fly to test images before evaluation transform.
    """
    def __init__(self, samples: List[Tuple[str, int]], distortion_type: str = "baseline", severity: Any = None, transform = None):
        self.samples = samples
        self.distortion_type = distortion_type
        self.severity = severity
        self.transform = transform

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        path_str, label = self.samples[idx]
        with Image.open(path_str) as img:
            image = img.convert("RGB")

        image = apply_distortion(image, self.distortion_type, self.severity)

        if self.transform:
            image = self.transform(image)

        return image, label


@torch.no_grad()
def evaluate_condition(model, dataloader, device) -> Dict[str, float]:
    y_true = []
    y_pred = []
    y_scores = []

    for images, labels in dataloader:
        images = images.to(device)
        outputs = model(images)
        probs = torch.softmax(outputs, dim=1)
        _, preds = outputs.max(1)

        y_true.extend(labels.cpu().tolist())
        y_pred.extend(preds.cpu().tolist())
        y_scores.extend(probs[:, 1].cpu().tolist())

    acc = accuracy_score(y_true, y_pred)
    precision, recall, f1, _ = precision_recall_fscore_support(y_true, y_pred, average="binary", zero_division=0)
    try:
        auc = roc_auc_score(y_true, y_scores)
    except ValueError:
        auc = 0.5

    return {
        "accuracy": float(acc),
        "precision": float(precision),
        "recall": float(recall),
        "f1_score": float(f1),
        "roc_auc": float(auc),
        "samples": len(y_true)
    }


def plot_robustness_curves(results: Dict[str, Any], output_dir: Path):
    """
    Generates comparison plots showing model resilience across perturbations.
    """
    output_dir.mkdir(parents=True, exist_ok=True)

    # 1. Individual condition plots
    categories = {
        "jpeg": ("JPEG Compression", "Quality Factor", True),
        "blur": ("Gaussian Blur", "Blur Radius (pixels)", False),
        "noise": ("Gaussian Noise", "Noise Sigma (fraction)", False),
        "resize": ("Downscaling Resample", "Downscaled Resolution (px)", True)
    }

    for cat_key, (title, xlabel, higher_is_better_quality) in categories.items():
        conds = [k for k in results if k.startswith(cat_key)]
        if not conds:
            continue

        # Extract values
        x_vals = [results[k]["severity"] for k in conds]
        acc_vals = [results[k]["accuracy"] * 100 for k in conds]
        f1_vals = [results[k]["f1_score"] * 100 for k in conds]

        # Add baseline point
        baseline_acc = results["baseline"]["accuracy"] * 100
        baseline_f1 = results["baseline"]["f1_score"] * 100

        plt.figure(figsize=(7, 4.5))
        plt.plot(x_vals, acc_vals, "bo-", label="Accuracy (%)", lw=2)
        plt.plot(x_vals, f1_vals, "rs--", label="F1-Score (%)", lw=2)
        plt.axhline(baseline_acc, color="gray", linestyle=":", label=f"Baseline Acc ({baseline_acc:.1f}%)")

        plt.title(f"Robustness to {title}", fontsize=13, fontweight="bold")
        plt.xlabel(xlabel, fontsize=11)
        plt.ylabel("Score (%)", fontsize=11)
        plt.ylim([40, 102])
        plt.grid(True, linestyle="--", alpha=0.5)
        plt.legend(loc="lower left" if higher_is_better_quality else "upper right")
        plt.tight_layout()

        fig_path = output_dir / f"{cat_key}_robustness.png"
        plt.savefig(fig_path, dpi=300)
        plt.close()
        logger.info("Saved %s", fig_path)

    # 2. Combined summary bar chart
    plt.figure(figsize=(14, 6))
    cond_names = list(results.keys())
    acc_scores = [results[k]["accuracy"] * 100 for k in cond_names]
    f1_scores = [results[k]["f1_score"] * 100 for k in cond_names]

    x = np.arange(len(cond_names))
    width = 0.35

    plt.bar(x - width/2, acc_scores, width, label="Accuracy (%)", color="#3b82f6")
    plt.bar(x + width/2, f1_scores, width, label="F1-Score (%)", color="#10b981")

    plt.title("DeepVerify AI - Comprehensive Image Robustness Benchmark", fontsize=14, fontweight="bold")
    plt.xlabel("Distortion Condition", fontsize=11)
    plt.ylabel("Performance (%)", fontsize=11)
    plt.xticks(x, [results[k]["display_name"] for k in cond_names], rotation=35, ha="right", fontsize=9)
    plt.ylim([40, 105])
    plt.grid(axis="y", linestyle="--", alpha=0.5)
    plt.axhline(results["baseline"]["accuracy"] * 100, color="red", linestyle="--", alpha=0.7, label="Baseline (Clean)")
    plt.legend(loc="lower left")
    plt.tight_layout()

    summary_path = output_dir / "robustness_summary.png"
    plt.savefig(summary_path, dpi=300)
    plt.close()
    logger.info("Saved summary graph to %s", summary_path)


def run_robustness_evaluation(
    checkpoint_path: Path = BEST_MODEL_PATH,
    batch_size: int = BATCH_SIZE,
    smoke_test: bool = False,
    smoke_samples: int = 200
) -> Dict[str, Any]:
    ROBUSTNESS_DIR.mkdir(parents=True, exist_ok=True)

    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Checkpoint not found at: {checkpoint_path}")

    logger.info("Loading model checkpoint from %s...", checkpoint_path)
    device = DEVICE
    checkpoint = torch.load(checkpoint_path, map_location=device)

    model = build_efficientnet_b0(num_classes=len(CLASS_NAMES), pretrained=False)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device)
    model.eval()

    # Load official untouched test set
    test_real = _scan_folder(CIFAKE_DIR / "test" / "REAL", CLASS_TO_IDX["REAL"])
    test_fake = _scan_folder(CIFAKE_DIR / "test" / "FAKE", CLASS_TO_IDX["FAKE"])
    test_samples = test_real + test_fake

    if smoke_test:
        half = smoke_samples // 2
        test_samples = test_real[:half] + test_fake[:half]
        logger.info("Running ROBUSTNESS SMOKE TEST on %d samples...", len(test_samples))
    else:
        logger.info("Running FULL ROBUSTNESS EVALUATION on all %d official test images...", len(test_samples))

    eval_transform = get_eval_transforms()

    # Define test conditions
    conditions = [
        {"key": "baseline", "name": "Baseline (Clean)", "type": "baseline", "severity": 0},
        # JPEG compression
        {"key": "jpeg_90", "name": "JPEG (Q=90)", "type": "jpeg", "severity": 90},
        {"key": "jpeg_70", "name": "JPEG (Q=70)", "type": "jpeg", "severity": 70},
        {"key": "jpeg_50", "name": "JPEG (Q=50)", "type": "jpeg", "severity": 50},
        {"key": "jpeg_30", "name": "JPEG (Q=30)", "type": "jpeg", "severity": 30},
        # Downscaling / Resizing
        {"key": "resize_24", "name": "Resize (24x24)", "type": "resize", "severity": 24},
        {"key": "resize_16", "name": "Resize (16x16)", "type": "resize", "severity": 16},
        {"key": "resize_12", "name": "Resize (12x12)", "type": "resize", "severity": 12},
        # Gaussian blur
        {"key": "blur_0.5", "name": "Blur (r=0.5)", "type": "blur", "severity": 0.5},
        {"key": "blur_1.0", "name": "Blur (r=1.0)", "type": "blur", "severity": 1.0},
        {"key": "blur_1.5", "name": "Blur (r=1.5)", "type": "blur", "severity": 1.5},
        # Gaussian noise
        {"key": "noise_0.02", "name": "Noise (σ=0.02)", "type": "noise", "severity": 0.02},
        {"key": "noise_0.05", "name": "Noise (σ=0.05)", "type": "noise", "severity": 0.05},
        {"key": "noise_0.10", "name": "Noise (σ=0.10)", "type": "noise", "severity": 0.10},
    ]

    all_results = {}
    import datetime
    eval_date = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    for cond in tqdm(conditions, desc="Evaluating Perturbations"):
        ds = RobustnessDataset(
            samples=test_samples,
            distortion_type=cond["type"],
            severity=cond["severity"],
            transform=eval_transform
        )
        loader = DataLoader(
            ds,
            batch_size=batch_size,
            shuffle=False,
            num_workers=NUM_WORKERS,
            pin_memory=torch.cuda.is_available()
        )

        metrics = evaluate_condition(model, loader, device)
        metrics["display_name"] = cond["name"]
        metrics["distortion_type"] = cond["type"]
        metrics["severity"] = cond["severity"]

        logger.info(
            f"[{cond['name']:<18}] Acc: {metrics['accuracy']*100:.2f}% | "
            f"F1: {metrics['f1_score']*100:.2f}% | AUC: {metrics['roc_auc']:.4f}"
        )
        all_results[cond["key"]] = metrics

    # Save results
    suffix = "_smoke" if smoke_test else ""
    output_json = ROBUSTNESS_DIR / f"robustness_metrics{suffix}.json"
    with open(output_json, "w", encoding="utf-8") as f:
        json.dump({
            "evaluation_date": eval_date,
            "smoke_test": smoke_test,
            "test_images_per_condition": len(test_samples),
            "results": all_results
        }, f, indent=4)
    logger.info("Saved robustness metrics to %s", output_json)

    # Plot graphs
    plot_robustness_curves(all_results, ROBUSTNESS_DIR)

    return all_results


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="DeepVerify AI Image Robustness Evaluation")
    parser.add_argument("--checkpoint", type=str, default=str(BEST_MODEL_PATH), help="Path to checkpoint .pth")
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE, help="Batch size for evaluation")
    parser.add_argument("--smoke-test", action="store_true", help="Run quick robustness smoke test")
    parser.add_argument("--smoke-samples", type=int, default=200, help="Number of samples for smoke test")
    args = parser.parse_args()

    run_robustness_evaluation(
        checkpoint_path=Path(args.checkpoint),
        batch_size=args.batch_size,
        smoke_test=args.smoke_test,
        smoke_samples=args.smoke_samples
    )
