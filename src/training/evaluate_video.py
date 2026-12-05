
import csv
import json
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    classification_report,
    roc_curve
)

from config import DEVICE
from src.data.uadfv_dataset import build_uadfv_loaders
from src.training.model import build_efficientnet_b0


PROJECT_ROOT = Path(__file__).resolve().parents[2]

CHECKPOINT_PATH = (
    PROJECT_ROOT / "models" / "uadfv_video_best.pth"
)

OUTPUT_DIR = (
    PROJECT_ROOT / "evaluation" / "video_test"
)

THRESHOLD = 0.5


def main():

    if OUTPUT_DIR.exists():
        raise FileExistsError(
            f"Output directory already exists: {OUTPUT_DIR}. "
            "Existing evaluation results will not be overwritten."
        )

    if not CHECKPOINT_PATH.is_file():
        raise FileNotFoundError(CHECKPOINT_PATH)

    print("Loading video checkpoint...")

    checkpoint = torch.load(
        CHECKPOINT_PATH,
        map_location=DEVICE,
        weights_only=False
    )

    if checkpoint.get("architecture") != "EfficientNet-B0":
        raise ValueError("Unexpected model architecture.")

    if checkpoint.get("class_to_idx") != {
        "REAL": 0,
        "FAKE": 1
    }:
        raise ValueError("Unexpected class mapping.")

    model = build_efficientnet_b0(
        num_classes=2,
        pretrained=False
    )

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    model.to(DEVICE)
    model.eval()

    print("Checkpoint loaded on:", DEVICE)
    print("Loading UADFV test dataset...")

    _, _, test_loader = build_uadfv_loaders()

    video_predictions = defaultdict(list)
    video_labels = {}

    print("Evaluating test frames...")

    with torch.inference_mode():

        for batch_index, batch in enumerate(test_loader, start=1):

            images, labels, video_paths, pair_ids = batch

            images = images.to(DEVICE)

            logits = model(images)

            probabilities = torch.softmax(
                logits,
                dim=1
            )[:, 1].cpu().numpy()

            labels = labels.cpu().numpy()

            for video_path, label, probability in zip(
                video_paths,
                labels,
                probabilities
            ):

                if video_path in video_labels:
                    if video_labels[video_path] != int(label):
                        raise ValueError(
                            f"Inconsistent labels: {video_path}"
                        )

                video_labels[video_path] = int(label)

                video_predictions[video_path].append(
                    float(probability)
                )

            print(
                f"Processed batch {batch_index}/"
                f"{len(test_loader)}"
            )

    y_true = []
    y_scores = []
    prediction_rows = []

    for video_path in sorted(video_predictions):

        probabilities = video_predictions[video_path]

        if len(probabilities) != 8:
            raise ValueError(
                f"Expected 8 frames for {video_path}, "
                f"found {len(probabilities)}"
            )

        mean_fake_probability = float(
            np.mean(probabilities)
        )

        actual_label = video_labels[video_path]

        predicted_label = int(
            mean_fake_probability >= THRESHOLD
        )

        y_true.append(actual_label)
        y_scores.append(mean_fake_probability)

        prediction_rows.append({
            "video_path": video_path,
            "actual_label": (
                "FAKE" if actual_label == 1 else "REAL"
            ),
            "predicted_label": (
                "FAKE" if predicted_label == 1 else "REAL"
            ),
            "real_probability": (
                1 - mean_fake_probability
            ),
            "fake_probability": mean_fake_probability,
            "frames_analyzed": len(probabilities),
            "correct": actual_label == predicted_label
        })

    y_true = np.array(y_true)
    y_scores = np.array(y_scores)
    y_pred = (y_scores >= THRESHOLD).astype(int)

    if len(y_true) != 16:
        raise ValueError(
            f"Expected 16 test videos, found {len(y_true)}"
        )

    if len(set(y_true.tolist())) != 2:
        raise ValueError(
            "Test set must contain both REAL and FAKE videos."
        )

    metrics = {
        "checkpoint": str(CHECKPOINT_PATH.relative_to(PROJECT_ROOT)),
        "architecture": "EfficientNet-B0",
        "dataset": "UADFV",
        "split": "test",
        "aggregation": "mean_frame_fake_probability",
        "frames_per_video": 8,
        "threshold": THRESHOLD,
        "test_videos": len(y_true),
        "real_videos": int(np.sum(y_true == 0)),
        "fake_videos": int(np.sum(y_true == 1)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(
            precision_score(y_true, y_pred, zero_division=0)
        ),
        "recall": float(
            recall_score(y_true, y_pred, zero_division=0)
        ),
        "f1_score": float(
            f1_score(y_true, y_pred, zero_division=0)
        ),
        "roc_auc": float(
            roc_auc_score(y_true, y_scores)
        ),
        "confusion_matrix": confusion_matrix(
            y_true,
            y_pred,
            labels=[0, 1]
        ).tolist()
    }

    OUTPUT_DIR.mkdir(parents=True, exist_ok=False)

    with (OUTPUT_DIR / "metrics.json").open(
        "w", encoding="utf-8"
    ) as file:
        json.dump(metrics, file, indent=4)

    report = classification_report(
        y_true,
        y_pred,
        labels=[0, 1],
        target_names=["REAL", "FAKE"],
        zero_division=0
    )

    (OUTPUT_DIR / "classification_report.txt").write_text(
        report,
        encoding="utf-8"
    )

    with (OUTPUT_DIR / "predictions.csv").open(
        "w", newline="", encoding="utf-8"
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=prediction_rows[0].keys()
        )

        writer.writeheader()
        writer.writerows(prediction_rows)

    cm = np.array(metrics["confusion_matrix"])

    fig, ax = plt.subplots(figsize=(6, 5))

    image = ax.imshow(cm, cmap="Blues")

    ax.set(
        xticks=[0, 1],
        yticks=[0, 1],
        xticklabels=["REAL", "FAKE"],
        yticklabels=["REAL", "FAKE"],
        xlabel="Predicted Label",
        ylabel="Actual Label",
        title="UADFV Video Test Confusion Matrix"
    )

    for i in range(2):
        for j in range(2):
            ax.text(
                j, i, str(cm[i, j]),
                ha="center",
                va="center",
                color="black"
            )

    fig.colorbar(image, ax=ax)
    fig.tight_layout()
    fig.savefig(
        OUTPUT_DIR / "confusion_matrix.png",
        dpi=300
    )
    plt.close(fig)

    fpr, tpr, _ = roc_curve(y_true, y_scores)

    fig, ax = plt.subplots(figsize=(6, 5))

    ax.plot(
        fpr,
        tpr,
        label=f"ROC-AUC = {metrics['roc_auc']:.4f}"
    )

    ax.plot(
        [0, 1],
        [0, 1],
        linestyle="--",
        label="Random Classifier"
    )

    ax.set(
        xlabel="False Positive Rate",
        ylabel="True Positive Rate",
        title="UADFV Video Test ROC Curve"
    )

    ax.legend()
    fig.tight_layout()
    fig.savefig(
        OUTPUT_DIR / "roc_curve.png",
        dpi=300
    )
    plt.close(fig)

    print("\nVIDEO TEST EVALUATION COMPLETE")
    print(json.dumps(metrics, indent=4))
    print("\nClassification Report:\n")
    print(report)
    print("\nSaved results to:", OUTPUT_DIR)


if __name__ == "__main__":
    main()
