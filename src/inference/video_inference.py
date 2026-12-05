
from pathlib import Path

import cv2
import torch
from PIL import Image

from config import DEVICE
from src.data.uadfv_dataset import get_transforms
from src.training.model import build_efficientnet_b0


PROJECT_ROOT = Path(__file__).resolve().parents[2]
VIDEO_MODEL_PATH = PROJECT_ROOT / "models" / "uadfv_video_best.pth"

FRAMES_PER_VIDEO = 8
DETECTION_THRESHOLD = 0.5


class VideoPredictor:

    def __init__(self, model_path=VIDEO_MODEL_PATH):
        self.device = DEVICE
        self.transform = get_transforms(training=False)

        if not model_path.is_file():
            raise FileNotFoundError(
                f"Video checkpoint not found: {model_path}"
            )

        checkpoint = torch.load(
            model_path,
            map_location=self.device,
            weights_only=False
        )

        if checkpoint.get("architecture") != "EfficientNet-B0":
            raise ValueError("Unexpected video model architecture.")

        if checkpoint.get("class_to_idx") != {
            "REAL": 0,
            "FAKE": 1
        }:
            raise ValueError("Unexpected video class mapping.")

        self.model = build_efficientnet_b0(
            num_classes=2,
            pretrained=False
        )

        self.model.load_state_dict(
            checkpoint["model_state_dict"]
        )

        self.model.to(self.device)
        self.model.eval()

    def extract_frames(self, video_path):

        video_path = Path(video_path)

        if not video_path.is_file():
            raise FileNotFoundError(video_path)

        cap = cv2.VideoCapture(str(video_path))

        if not cap.isOpened():
            raise RuntimeError("Could not open the video.")

        try:
            frame_count = int(
                cap.get(cv2.CAP_PROP_FRAME_COUNT)
            )
            fps = cap.get(cv2.CAP_PROP_FPS)

            if frame_count <= 0 or fps <= 0:
                raise RuntimeError(
                    "Invalid video frame count or FPS."
                )

            duration = frame_count / fps
            frames = []

            for index in range(FRAMES_PER_VIDEO):
                fraction = (index + 1) / (
                    FRAMES_PER_VIDEO + 1
                )
                timestamp = duration * fraction

                cap.set(
                    cv2.CAP_PROP_POS_MSEC,
                    timestamp * 1000
                )

                success, frame = cap.read()

                if not success or frame is None:
                    raise RuntimeError(
                        f"Could not extract frame {index + 1}/"
                        f"{FRAMES_PER_VIDEO}."
                    )

                frame = cv2.cvtColor(
                    frame,
                    cv2.COLOR_BGR2RGB
                )

                image = Image.fromarray(frame)
                frames.append(self.transform(image))

            return torch.stack(frames)

        finally:
            cap.release()

    def predict(self, video_path):

        import time
        start_time = time.perf_counter()

        try:
            frames = self.extract_frames(video_path)
            frames = frames.to(self.device)

            with torch.inference_mode():
                logits = self.model(frames)
                probabilities = torch.softmax(
                    logits,
                    dim=1
                )

            frame_fake_probabilities = (
                probabilities[:, 1].cpu().tolist()
            )

            mean_fake_probability = sum(
                frame_fake_probabilities
            ) / len(frame_fake_probabilities)

            prediction = (
                "FAKE"
                if mean_fake_probability >= DETECTION_THRESHOLD
                else "REAL"
            )

            confidence = max(
                mean_fake_probability,
                1 - mean_fake_probability
            ) * 100

            latency = (
                time.perf_counter() - start_time
            ) * 1000

            return {
                "success": True,
                "prediction": prediction,
                "display_label": prediction,
                "is_ai_generated": prediction == "FAKE",
                "confidence": round(confidence, 2),
                "probabilities": {
                    "REAL": round(
                        (1 - mean_fake_probability) * 100,
                        2
                    ),
                    "FAKE": round(
                        mean_fake_probability * 100,
                        2
                    )
                },
                "frame_probabilities": [
                    round(value * 100, 2)
                    for value in frame_fake_probabilities
                ],
                "frames_analyzed": len(frame_fake_probabilities),
                "latency_ms": round(latency, 2)
            }

        except Exception as exc:
            return {
                "success": False,
                "error": str(exc)
            }


_video_predictor = None


def get_video_predictor():
    global _video_predictor

    if _video_predictor is None:
        _video_predictor = VideoPredictor()

    return _video_predictor
