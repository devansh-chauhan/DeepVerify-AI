import os
import sys
import time
from pathlib import Path
from typing import Dict, Any, Union, Optional
from PIL import Image
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from config import (
    BEST_MODEL_PATH,
    DEVICE,
    CLASS_NAMES,
    LABEL_DISPLAY_NAMES,
    DETECTION_THRESHOLD
)
from src.data.image_dataset import get_eval_transforms
from src.training.model import build_efficientnet_b0


class ImagePredictor:
    """
    Production-grade inference pipeline for deepfake/AI-generated image detection.
    Caches model checkpoint in memory to prevent reload overhead.
    """
    _instance: Optional["ImagePredictor"] = None

    def __init__(self, checkpoint_path: Union[str, Path] = BEST_MODEL_PATH, device: Optional[torch.device] = None):
        self.checkpoint_path = Path(checkpoint_path)
        self.device = device or DEVICE
        self.model = None
        self.transform = get_eval_transforms()
        self.class_names = CLASS_NAMES
        self.label_display = LABEL_DISPLAY_NAMES

        if self.checkpoint_path.exists():
            self._load_checkpoint()
        else:
            # Model file not found yet; will require checkpoint before predict
            self.model = None

    def _load_checkpoint(self):
        """Loads weights from checkpoint file into memory."""
        checkpoint = torch.load(self.checkpoint_path, map_location=self.device)
        self.model = build_efficientnet_b0(num_classes=len(self.class_names), pretrained=False)
        self.model.load_state_dict(checkpoint["model_state_dict"])
        self.model.to(self.device)
        self.model.eval()

    def is_ready(self) -> bool:
        """Returns True if model is loaded and ready for inference."""
        return self.model is not None

    @torch.no_grad()
    def predict(
        self,
        image_input: Union[str, Path, Image.Image],
        threshold: float = DETECTION_THRESHOLD
    ) -> Dict[str, Any]:
        """
        Runs inference on an input image.

        Args:
            image_input: File path (str/Path) or PIL Image object.
            threshold: Probability threshold for classifying as AI-GENERATED (FAKE).

        Returns:
            Dictionary with label, confidence, probabilities, and execution latency.
        """
        if not self.is_ready():
            if self.checkpoint_path.exists():
                self._load_checkpoint()
            else:
                return {
                    "success": False,
                    "error": f"Model checkpoint not found at {self.checkpoint_path}. Train the model first."
                }

        t0 = time.time()

        # Handle file path vs PIL Image
        try:
            if isinstance(image_input, (str, Path)):
                img_path = Path(image_input)
                if not img_path.exists():
                    return {"success": False, "error": f"Image file not found: {img_path}"}
                with Image.open(img_path) as img:
                    image = img.convert("RGB")
            elif isinstance(image_input, Image.Image):
                image = image_input.convert("RGB")
            else:
                return {"success": False, "error": f"Unsupported image input type: {type(image_input)}"}
        except Exception as e:
            return {"success": False, "error": f"Unable to read image: {e}"}

        # Apply preprocessing
        tensor = self.transform(image).unsqueeze(0).to(self.device)

        # Forward pass
        logits = self.model(tensor)
        probs = F.softmax(logits, dim=1).squeeze(0)

        prob_real = float(probs[0].item())
        prob_fake = float(probs[1].item())

        # Prediction decision
        # Class 1 is FAKE / AI-Generated
        is_fake = prob_fake >= threshold
        pred_label_idx = 1 if is_fake else 0
        predicted_class = self.class_names[pred_label_idx]
        display_label = self.label_display.get(pred_label_idx, predicted_class)
        confidence = prob_fake if is_fake else prob_real

        elapsed_ms = (time.time() - t0) * 1000

        return {
            "success": True,
            "prediction": predicted_class,
            "display_label": display_label,
            "is_ai_generated": is_fake,
            "confidence": confidence,
            "probabilities": {
                "REAL": prob_real,
                "FAKE": prob_fake
            },
            "latency_ms": round(elapsed_ms, 2)
        }


# Global singleton helper
_global_predictor: Optional[ImagePredictor] = None

def get_image_predictor(checkpoint_path: Union[str, Path] = BEST_MODEL_PATH) -> ImagePredictor:
    global _global_predictor
    if _global_predictor is None or _global_predictor.checkpoint_path != Path(checkpoint_path):
        _global_predictor = ImagePredictor(checkpoint_path=checkpoint_path)
    return _global_predictor

