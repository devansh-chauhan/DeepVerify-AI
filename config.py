
from pathlib import Path
import torch

# ==========================================
# PROJECT CONFIGURATION
# ==========================================

PROJECT_NAME = "DeepVerify AI"
PROJECT_ROOT = Path(__file__).resolve().parent

# ==========================================
# DIRECTORY PATHS
# ==========================================

ASSETS_DIR = PROJECT_ROOT / "assets"

DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
METADATA_DIR = DATA_DIR / "metadata"
CIFAKE_DIR = PROJECT_ROOT / "dataset" / "cifake"
CIFAKE_TRAIN_DIR = CIFAKE_DIR / "train"
CIFAKE_TEST_DIR = CIFAKE_DIR / "test"

MODELS_DIR = PROJECT_ROOT / "models"

SRC_DIR = PROJECT_ROOT / "src"

EVALUATION_DIR = PROJECT_ROOT / "evaluation"
RESULTS_DIR = EVALUATION_DIR / "results"
GRAPHS_DIR = EVALUATION_DIR / "graphs"
CONFUSION_MATRIX_DIR = EVALUATION_DIR / "confusion_matrices"
ROBUSTNESS_DIR = EVALUATION_DIR / "robustness"

TEMP_DIR = PROJECT_ROOT / "temp"

# ==========================================
# DATASET CONFIGURATION
# ==========================================

CLASS_NAMES = ["REAL", "FAKE"]

CLASS_TO_IDX = {
    "REAL": 0,
    "FAKE": 1,
    "authentic": 0,
    "manipulated": 1
}

LABEL_DISPLAY_NAMES = {
    0: "REAL (Authentic)",
    1: "FAKE (AI-Generated)"
}

NUM_CLASSES = len(CLASS_NAMES)

TRAIN_DIR = PROCESSED_DATA_DIR / "train"
VAL_DIR = PROCESSED_DATA_DIR / "val"
TEST_DIR = PROCESSED_DATA_DIR / "test"

METADATA_FILE = METADATA_DIR / "dataset.csv"

# ==========================================
# IMAGE CONFIGURATION
# ==========================================

IMAGE_SIZE = 224
IMAGE_CHANNELS = 3

# ==========================================
# TRAINING CONFIGURATION
# ==========================================

BATCH_SIZE = 64
NUM_EPOCHS = 10

LEARNING_RATE = 0.0001
WEIGHT_DECAY = 0.0001

EARLY_STOPPING_PATIENCE = 3

# Windows: 0 workers avoids multithreading spawn issues in Windows PowerShell.
NUM_WORKERS = 0

RANDOM_SEED = 42

# ==========================================
# MODEL CONFIGURATION
# ==========================================

BASELINE_MODEL_NAME = "CNN"
TRANSFER_MODEL_NAME = "EfficientNet-B0"

BASELINE_MODEL_PATH = MODELS_DIR / "cnn_baseline.pth"
BEST_MODEL_PATH = MODELS_DIR / "efficientnet_best.pth"

TRAINING_HISTORY_PATH = MODELS_DIR / "training_history.json"

# ==========================================
# DEVICE CONFIGURATION
# ==========================================

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

CUDA_AVAILABLE = torch.cuda.is_available()

if CUDA_AVAILABLE:
    GPU_NAME = torch.cuda.get_device_name(0)
else:
    GPU_NAME = "CPU"

# ==========================================
# INFERENCE CONFIGURATION
# ==========================================

# Initial decision threshold; must be selected
# using validation data before final evaluation.
DETECTION_THRESHOLD = 0.5

# ==========================================
# RANDOM SEED
# ==========================================

def set_seed(seed=RANDOM_SEED):
    import random
    import numpy as np

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# ==========================================
# PROJECT INFORMATION
# ==========================================

def get_project_info():
    return {
        "project": PROJECT_NAME,
        "root": str(PROJECT_ROOT),
        "device": str(DEVICE),
        "gpu": GPU_NAME,
        "cuda_available": CUDA_AVAILABLE,
        "image_size": IMAGE_SIZE,
        "batch_size": BATCH_SIZE,
        "classes": CLASS_NAMES
    }
