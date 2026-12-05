import csv
from pathlib import Path

import torch
from PIL import Image
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms

PROJECT_ROOT = Path(__file__).resolve().parents[2]
MANIFEST_PATH = PROJECT_ROOT / "data/metadata/uadfv_frames.csv"

IMAGE_SIZE = 224
BATCH_SIZE = 8
NUM_WORKERS = 0

CLASS_TO_IDX = {"REAL": 0, "FAKE": 1}

MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]


def get_transforms(training=False):
    operations = [
        transforms.Resize(
            (IMAGE_SIZE, IMAGE_SIZE),
            interpolation=transforms.InterpolationMode.BILINEAR
        )
    ]

    if training:
        operations.extend([
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomRotation(degrees=5),
            transforms.ColorJitter(
                brightness=0.08,
                contrast=0.08
            )
        ])

    operations.extend([
        transforms.ToTensor(),
        transforms.Normalize(mean=MEAN, std=STD)
    ])

    return transforms.Compose(operations)


class UADFVDataset(Dataset):
    def __init__(self, split, training=False):
        if split not in ("train", "val", "test"):
            raise ValueError(f"Invalid split: {split}")

        if not MANIFEST_PATH.exists():
            raise FileNotFoundError(MANIFEST_PATH)

        with MANIFEST_PATH.open(
            encoding="utf-8", newline=""
        ) as file:
            rows = list(csv.DictReader(file))

        self.samples = [r for r in rows if r["split"] == split]
        self.transform = get_transforms(training)

        if not self.samples:
            raise ValueError(f"No samples found for {split}")

        for row in self.samples:
            if row["label"] not in CLASS_TO_IDX:
                raise ValueError(f"Invalid label: {row['label']}")

            path = PROJECT_ROOT / row["frame_path"]
            if not path.is_file():
                raise FileNotFoundError(path)

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        row = self.samples[index]
        path = PROJECT_ROOT / row["frame_path"]

        try:
            with Image.open(path) as image:
                image = image.convert("RGB")
                image = self.transform(image)
        except Exception as exc:
            raise RuntimeError(
                f"Could not load frame {path}: {exc}"
            ) from exc

        label = CLASS_TO_IDX[row["label"]]

        return (
            image,
            label,
            row["video_path"],
            row["pair_id"]
        )


def build_uadfv_loaders(batch_size=BATCH_SIZE):
    datasets = {
        split: UADFVDataset(
            split=split,
            training=(split == "train")
        )
        for split in ("train", "val", "test")
    }

    loaders = {
        split: DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=(split == "train"),
            num_workers=NUM_WORKERS,
            pin_memory=torch.cuda.is_available()
        )
        for split, dataset in datasets.items()
    }

    return loaders["train"], loaders["val"], loaders["test"]
