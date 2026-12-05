from pathlib import Path
from typing import Tuple, List, Optional
import torch
from torch.utils.data import Dataset, DataLoader, Subset
from torchvision import transforms
from PIL import Image
from sklearn.model_selection import train_test_split

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from config import (
    CIFAKE_DIR,
    CIFAKE_TRAIN_DIR,
    CIFAKE_TEST_DIR,
    IMAGE_SIZE,
    BATCH_SIZE,
    NUM_WORKERS,
    RANDOM_SEED,
    CLASS_TO_IDX
)


def get_train_transforms(image_size: int = IMAGE_SIZE) -> transforms.Compose:
    """Data augmentation and normalization for training."""
    return transforms.Compose([
        transforms.Resize((image_size, image_size), interpolation=transforms.InterpolationMode.BILINEAR),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomRotation(degrees=10),
        transforms.ColorJitter(brightness=0.1, contrast=0.1),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])


def get_eval_transforms(image_size: int = IMAGE_SIZE) -> transforms.Compose:
    """Standard normalization for validation and testing."""
    return transforms.Compose([
        transforms.Resize((image_size, image_size), interpolation=transforms.InterpolationMode.BILINEAR),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])


class CIFAKEDataset(Dataset):
    """
    Memory-efficient PyTorch Dataset for CIFAKE.
    Stores only file paths and integer labels in RAM.
    Images are loaded and transformed lazily in __getitem__.
    """
    def __init__(self, samples: List[Tuple[str, int]], transform=None):
        self.samples = samples
        self.transform = transform

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        path_str, label = self.samples[idx]
        try:
            with Image.open(path_str) as img:
                image = img.convert("RGB")
        except Exception as e:
            raise RuntimeError(f"Error loading image {path_str}: {e}")

        if self.transform:
            image = self.transform(image)

        return image, label


def _scan_folder(folder: Path, label: int) -> List[Tuple[str, int]]:
    """Scan directory for valid image files and pair with label."""
    if not folder.exists():
        raise FileNotFoundError(f"Folder not found: {folder}")
    valid_exts = {".jpg", ".jpeg", ".png"}
    return [(str(p), label) for p in folder.iterdir() if p.suffix.lower() in valid_exts]


def build_cifake_data(
    cifake_dir: Path = CIFAKE_DIR,
    val_split: float = 0.2,
    seed: int = RANDOM_SEED
) -> Tuple[List[Tuple[str, int]], List[Tuple[str, int]], List[Tuple[str, int]]]:
    """
    Discovers CIFAKE images, performs stratified train/val split on official train folder,
    and preserves untouched official test folder.
    """
    train_real_dir = cifake_dir / "train" / "REAL"
    train_fake_dir = cifake_dir / "train" / "FAKE"
    test_real_dir = cifake_dir / "test" / "REAL"
    test_fake_dir = cifake_dir / "test" / "FAKE"

    train_real = _scan_folder(train_real_dir, CLASS_TO_IDX["REAL"])
    train_fake = _scan_folder(train_fake_dir, CLASS_TO_IDX["FAKE"])
    all_train = train_real + train_fake

    test_real = _scan_folder(test_real_dir, CLASS_TO_IDX["REAL"])
    test_fake = _scan_folder(test_fake_dir, CLASS_TO_IDX["FAKE"])
    all_test = test_real + test_fake

    # Stratified train/val split
    labels = [sample[1] for sample in all_train]
    train_samples, val_samples = train_test_split(
        all_train,
        test_size=val_split,
        stratify=labels,
        random_state=seed,
        shuffle=True
    )

    return train_samples, val_samples, all_test


def get_dataloaders(
    cifake_dir: Path = CIFAKE_DIR,
    batch_size: int = BATCH_SIZE,
    num_workers: int = NUM_WORKERS,
    val_split: float = 0.2,
    seed: int = RANDOM_SEED,
    smoke_test_samples: Optional[int] = None
) -> Tuple[DataLoader, DataLoader, DataLoader]:
    """
    Creates reproducible DataLoader instances for Train, Validation, and Test sets.
    """
    train_samples, val_samples, test_samples = build_cifake_data(
        cifake_dir=cifake_dir,
        val_split=val_split,
        seed=seed
    )

    if smoke_test_samples:
        half_train = smoke_test_samples // 2
        train_samples = (
            [s for s in train_samples if s[1] == 0][:half_train] +
            [s for s in train_samples if s[1] == 1][:half_train]
        )
        half_val = max(half_train // 4, 32)
        val_samples = (
            [s for s in val_samples if s[1] == 0][:half_val] +
            [s for s in val_samples if s[1] == 1][:half_val]
        )
        half_test = max(half_train // 4, 32)
        test_samples = (
            [s for s in test_samples if s[1] == 0][:half_test] +
            [s for s in test_samples if s[1] == 1][:half_test]
        )

    train_dataset = CIFAKEDataset(train_samples, transform=get_train_transforms())
    val_dataset = CIFAKEDataset(val_samples, transform=get_eval_transforms())
    test_dataset = CIFAKEDataset(test_samples, transform=get_eval_transforms())

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available()
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available()
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available()
    )

    return train_loader, val_loader, test_loader
