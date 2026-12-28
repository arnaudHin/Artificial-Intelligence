"""Load and prepare Microsoft Cats vs Dogs without pickle.

Expected layout:
    PetImages/
        Dog/*.jpg
        Cat/*.jpg

Images are read in deterministic filename order. The split is stratified and
reproducible. Optional random horizontal flips are applied only to training
samples, on the fly, and are disabled by default.
"""

from pathlib import Path
from typing import Dict, Tuple

import cv2
import numpy as np
import torch
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Dataset


DEFAULT_IMAGE_SIZE = (100, 100)
DEFAULT_CATEGORIES = ("Dog", "Cat")  # Dog=0, Cat=1.


def load_images(
    data_dir: str = "PetImages",
    image_size: Tuple[int, int] = DEFAULT_IMAGE_SIZE,
    categories: Tuple[str, ...] = DEFAULT_CATEGORIES,
    color_mode: str = "grayscale",
) -> Tuple[np.ndarray, np.ndarray]:
    """Read images in sorted order, without shuffling.

    Returns uint8 images in NHWC layout (N,H,W,C) and int64 labels.
    OpenCV BGR images are converted to RGB when color_mode='rgb'.
    """
    root = Path(data_dir)
    if not root.is_dir():
        raise FileNotFoundError(f"Dataset directory not found: {root.resolve()}")
    if color_mode not in {"grayscale", "rgb"}:
        raise ValueError("color_mode must be 'grayscale' or 'rgb'")

    images, labels = [], []
    read_mode = cv2.IMREAD_GRAYSCALE if color_mode == "grayscale" else cv2.IMREAD_COLOR

    for label, category in enumerate(categories):
        category_dir = root / category
        if not category_dir.is_dir():
            raise FileNotFoundError(f"Missing class directory: {category_dir.resolve()}")

        paths = sorted(p for p in category_dir.iterdir() if p.is_file())
        for image_path in paths:
            image = cv2.imread(str(image_path), read_mode)
            if image is None:
                print(f"[WARN] Cannot read image, skipped: {image_path}")
                continue
            if color_mode == "rgb":
                image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            image = cv2.resize(image, image_size, interpolation=cv2.INTER_AREA)
            if color_mode == "grayscale":
                image = image[..., np.newaxis]
            images.append(image)
            labels.append(label)

    if not images:
        raise RuntimeError(f"No readable images found in {root.resolve()}")

    x = np.asarray(images, dtype=np.uint8)
    y = np.asarray(labels, dtype=np.int64)
    print(f"Loaded {len(x)} images ({color_mode}): " + ", ".join(
        f"{name}={int(np.sum(y == i))}" for i, name in enumerate(categories)
    ))
    return x, y


def preprocess_images(images: np.ndarray) -> np.ndarray:
    """Convert uint8 pixels [0,255] to float32 pixels [0,1]."""
    return np.asarray(images, dtype=np.float32) / 255.0


def split_dataset(
    x: np.ndarray,
    y: np.ndarray,
    test_size: float = 0.15,
    val_size: float = 0.15,
    random_state: int = 42,
    categories: Tuple[str, ...] = DEFAULT_CATEGORIES,
) -> Dict[str, np.ndarray]:
    """Create reproducible stratified partitions (70/15/15 by default)."""
    if len(x) != len(y):
        raise ValueError("x and y must contain the same number of samples")
    if not (0 < test_size < 1 and 0 < val_size < 1 and test_size + val_size < 1):
        raise ValueError("test_size and val_size must be > 0 and sum to < 1")

    x_train_val, x_test, y_train_val, y_test = train_test_split(
        x, y, test_size=test_size, random_state=random_state, stratify=y
    )
    relative_val_size = val_size / (1.0 - test_size)
    x_train, x_val, y_train, y_val = train_test_split(
        x_train_val, y_train_val, test_size=relative_val_size,
        random_state=random_state, stratify=y_train_val
    )

    splits = {
        "x_train": x_train, "y_train": y_train,
        "x_val": x_val, "y_val": y_val,
        "x_test": x_test, "y_test": y_test,
    }
    for split_name in ("train", "val", "test"):
        labels = splits[f"y_{split_name}"]
        print(f"{split_name:>5}: {len(labels):6d} images | " + ", ".join(
            f"{class_name}={int(np.sum(labels == i))}"
            for i, class_name in enumerate(categories)
        ))
    return splits


class CatsDogsDataset(Dataset):
    """PyTorch Dataset: NHWC NumPy images -> normalized CHW tensors."""

    def __init__(self, images, labels, augment: bool = False):
        self.images = preprocess_images(images)
        self.labels = np.asarray(labels, dtype=np.int64)
        self.augment = augment

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, index):
        # HWC -> CHW, as expected by torch.nn.Conv2d.
        image = torch.from_numpy(self.images[index]).permute(2, 0, 1).contiguous()
        label = torch.tensor(self.labels[index], dtype=torch.float32)

        # Random horizontal flip, applied dynamically to training samples only.
        if self.augment and torch.rand(()) < 0.5:
            image = torch.flip(image, dims=(2,))

        return image, label


def make_dataloaders(
    splits: Dict[str, np.ndarray],
    batch_size: int = 32,
    augment: bool = False,
    shuffle_train: bool = False,
    num_workers: int = 0,
) -> Tuple[DataLoader, DataLoader, DataLoader]:
    """Create train/validation/test DataLoaders; only train can be augmented."""
    train_ds = CatsDogsDataset(splits["x_train"], splits["y_train"], augment=augment)
    val_ds = CatsDogsDataset(splits["x_val"], splits["y_val"], augment=False)
    test_ds = CatsDogsDataset(splits["x_test"], splits["y_test"], augment=False)

    train_loader = DataLoader(
        train_ds, batch_size=batch_size, shuffle=shuffle_train,
        num_workers=num_workers, pin_memory=torch.cuda.is_available()
    )
    val_loader = DataLoader(
        val_ds, batch_size=batch_size, shuffle=False,
        num_workers=num_workers, pin_memory=torch.cuda.is_available()
    )
    test_loader = DataLoader(
        test_ds, batch_size=batch_size, shuffle=False,
        num_workers=num_workers, pin_memory=torch.cuda.is_available()
    )
    return train_loader, val_loader, test_loader


def load_and_prepare_dataset(
    data_dir: str = "PetImages",
    image_size: Tuple[int, int] = DEFAULT_IMAGE_SIZE,
    color_mode: str = "grayscale",
    test_size: float = 0.15,
    val_size: float = 0.15,
    random_state: int = 42,
) -> Dict[str, np.ndarray]:
    """Convenience function: load images, split them, and return raw partitions.

    Preprocessing is deliberately performed by CatsDogsDataset, so it remains
    explicit and can be changed independently from image loading and splitting.
    """
    x, y = load_images(data_dir, image_size=image_size, color_mode=color_mode)
    return split_dataset(
        x, y, test_size=test_size, val_size=val_size,
        random_state=random_state
    )