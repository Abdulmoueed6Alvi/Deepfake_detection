import os
import random
from collections import defaultdict
from typing import Callable

import cv2
import numpy as np
import torch
from scipy.fftpack import dct
from torch.utils.data import DataLoader, Dataset
from torchvision import datasets, transforms


IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


def get_transforms(train: bool = True) -> transforms.Compose:
    transform_list: list[Callable] = [transforms.Resize((224, 224))]
    if train:
        transform_list.extend(
            [
                transforms.RandomHorizontalFlip(p=0.5),
                transforms.ColorJitter(brightness=0.15, contrast=0.15, saturation=0.1, hue=0.02),
            ]
        )
    transform_list.extend([transforms.ToTensor(), transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD)])
    return transforms.Compose(transform_list)


def extract_frequency_features_from_bgr(image_bgr: np.ndarray) -> np.ndarray:
    """Compute compact DCT/FFT descriptors for hybrid fusion."""
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
    gray = cv2.resize(gray, (224, 224))

    dct_coeffs = dct(dct(gray.T, norm="ortho").T, norm="ortho")
    fft = np.fft.fft2(gray)
    fft_shift = np.fft.fftshift(fft)
    mag = np.log1p(np.abs(fft_shift))
    phase = np.angle(fft_shift)

    center = mag[96:128, 96:128]
    ring = mag[64:160, 64:160]

    feats = np.array(
        [
            np.mean(np.abs(dct_coeffs)),
            np.std(np.abs(dct_coeffs)),
            np.percentile(np.abs(dct_coeffs), 95),
            np.mean(mag),
            np.std(mag),
            np.percentile(mag, 90),
            np.mean(np.abs(phase)),
            np.std(phase),
            np.mean(center),
            np.std(center),
            np.mean(ring),
            np.std(ring),
            float(np.mean(gray)),
            float(np.std(gray)),
            float(np.mean(cv2.Laplacian(gray, cv2.CV_32F) ** 2)),
            float(np.mean(cv2.Canny(gray.astype(np.uint8), 100, 200) > 0)),
        ],
        dtype=np.float32,
    )
    return feats


class HybridImageFolderDataset(Dataset):
    """ImageFolder wrapper that returns image tensor + frequency features + label."""

    def __init__(
        self,
        root: str,
        transform: transforms.Compose,
        max_samples_per_class: int | None = None,
        seed: int = 42,
    ) -> None:
        if not os.path.exists(root):
            raise FileNotFoundError(f"Dataset split not found: {root}")
        self.image_folder = datasets.ImageFolder(root=root, transform=transform)

        if max_samples_per_class is not None and max_samples_per_class > 0:
            grouped = defaultdict(list)
            for sample in self.image_folder.samples:
                grouped[sample[1]].append(sample)

            rng = random.Random(seed)
            limited_samples = []
            for _, samples in grouped.items():
                if len(samples) > max_samples_per_class:
                    limited_samples.extend(rng.sample(samples, max_samples_per_class))
                else:
                    limited_samples.extend(samples)

            rng.shuffle(limited_samples)
            self.image_folder.samples = limited_samples
            self.image_folder.imgs = limited_samples
            self.image_folder.targets = [label for _, label in limited_samples]

    @property
    def classes(self) -> list[str]:
        return self.image_folder.classes

    @property
    def class_to_idx(self) -> dict[str, int]:
        return self.image_folder.class_to_idx

    def __len__(self) -> int:
        return len(self.image_folder)

    def __getitem__(self, idx: int):
        path, label = self.image_folder.samples[idx]
        image_tensor, label = self.image_folder[idx]

        bgr = cv2.imread(path)
        if bgr is None:
            raise ValueError(f"Failed to decode image: {path}")

        freq = extract_frequency_features_from_bgr(bgr)
        freq_tensor = torch.tensor(freq, dtype=torch.float32)
        label_tensor = torch.tensor([float(label)], dtype=torch.float32)

        return image_tensor, freq_tensor, label_tensor, path


def create_dataloaders(
    dataset_root: str,
    batch_size: int = 16,
    num_workers: int = 0,
    max_samples_per_class: int | None = None,
) -> tuple[DataLoader, DataLoader, dict[str, int]]:
    train_root = os.path.join(dataset_root, "train")
    val_root = os.path.join(dataset_root, "val")
    if not os.path.exists(val_root):
        valid_root = os.path.join(dataset_root, "valid")
        if os.path.exists(valid_root):
            val_root = valid_root

    train_dataset = HybridImageFolderDataset(
        train_root,
        transform=get_transforms(train=True),
        max_samples_per_class=max_samples_per_class,
    )
    val_dataset = HybridImageFolderDataset(
        val_root,
        transform=get_transforms(train=False),
        max_samples_per_class=max_samples_per_class,
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
    )

    return train_loader, val_loader, train_dataset.class_to_idx
