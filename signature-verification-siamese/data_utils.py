from __future__ import annotations

import csv
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset


def preprocess_signature_image(image_path: Path, image_size: tuple[int, int] = (155, 220)) -> np.ndarray:
    image = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE)
    if image is None:
        raise ValueError(f"Unable to read image: {image_path}")

    blurred = cv2.GaussianBlur(image, (5, 5), 0)
    _, binary_inv = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)

    contours, _ = cv2.findContours(binary_inv, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if contours:
        contour = max(contours, key=cv2.contourArea)
        x, y, w, h = cv2.boundingRect(contour)
        pad = 10
        x0 = max(x - pad, 0)
        y0 = max(y - pad, 0)
        x1 = min(x + w + pad, binary_inv.shape[1])
        y1 = min(y + h + pad, binary_inv.shape[0])
        cropped = binary_inv[y0:y1, x0:x1]
    else:
        cropped = binary_inv

    resized = cv2.resize(cropped, image_size[::-1], interpolation=cv2.INTER_AREA)
    normalized = resized.astype(np.float32) / 255.0
    return normalized[np.newaxis, :, :]


def tensor_from_image(image_path: Path, image_size: tuple[int, int] = (155, 220)) -> torch.Tensor:
    return torch.tensor(preprocess_signature_image(image_path, image_size), dtype=torch.float32)


class SignatureCSVDataset(Dataset):
    def __init__(self, csv_path: Path, image_root: Path, image_size: tuple[int, int] = (155, 220)) -> None:
        self.csv_path = Path(csv_path)
        self.image_root = Path(image_root)
        self.image_size = image_size
        self.samples: list[tuple[Path, Path, float]] = []
        self._load_samples()

        if not self.samples:
            raise ValueError(f"No valid pairs found in CSV: {self.csv_path}")

    def _load_samples(self) -> None:
        with self.csv_path.open(newline="", encoding="utf-8") as handle:
            reader = csv.reader(handle)
            for row in reader:
                if len(row) < 3:
                    continue
                left_rel, right_rel, label = row[0].strip(), row[1].strip(), row[2].strip()
                left_path = self.image_root / left_rel
                right_path = self.image_root / right_rel
                if not left_path.exists() or not right_path.exists():
                    continue

                # Dataset label: 0 = genuine match, 1 = forged/non-match.
                target = 1.0 if label == "0" else 0.0
                self.samples.append((left_path, right_path, target))

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        image_a_path, image_b_path, label = self.samples[index]
        tensor_a = torch.tensor(preprocess_signature_image(image_a_path, self.image_size), dtype=torch.float32)
        tensor_b = torch.tensor(preprocess_signature_image(image_b_path, self.image_size), dtype=torch.float32)
        target = torch.tensor([label], dtype=torch.float32)
        return tensor_a, tensor_b, target
