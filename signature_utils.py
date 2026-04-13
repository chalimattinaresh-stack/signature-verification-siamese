from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from skimage.morphology import skeletonize


class SignatureVerificationError(Exception):
    pass


@dataclass
class ProcessedSignature:
    grayscale: np.ndarray
    binary: np.ndarray
    skeleton: np.ndarray
    region: np.ndarray
    contour: np.ndarray
    features: np.ndarray
    metrics: dict


def read_image(image_path: Path) -> np.ndarray:
    image = cv2.imread(str(image_path))
    if image is None:
        raise SignatureVerificationError(f"Unable to read image: {image_path.name}")
    return image


def preprocess_signature(image_path: Path) -> ProcessedSignature:
    image = read_image(image_path)

    blurred = cv2.GaussianBlur(image, (5, 5), 0)
    grayscale = cv2.cvtColor(blurred, cv2.COLOR_BGR2GRAY)
    _, binary_inv = cv2.threshold(
        grayscale, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU
    )

    kernel = np.ones((3, 3), np.uint8)
    binary_inv = cv2.morphologyEx(binary_inv, cv2.MORPH_OPEN, kernel, iterations=1)
    binary_inv = cv2.morphologyEx(binary_inv, cv2.MORPH_CLOSE, kernel, iterations=1)

    contours, _ = cv2.findContours(binary_inv, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        raise SignatureVerificationError(
            f"No signature contours found in {image_path.name}. Use a clearer image."
        )

    contour = max(contours, key=cv2.contourArea)
    x, y, w, h = cv2.boundingRect(contour)
    padding = 10
    x0 = max(x - padding, 0)
    y0 = max(y - padding, 0)
    x1 = min(x + w + padding, binary_inv.shape[1])
    y1 = min(y + h + padding, binary_inv.shape[0])
    region = binary_inv[y0:y1, x0:x1]

    if region.size == 0:
        raise SignatureVerificationError(
            f"Could not isolate the signature region in {image_path.name}."
        )

    resized = cv2.resize(region, (220, 120), interpolation=cv2.INTER_AREA)
    binary = (resized > 0).astype(np.uint8)
    skeleton = skeletonize(binary > 0).astype(np.uint8)
    features, metrics = extract_feature_vector(binary, skeleton, contour, grayscale.shape)

    return ProcessedSignature(
        grayscale=grayscale,
        binary=binary,
        skeleton=skeleton,
        region=resized,
        contour=contour,
        features=features,
        metrics=metrics,
    )


def extract_feature_vector(
    binary: np.ndarray,
    skeleton: np.ndarray,
    contour: np.ndarray,
    original_shape: tuple[int, int],
) -> tuple[np.ndarray, dict]:
    h, w = binary.shape
    area = float(np.count_nonzero(binary))
    density = area / float(h * w)
    skeleton_length = float(np.count_nonzero(skeleton))

    perimeter = float(cv2.arcLength(contour, True))
    contour_area = float(max(cv2.contourArea(contour), 1.0))
    x, y, cw, ch = cv2.boundingRect(contour)
    aspect_ratio = cw / float(max(ch, 1))
    extent = contour_area / float(max(cw * ch, 1))
    hull = cv2.convexHull(contour)
    hull_area = float(max(cv2.contourArea(hull), 1.0))
    solidity = contour_area / hull_area

    edge_map = cv2.Canny((binary * 255).astype(np.uint8), 100, 200)
    edge_density = float(np.count_nonzero(edge_map)) / float(h * w)

    horizontal_projection = binary.sum(axis=1).astype(np.float32)
    vertical_projection = binary.sum(axis=0).astype(np.float32)
    grid_density = compute_grid_density(binary)

    moments = cv2.moments((binary * 255).astype(np.uint8))
    hu_moments = cv2.HuMoments(moments).flatten()
    hu_moments = -np.sign(hu_moments) * np.log10(np.abs(hu_moments) + 1e-10)

    endpoint_count, branch_count = analyze_skeleton_points(skeleton)

    feature_vector = np.concatenate(
        [
            np.array(
                [
                    density,
                    skeleton_length / float(h * w),
                    perimeter / float((original_shape[0] + original_shape[1]) or 1),
                    aspect_ratio,
                    extent,
                    solidity,
                    edge_density,
                    endpoint_count / 100.0,
                    branch_count / 100.0,
                ],
                dtype=np.float32,
            ),
            horizontal_projection / float(max(horizontal_projection.max(), 1.0)),
            vertical_projection / float(max(vertical_projection.max(), 1.0)),
            grid_density,
            hu_moments.astype(np.float32),
        ]
    )

    metrics = {
        "stroke_density": density,
        "skeleton_ratio": skeleton_length / float(h * w),
        "shape_aspect_ratio": aspect_ratio,
        "extent": extent,
        "solidity": solidity,
        "edge_density": edge_density,
        "endpoints": endpoint_count,
        "branch_points": branch_count,
    }
    return feature_vector, metrics


def analyze_skeleton_points(skeleton: np.ndarray) -> tuple[int, int]:
    padded = np.pad(skeleton, 1, mode="constant")
    endpoints = 0
    branch_points = 0

    points = np.argwhere(skeleton > 0)
    for y, x in points:
        local = padded[y : y + 3, x : x + 3]
        neighbors = int(local.sum()) - 1
        if neighbors == 1:
            endpoints += 1
        elif neighbors > 2:
            branch_points += 1

    return endpoints, branch_points


def compute_grid_density(binary: np.ndarray) -> np.ndarray:
    grid_rows = 4
    grid_cols = 4
    rows = np.array_split(binary, grid_rows, axis=0)
    features = []

    for row_block in rows:
        for cell in np.array_split(row_block, grid_cols, axis=1):
            features.append(float(np.count_nonzero(cell)) / float(cell.size))

    return np.array(features, dtype=np.float32)


def cosine_similarity(vector_a: np.ndarray, vector_b: np.ndarray) -> float:
    denom = float(np.linalg.norm(vector_a) * np.linalg.norm(vector_b))
    if denom == 0:
        return 0.0
    return float(np.dot(vector_a, vector_b) / denom)


def metric_similarity(value_a: float, value_b: float) -> float:
    scale = max(abs(value_a), abs(value_b), 1e-6)
    return max(0.0, 1.0 - (abs(value_a - value_b) / scale))


def verify_signatures(reference_path: Path, test_path: Path) -> dict:
    reference = preprocess_signature(reference_path)
    test = preprocess_signature(test_path)

    feature_similarity = cosine_similarity(reference.features, test.features)
    structure_similarity = metric_similarity(
        reference.metrics["skeleton_ratio"], test.metrics["skeleton_ratio"]
    )
    shape_similarity = np.mean(
        [
            metric_similarity(
                reference.metrics["shape_aspect_ratio"], test.metrics["shape_aspect_ratio"]
            ),
            metric_similarity(reference.metrics["extent"], test.metrics["extent"]),
            metric_similarity(reference.metrics["solidity"], test.metrics["solidity"]),
        ]
    )
    stroke_similarity = np.mean(
        [
            metric_similarity(
                reference.metrics["stroke_density"], test.metrics["stroke_density"]
            ),
            metric_similarity(reference.metrics["edge_density"], test.metrics["edge_density"]),
            metric_similarity(float(reference.metrics["endpoints"]), float(test.metrics["endpoints"])),
            metric_similarity(
                float(reference.metrics["branch_points"]), float(test.metrics["branch_points"])
            ),
        ]
    )

    similarity_score = (
        (0.55 * feature_similarity)
        + (0.20 * structure_similarity)
        + (0.15 * shape_similarity)
        + (0.10 * stroke_similarity)
    )
    similarity_score = float(np.clip(similarity_score, 0.0, 1.0))

    threshold = 0.78
    is_genuine = similarity_score >= threshold
    decision = "Genuine" if is_genuine else "Forged"
    verdict_class = "genuine" if is_genuine else "forged"
    confidence = abs(similarity_score - threshold) / max(threshold, 1.0 - threshold)
    confidence = float(np.clip(confidence, 0.0, 1.0))

    summary = (
        "The signatures are highly similar in stroke structure, contour shape, and skeleton pattern."
        if is_genuine
        else "The signatures differ enough in structure and shape to be classified as likely forged."
    )

    pipeline = [
        "DIP: Gaussian blur, grayscale conversion, Otsu thresholding, and skeletonization.",
        "CV: Signature-region extraction, contour analysis, edge detection, and stroke metrics.",
        "ANN/Similarity: Weighted feature-vector comparison using cosine similarity and structural scoring.",
    ]

    feature_breakdown = [
        {
            "label": "Feature Vector Similarity",
            "value": round(feature_similarity * 100, 2),
        },
        {
            "label": "Stroke Structure Match",
            "value": round(structure_similarity * 100, 2),
        },
        {
            "label": "Shape Match",
            "value": round(shape_similarity * 100, 2),
        },
        {
            "label": "Edge and Stroke Match",
            "value": round(stroke_similarity * 100, 2),
        },
    ]

    return {
        "decision": decision,
        "verdict_class": verdict_class,
        "similarity_percentage": round(similarity_score * 100, 2),
        "threshold_percentage": round(threshold * 100, 2),
        "confidence_percentage": round(confidence * 100, 2),
        "summary": summary,
        "pipeline": pipeline,
        "feature_breakdown": feature_breakdown,
    }
