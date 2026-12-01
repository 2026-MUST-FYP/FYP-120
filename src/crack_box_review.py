"""Geometry and local line evidence for rescoring YOLO crack boxes."""

import cv2
import numpy as np


FEATURES = ("detector_logit", "log_short_side", "log_aspect", "line_coherence", "edge_density",
            "edge_center_ratio", "intensity_spread")


def box_features(image, boxes, scores):
    if not len(boxes):
        return np.empty((0, len(FEATURES)), dtype=np.float64)
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    height, width = gray.shape
    features = []
    for (x1, y1, x2, y2), score in zip(boxes, scores, strict=True):
        short = max(1., min(x2 - x1, y2 - y1))
        aspect = max(x2 - x1, y2 - y1, 1.) / short
        margin = max(3, min(12, int(short / 4)))
        outer = (slice(max(0, int(y1) - margin), min(height, int(y2) + margin + 1)),
                 slice(max(0, int(x1) - margin), min(width, int(x2) + margin + 1)))
        inner = (slice(max(0, min(height - 1, int(y1))), min(height, int(y2) + 1)),
                 slice(max(0, min(width - 1, int(x1))), min(width, int(x2) + 1)))
        u, v = gx[outer], gy[outer]
        energy = u ** 2 + v ** 2
        edge_mean = float(energy.mean())
        coherence = np.hypot(np.mean(u ** 2 - v ** 2), np.mean(2 * u * v)) / (edge_mean + 1e-6)
        center = float((gx[inner] ** 2 + gy[inner] ** 2).mean())
        probability = np.clip(score, .00001, .99999)
        features.append((np.log(probability / (1 - probability)), np.log1p(short), np.log(aspect),
                         coherence, np.log1p(edge_mean), np.log1p(center / (edge_mean + 1e-6)),
                         gray[outer].std()))
    return np.asarray(features, dtype=np.float64).reshape(-1, len(FEATURES))


def review_scores(features, calibration):
    if tuple(calibration["features"]) != FEATURES:
        raise ValueError("Box review feature order differs from its calibration")
    normalized = (features - calibration["mean"]) / calibration["scale"]
    logits = normalized @ calibration["weights"] + calibration["bias"]
    return 1 / (1 + np.exp(-np.clip(logits, -50, 50)))
