"""
Face Matcher
Compares a reference person image against detected person crops
using histogram + structural similarity — no external face recognition libs needed.
"""
import cv2
import numpy as np


def _preprocess(img: np.ndarray, size=(128, 256)) -> np.ndarray:
    """Resize and normalize a crop."""
    return cv2.resize(img, size, interpolation=cv2.INTER_AREA)


def _color_hist(img: np.ndarray) -> np.ndarray:
    """Compute normalized HSV color histogram."""
    hsv  = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    hist = cv2.calcHist([hsv], [0, 1], None, [36, 32], [0, 180, 0, 256])
    cv2.normalize(hist, hist)
    return hist.flatten()


def _edge_hist(img: np.ndarray) -> np.ndarray:
    """Compute edge/gradient histogram for structural similarity."""
    gray  = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(gray, 50, 150)
    hist, _ = np.histogram(edges.flatten(), bins=32, range=(0, 256))
    return hist.astype(float) / (hist.sum() + 1e-6)


def _upper_body_hist(img: np.ndarray) -> np.ndarray:
    """Focus on upper 60% of the crop (face + torso) for better matching."""
    h = img.shape[0]
    upper = img[:int(h * 0.6)]
    return _color_hist(_preprocess(upper, (128, 128)))


def similarity_score(ref: np.ndarray, crop: np.ndarray) -> float:
    """
    Compute similarity between reference image and a detected crop.
    Returns score 0.0–1.0 (higher = more similar).
    """
    ref_p  = _preprocess(ref)
    crop_p = _preprocess(crop)

    # Full body color histogram
    h1 = _color_hist(ref_p)
    h2 = _color_hist(crop_p)
    color_sim = float(cv2.compareHist(
        h1.reshape(-1, 1).astype(np.float32),
        h2.reshape(-1, 1).astype(np.float32),
        cv2.HISTCMP_CORREL
    ))

    # Upper body color (weighted more)
    u1 = _upper_body_hist(ref)
    u2 = _upper_body_hist(crop)
    upper_sim = float(cv2.compareHist(
        u1.reshape(-1, 1).astype(np.float32),
        u2.reshape(-1, 1).astype(np.float32),
        cv2.HISTCMP_CORREL
    ))

    # Edge structure
    e1 = _edge_hist(ref_p)
    e2 = _edge_hist(crop_p)
    edge_sim = float(np.dot(e1, e2) / (np.linalg.norm(e1) * np.linalg.norm(e2) + 1e-6))

    # Weighted combination
    score = 0.35 * color_sim + 0.45 * upper_sim + 0.20 * edge_sim
    return round(max(0.0, min(1.0, score)), 3)


def find_matches(ref: np.ndarray, crops: list[dict],
                 threshold: float = 0.55) -> list[dict]:
    """
    Compare reference image against all detected person crops.
    Returns crops sorted by similarity, with match flag.
    """
    results = []
    for c in crops:
        score = similarity_score(ref, c["crop"])
        results.append({
            **c,
            "similarity": score,
            "match":      score >= threshold,
        })
    return sorted(results, key=lambda x: -x["similarity"])
