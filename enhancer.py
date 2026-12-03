"""
Pixel Enhancement Module
- Fast blur detection (Laplacian variance)
- Deblur via bilateral smoothing + unsharp mask + CLAHE (or fast mode for batch)
- Upscale via Lanczos interpolation + sharpen
"""
import cv2
import numpy as np


def is_blurry(frame: np.ndarray, threshold: float = 80.0) -> tuple[bool, float]:
    """Return (is_blurry, blur_score). Lower score = more blurry."""
    h, w = frame.shape[:2]
    sample = frame
    if max(h, w) > 1024:
        scale = 1024.0 / max(h, w)
        sample = cv2.resize(frame, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
    gray  = cv2.cvtColor(sample, cv2.COLOR_BGR2GRAY)
    score = cv2.Laplacian(gray, cv2.CV_64F).var()
    return score < threshold, round(float(score), 2)


def deblur(frame: np.ndarray, fast: bool = False) -> np.ndarray:
    """
    Sharpen a blurry frame using unsharp masking + CLAHE.
    fast=True skips expensive bilateral filtering for large batch event albums.
    """
    if fast:
        blurred = cv2.GaussianBlur(frame, (0, 0), sigmaX=2.0)
        sharp   = cv2.addWeighted(frame, 1.45, blurred, -0.45, 0)
        return sharp

    smooth  = cv2.bilateralFilter(frame, d=9, sigmaColor=75, sigmaSpace=75)
    blurred = cv2.GaussianBlur(smooth, (0, 0), sigmaX=3)
    sharp   = cv2.addWeighted(smooth, 1.6, blurred, -0.6, 0)

    lab     = cv2.cvtColor(sharp, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    clahe   = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    l       = clahe.apply(l)
    return cv2.cvtColor(cv2.merge([l, a, b]), cv2.COLOR_LAB2BGR)


def upscale(frame: np.ndarray, scale: float = 2.0) -> np.ndarray:
    """Upscale frame using Lanczos interpolation + sharpen."""
    h, w  = frame.shape[:2]
    large = cv2.resize(frame, (int(w * scale), int(h * scale)),
                       interpolation=cv2.INTER_LANCZOS4)
    kernel = np.array([[0, -0.5, 0],
                       [-0.5, 3, -0.5],
                       [0, -0.5, 0]])
    return cv2.filter2D(large, -1, kernel)


def enhance(frame: np.ndarray, force: bool = False, fast: bool = False) -> tuple[np.ndarray, dict]:
    """
    Full enhancement pipeline.
    Returns (enhanced_frame, info_dict).
    """
    blurry, score = is_blurry(frame)
    info = {"blur_score": score, "was_blurry": blurry, "enhanced": False}

    if blurry or force:
        frame = deblur(frame, fast=fast)
        info["enhanced"] = True

    return frame, info
