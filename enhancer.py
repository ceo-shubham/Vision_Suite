"""
Pixel Enhancement Module
- Blur detection (Laplacian variance)
- Deblur via Wiener-like sharpening
- Upscale via EDSR-style bicubic + unsharp mask
"""
import cv2
import numpy as np


def is_blurry(frame: np.ndarray, threshold: float = 80.0) -> tuple[bool, float]:
    """Return (is_blurry, blur_score). Lower score = more blurry."""
    gray  = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    score = cv2.Laplacian(gray, cv2.CV_64F).var()
    return score < threshold, round(score, 2)


def deblur(frame: np.ndarray) -> np.ndarray:
    """
    Sharpen a blurry frame using unsharp masking + bilateral smoothing.
    Works without any ML model — pure OpenCV.
    """
    # Step 1: reduce noise while preserving edges
    smooth = cv2.bilateralFilter(frame, d=9, sigmaColor=75, sigmaSpace=75)

    # Step 2: unsharp mask — amplify high-frequency detail
    blurred = cv2.GaussianBlur(smooth, (0, 0), sigmaX=3)
    sharp   = cv2.addWeighted(smooth, 1.6, blurred, -0.6, 0)

    # Step 3: CLAHE on luminance for local contrast
    lab  = cv2.cvtColor(sharp, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    l     = clahe.apply(l)
    sharp = cv2.cvtColor(cv2.merge([l, a, b]), cv2.COLOR_LAB2BGR)

    return sharp


def upscale(frame: np.ndarray, scale: float = 2.0) -> np.ndarray:
    """Upscale frame using Lanczos interpolation + unsharp mask."""
    h, w  = frame.shape[:2]
    large = cv2.resize(frame, (int(w * scale), int(h * scale)),
                       interpolation=cv2.INTER_LANCZOS4)
    # Sharpen after upscale
    kernel = np.array([[0, -0.5, 0],
                       [-0.5, 3, -0.5],
                       [0, -0.5, 0]])
    return cv2.filter2D(large, -1, kernel)


def enhance(frame: np.ndarray, force: bool = False) -> tuple[np.ndarray, dict]:
    """
    Full enhancement pipeline.
    Returns (enhanced_frame, info_dict).
    """
    blurry, score = is_blurry(frame)
    info = {"blur_score": score, "was_blurry": blurry, "enhanced": False}

    if blurry or force:
        frame = deblur(frame)
        info["enhanced"] = True

    return frame, info
