import cv2
import numpy as np
from skimage.feature import graycomatrix, graycoprops
from skimage.color import rgb2gray
from typing import Tuple, Optional


def compute_hsv_histogram(image_bgr: np.ndarray, h_bins: int = 18, s_bins: int = 8, v_bins: int = 8) -> np.ndarray:
    """
    Compute concatenated HSV histograms (H, S, V channels) normalized to sum=1.
    """
    hsv = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2HSV)
    h_channel, s_channel, v_channel = cv2.split(hsv)

    hist_h = cv2.calcHist([h_channel], [0], None, [h_bins], [0, 180])
    hist_s = cv2.calcHist([s_channel], [0], None, [s_bins], [0, 256])
    hist_v = cv2.calcHist([v_channel], [0], None, [v_bins], [0, 256])

    hist = np.concatenate([hist_h.flatten(), hist_s.flatten(), hist_v.flatten()]).astype(np.float32)
    hist_sum = hist.sum()
    if hist_sum > 0:
        hist /= hist_sum
    return hist


def compute_glcm_features(image_bgr: np.ndarray, distances: Tuple[int, ...] = (1, 2, 3), angles: Tuple[float, ...] = (0, np.pi/4, np.pi/2, 3*np.pi/4)) -> np.ndarray:
    """
    Compute GLCM texture features from a grayscale image. The image is quantized to 8-bit (256 levels).
    We average properties across distances and angles.
    """
    # Convert to gray in [0, 255]
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)

    # Optionally reduce levels to make GLCM more robust and smaller
    # Here we quantize to 8 levels (0..7)
    quant_levels = 8
    gray_quant = np.floor_divide(gray, 256 // quant_levels).astype(np.uint8)

    glcm = graycomatrix(gray_quant, distances=distances, angles=angles, levels=quant_levels, symmetric=True, normed=True)

    props = [
        'contrast', 'dissimilarity', 'homogeneity', 'energy', 'correlation', 'ASM'
    ]
    features = []
    for prop in props:
        vals = graycoprops(glcm, prop)
        # Average over distances x angles
        features.append(vals.mean())
    return np.array(features, dtype=np.float32)


def extract_features(image_bgr: np.ndarray) -> np.ndarray:
    """
    Extract combined HSV histogram + GLCM features as a single vector.
    """
    hsv_hist = compute_hsv_histogram(image_bgr)
    glcm_feat = compute_glcm_features(image_bgr)
    return np.concatenate([hsv_hist, glcm_feat]).astype(np.float32)


def read_image(path: str, resize_to: Optional[Tuple[int, int]] = (256, 256)) -> np.ndarray:
    img = cv2.imread(path)
    if img is None:
        raise FileNotFoundError(f"Cannot read image: {path}")
    if resize_to is not None:
        img = cv2.resize(img, resize_to, interpolation=cv2.INTER_AREA)
    return img