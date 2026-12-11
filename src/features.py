import cv2
import numpy as np
from skimage.feature import graycomatrix, graycoprops
from .image_processing import preprocess_image, detect_exudate_candidates

def extract_features(image):
    gray = preprocess_image(image)
    # Quantize to 8 levels to keep GLCM compact.
    quantized = (gray // 32).astype(np.uint8)
    glcm = graycomatrix(
        quantized, distances=[1, 3], angles=[0, np.pi/4, np.pi/2, 3*np.pi/4],
        levels=8, symmetric=True, normed=True
    )
    result = {}
    for prop in ("contrast", "dissimilarity", "homogeneity", "energy", "correlation", "ASM"):
        values = graycoprops(glcm, prop)
        result[f"glcm_{prop}"] = float(values.mean())

    mask = detect_exudate_candidates(image)
    total = mask.size
    result["candidate_region_fraction"] = float(np.count_nonzero(mask) / total)
    result["green_mean"] = float(gray.mean())
    result["green_std"] = float(gray.std())
    return result

def feature_vector(image):
    return np.array(list(extract_features(image).values()), dtype=np.float32)
