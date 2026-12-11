import cv2
import numpy as np

def _as_bgr(image):
    if image is None:
        raise ValueError("Image is empty.")
    if len(image.shape) == 2:
        return cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    if image.shape[2] == 4:
        return cv2.cvtColor(image, cv2.COLOR_BGRA2BGR)
    return image

def preprocess_image(image, size=(512, 512)):
    """Resize, extract green channel, and enhance local contrast."""
    image = _as_bgr(image)
    resized = cv2.resize(image, size, interpolation=cv2.INTER_AREA)
    green = resized[:, :, 1]
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    enhanced = clahe.apply(green)
    return enhanced

def detect_exudate_candidates(image):
    """
    A simple heuristic candidate mask based on bright yellow/white regions.
    This is NOT a clinically validated exudate segmentation algorithm.
    """
    image = _as_bgr(image)
    resized = cv2.resize(image, (512, 512), interpolation=cv2.INTER_AREA)
    hsv = cv2.cvtColor(resized, cv2.COLOR_BGR2HSV)
    # Bright, relatively low-saturation yellow/white retinal regions.
    bright = cv2.inRange(hsv, np.array([8, 0, 150]), np.array([45, 180, 255]))
    white = cv2.inRange(hsv, np.array([0, 0, 205]), np.array([179, 90, 255]))
    mask = cv2.bitwise_or(bright, white)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    return mask
