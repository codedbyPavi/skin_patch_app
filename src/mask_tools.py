import cv2
import numpy as np

def polygon_mask(shape, points, fill=255):
    """Single-channel mask with polygon filled."""
    m = np.zeros(shape[:2], dtype=np.uint8)
    if points is None or len(points) < 3:
        return m
    cv2.fillPoly(m, [np.int32(points)], fill)
    return m

def feather(mask, k=11):
    if k % 2 == 0:
        k += 1
    return cv2.GaussianBlur(mask, (k, k), 0)

def safe_rect(x, y, w, h, W, H):
    """Clip rectangle to image bounds."""
    x = max(0, min(W - 1, x))
    y = max(0, min(H - 1, y))
    w = max(1, min(W - x, w))
    h = max(1, min(H - y, h))
    return x, y, w, h

def dilate(mask, k=7):
    return cv2.dilate(mask, np.ones((k, k), np.uint8))

def erode(mask, k=5):
    return cv2.erode(mask, np.ones((k, k), np.uint8))
