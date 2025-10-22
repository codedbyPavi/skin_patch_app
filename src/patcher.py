import cv2
import numpy as np
from .mask_tools import feather, dilate
from .face_utils import build_face_masks

def detect_scar_mask(frame, face_mask, forbid_mask):
    """Find scar-like area via LAB 'a' channel anomaly."""
    lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)
    _, a, _ = cv2.split(lab)

    valid_skin = cv2.bitwise_and(face_mask, cv2.bitwise_not(forbid_mask))
    skin_vals = a[valid_skin > 128]
    if skin_vals.size < 50:
        return None

    mean_a = float(np.mean(skin_vals))
    std_a  = float(np.std(skin_vals)) + 1e-6

    z = np.abs(a.astype(np.float32) - mean_a) / std_a
    scar = np.zeros_like(valid_skin)
    scar[(z > 1.6) & (valid_skin > 128)] = 255

    scar = cv2.morphologyEx(scar, cv2.MORPH_OPEN, np.ones((5,5), np.uint8))
    scar = cv2.morphologyEx(scar, cv2.MORPH_CLOSE, np.ones((11,11), np.uint8))

    cnts, _ = cv2.findContours(scar, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cnts:
        return None
    biggest = max(cnts, key=cv2.contourArea)
    if cv2.contourArea(biggest) < 120:
        return None

    mask = np.zeros_like(scar)
    cv2.drawContours(mask, [biggest], -1, 255, -1)
    mask = feather(mask, 31)
    return mask

def inpaint_from_own_skin(frame, scar_mask, face_mask, forbid_mask):
    """Use OpenCV inpainting limited to scar area."""
    if scar_mask is None:
        return frame

    valid = cv2.bitwise_and(face_mask, cv2.bitwise_not(forbid_mask))
    scar = cv2.bitwise_and(scar_mask, valid)
    if np.count_nonzero(scar) == 0:
        return frame

    scar_hard = cv2.threshold(scar, 20, 255, cv2.THRESH_BINARY)[1]
    scar_hard = dilate(scar_hard, 5)

    return cv2.inpaint(frame, scar_hard, 7, cv2.INPAINT_TELEA)

def compute_patch(frame, face_landmarks):
    """Return patched frame or None if no scar found."""
    face_mask, forbid_mask = build_face_masks(frame, face_landmarks)
    scar_mask = detect_scar_mask(frame, face_mask, forbid_mask)
    if scar_mask is None:
        return None
    return inpaint_from_own_skin(frame, scar_mask, face_mask, forbid_mask)
