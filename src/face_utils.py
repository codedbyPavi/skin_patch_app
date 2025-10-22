import cv2
import numpy as np
import mediapipe as mp
from .mask_tools import polygon_mask, feather

mp_hands = mp.solutions.hands
mp_face = mp.solutions.face_mesh

# landmark index groups
LIPS = [61,146,91,181,84,17,314,405,321,375,291,308,324,318,402,317,14,87,178,88,95,185]
LEFT_EYE_ARC = [33,7,163,144,145,153,154,155,133,173,157,158,159,160,161,246]
RIGHT_EYE_ARC = [263,249,390,373,374,380,381,382,362,398,384,385,386,387,388,466]
NOSE = [6,197,195,5,4,1,2,98,97,326,327,331,94]
FACE_OVAL = [10,338,297,332,284,251,389,356,454,323,361,288,397,365,379,378,
             400,377,152,148,176,149,150,136,172,58,132,93,234,127,162,21,
             54,103,67,109,10]

def _to_pixel_landmarks(landmarks, w, h):
    return [(int(lm.x * w), int(lm.y * h)) for lm in landmarks.landmark]

def build_face_masks(frame, face_landmarks):
    """Return (face_mask, forbid_mask)."""
    H, W = frame.shape[:2]
    pts = _to_pixel_landmarks(face_landmarks, W, H)

    face_poly = np.array([pts[i] for i in FACE_OVAL if i < len(pts)], np.int32)
    lips_poly = np.array([pts[i] for i in LIPS if i < len(pts)], np.int32)
    le_poly = np.array([pts[i] for i in LEFT_EYE_ARC if i < len(pts)], np.int32)
    re_poly = np.array([pts[i] for i in RIGHT_EYE_ARC if i < len(pts)], np.int32)
    nose_poly = np.array([pts[i] for i in NOSE if i < len(pts)], np.int32)

    face_mask = polygon_mask(frame.shape, face_poly, 255)
    face_mask = feather(face_mask, 31)

    forbid = np.zeros((H, W), np.uint8)
    for poly in [lips_poly, le_poly, re_poly]:
        if len(poly) >= 3:
            cv2.fillPoly(forbid, [poly], 255)
    if len(nose_poly) >= 3:
        nose_poly = cv2.convexHull(nose_poly)
        cv2.fillPoly(forbid, [nose_poly], 255)

    forbid = cv2.dilate(forbid, np.ones((11,11), np.uint8))
    forbid = feather(forbid, 21)

    return face_mask, forbid

def count_extended_fingers(hand_landmarks):
    """Heuristic to count extended fingers (for open palm/fist)."""
    tips = [4, 8, 12, 16, 20]
    pips = [3, 6, 10, 14, 18]
    count = 0
    for tip, pip in zip(tips, pips):
        if hand_landmarks.landmark[tip].y < hand_landmarks.landmark[pip].y:
            count += 1
    return count
