# Skin Patch App (single-patch, scar-aware)

**Gestures**
- **Open palm** → detect scar on face and patch it (single patch only).
- **Fist** → clear patch.
- **ESC** → quit.

**Notes**
- Runs on OpenCV + MediaPipe Hands/FaceMesh.
- Scar detection uses LAB-color anomaly inside the face (excluding eyes, lips, nose) and inpaints only that area using nearby skin.
- Tuning knobs:
  - `detect_scar_mask`: change the z-score threshold `z > 1.6` (raise to be stricter, lower to be more sensitive).
  - morphological kernel sizes if your scar is larger/smaller.
- Keep your face evenly lit for best results.
