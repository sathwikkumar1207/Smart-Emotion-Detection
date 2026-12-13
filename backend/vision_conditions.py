from __future__ import annotations

import cv2
import numpy as np


def analyze_visual_conditions(bgr_image: np.ndarray) -> dict:
    """Analyze lighting, contrast, sharpness, backlighting, and color temperature."""
    if bgr_image is None or bgr_image.size == 0:
        return {
            "brightness": 0.0,
            "contrast": 0.0,
            "sharpness": 0.0,
            "lighting": "Unknown",
            "blur": "Unknown",
            "color_temperature": "Neutral",
            "backlit": False,
            "needs_enhancement": False,
            "quality_score": 0.0,
        }

    # Resize down for fast deterministic metrics
    h, w = bgr_image.shape[:2]
    scale = min(1.0, 480.0 / max(h, w))
    sample = (
        cv2.resize(bgr_image, (max(1, int(w * scale)), max(1, int(h * scale))))
        if scale < 1.0
        else bgr_image
    )

    lab = cv2.cvtColor(sample, cv2.COLOR_BGR2LAB)
    l_chan = lab[:, :, 0].astype(np.float32)
    brightness = float(np.mean(l_chan))
    contrast = float(np.std(l_chan))

    # Compare center region vs border region for strong backlighting detection
    sh, sw = l_chan.shape
    cy1, cy2 = int(sh * 0.25), int(sh * 0.75)
    cx1, cx2 = int(sw * 0.25), int(sw * 0.75)
    center_l = float(np.mean(l_chan[cy1:cy2, cx1:cx2]))
    border_mask = np.ones_like(l_chan, dtype=bool)
    border_mask[cy1:cy2, cx1:cx2] = False
    border_l = float(np.mean(l_chan[border_mask])) if np.any(border_mask) else center_l
    backlit = (border_l - center_l) > 45.0 and center_l < 110.0

    gray = cv2.cvtColor(sample, cv2.COLOR_BGR2GRAY)
    sharpness = float(cv2.Laplacian(gray, cv2.CV_64F).var())

    # Warm vs Cool color balance
    b_mean, g_mean, r_mean = [float(x) for x in cv2.mean(sample)[:3]]
    rb_diff = r_mean - b_mean
    if rb_diff > 18.0:
        color_temp = "Warm"
    elif rb_diff < -18.0:
        color_temp = "Cool"
    else:
        color_temp = "Neutral"

    if brightness < 62:
        lighting = "Low-Light / Dark"
    elif brightness < 95:
        lighting = "Dim / Subdued"
    elif brightness > 205:
        lighting = "Overexposed / Harsh"
    elif backlit:
        lighting = "High-Contrast / Backlit"
    elif contrast > 68:
        lighting = "Dramatic / High-Contrast"
    else:
        lighting = "Well-Lit / Balanced"

    if sharpness < 45:
        blur_label = "Motion-Blurred / Soft"
    elif sharpness < 120:
        blur_label = "Moderate Detail"
    else:
        blur_label = "Crisp / Sharp"

    needs_enhancement = brightness < 95 or brightness > 210 or contrast < 32 or backlit

    # Normalized quality score (0..1)
    bright_q = max(0.0, 1.0 - abs(brightness - 135.0) / 135.0)
    sharp_q = min(1.0, sharpness / 220.0)
    contrast_q = min(1.0, contrast / 55.0)
    quality_score = round(float(0.4 * bright_q + 0.35 * sharp_q + 0.25 * contrast_q), 3)

    return {
        "brightness": round(brightness, 1),
        "contrast": round(contrast, 1),
        "sharpness": round(sharpness, 1),
        "lighting": lighting,
        "blur": blur_label,
        "color_temperature": color_temp,
        "backlit": bool(backlit),
        "needs_enhancement": bool(needs_enhancement),
        "quality_score": quality_score,
    }


def enhance_for_conditions(bgr_image: np.ndarray, conditions: dict | None = None) -> np.ndarray:
    """Apply adaptive gamma + LAB CLAHE normalization to rescue dark, backlit, or low-contrast frames."""
    if conditions is None:
        conditions = analyze_visual_conditions(bgr_image)

    out = bgr_image.copy()
    brightness = conditions["brightness"]

    # Adaptive gamma boost for dark/dim scenes or tame overexposure
    if brightness < 105:
        gamma = np.clip(115.0 / max(brightness, 20.0), 1.15, 2.35)
        inv_gamma = 1.0 / gamma
        table = np.array([((i / 255.0) ** inv_gamma) * 255 for i in range(256)], dtype=np.uint8)
        out = cv2.LUT(out, table)
    elif brightness > 205:
        gamma = 0.72
        inv_gamma = 1.0 / gamma
        table = np.array([((i / 255.0) ** inv_gamma) * 255 for i in range(256)], dtype=np.uint8)
        out = cv2.LUT(out, table)

    # Local contrast restoration in LAB luminance channel
    lab = cv2.cvtColor(out, cv2.COLOR_BGR2LAB)
    l_chan, a_chan, b_chan = cv2.split(lab)
    clip = 3.0 if (conditions.get("backlit") or brightness < 85) else 2.0
    clahe = cv2.createCLAHE(clipLimit=clip, tileGridSize=(8, 8))
    l_eq = clahe.apply(l_chan)
    merged = cv2.merge((l_eq, a_chan, b_chan))
    out = cv2.cvtColor(merged, cv2.COLOR_LAB2BGR)

    # Mild unsharp mask if image is soft/blurry
    if conditions["sharpness"] < 65:
        gaussian = cv2.GaussianBlur(out, (0, 0), 1.6)
        out = cv2.addWeighted(out, 1.35, gaussian, -0.35, 0)

    return out


def enhance_face_crop(face_bgr: np.ndarray) -> np.ndarray:
    """Normalize local illumination inside an individual face crop before emotion inference."""
    if face_bgr is None or face_bgr.size == 0:
        return face_bgr
    lab = cv2.cvtColor(face_bgr, cv2.COLOR_BGR2LAB)
    l_chan, a_chan, b_chan = cv2.split(lab)
    mean_l = float(np.mean(l_chan))
    std_l = float(np.std(l_chan))
    if mean_l < 95 or mean_l > 195 or std_l < 32:
        if mean_l < 90:
            gamma = np.clip(110.0 / max(mean_l, 25.0), 1.1, 2.0)
            table = np.array([((i / 255.0) ** (1.0 / gamma)) * 255 for i in range(256)], dtype=np.uint8)
            face_bgr = cv2.LUT(face_bgr, table)
            lab = cv2.cvtColor(face_bgr, cv2.COLOR_BGR2LAB)
            l_chan, a_chan, b_chan = cv2.split(lab)
        clahe = cv2.createCLAHE(clipLimit=2.2, tileGridSize=(4, 4))
        l_chan = clahe.apply(l_chan)
        return cv2.cvtColor(cv2.merge((l_chan, a_chan, b_chan)), cv2.COLOR_LAB2BGR)
    return face_bgr
