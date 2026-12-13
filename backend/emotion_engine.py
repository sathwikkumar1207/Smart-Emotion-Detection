from __future__ import annotations

import math
import os
import sys
from typing import Dict, List, Tuple
import cv2
import numpy as np
import torch
from PIL import Image

from backend.config import (
    EMOTION_LABELS,
    EMOTION_MODEL_ID,
    EMOTION_THEME,
    EMOTION_VA,
    HF_CACHE_DIR,
    YUNET_MODEL_PATH,
)
from transformers import AutoImageProcessor, AutoModelForImageClassification
from backend.vision_conditions import (
    analyze_visual_conditions,
    enhance_face_crop,
    enhance_for_conditions,
)


def _nms_boxes(boxes: List[dict], iou_thresh: float = 0.42) -> List[dict]:
    """Non-maximum suppression across multi-pass face detections."""
    if not boxes:
        return []
    boxes_sorted = sorted(boxes, key=lambda b: b["det_score"], reverse=True)
    kept: List[dict] = []

    for cand in boxes_sorted:
        cx, cy, cw, ch = cand["bbox"]
        cx2, cy2 = cx + cw, cy + ch
        overlap = False
        for k in kept:
            kx, ky, kw, kh = k["bbox"]
            kx2, ky2 = kx + kw, ky + kh
            ix1, iy1 = max(cx, kx), max(cy, ky)
            ix2, iy2 = min(cx2, kx2), min(cy2, ky2)
            iw, ih = max(0, ix2 - ix1), max(0, iy2 - iy1)
            inter = iw * ih
            if inter > 0:
                union = cw * ch + kw * kh - inter
                if inter / max(union, 1e-6) > iou_thresh:
                    overlap = True
                    break
        if not overlap:
            kept.append(cand)
    return kept


class EmotionEngine:
    """Multi-face, condition-adaptive facial emotion detection engine with landmark alignment & TTA."""

    def __init__(self):
        use_cuda = (
            torch.cuda.is_available()
            and os.environ.get("SPACES_ZERO_GPU", "").lower() != "true"
            and "spaces" not in sys.modules
            and os.environ.get("AURA_FORCE_CPU", "").lower() not in ("1", "true")
        )
        self.device = torch.device("cuda" if use_cuda else "cpu")
        try:
            self.processor = AutoImageProcessor.from_pretrained(
                EMOTION_MODEL_ID, cache_dir=str(HF_CACHE_DIR), local_files_only=True
            )
            self.model = AutoModelForImageClassification.from_pretrained(
                EMOTION_MODEL_ID, cache_dir=str(HF_CACHE_DIR), local_files_only=True
            ).to(self.device)
        except Exception:
            self.processor = AutoImageProcessor.from_pretrained(
                EMOTION_MODEL_ID, cache_dir=str(HF_CACHE_DIR)
            )
            self.model = AutoModelForImageClassification.from_pretrained(
                EMOTION_MODEL_ID, cache_dir=str(HF_CACHE_DIR)
            ).to(self.device)
        self.model.eval()

        # Map model id2label to normalized lowercase emotion keys
        self.id2label = {
            int(k): str(v).lower().strip() for k, v in self.model.config.id2label.items()
        }

        if not YUNET_MODEL_PATH.exists():
            raise FileNotFoundError(
                f"YuNet model missing at {YUNET_MODEL_PATH}. Run scripts/download_models.py first."
            )
        self.yunet = cv2.FaceDetectorYN.create(
            str(YUNET_MODEL_PATH),
            "",
            (320, 320),
            score_threshold=0.48,
            nms_threshold=0.35,
            top_k=500,
        )
        if hasattr(cv2, "CascadeClassifier") and hasattr(cv2, "data"):
            self.haar_frontal = cv2.CascadeClassifier(
                cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
            )
            self.haar_profile = cv2.CascadeClassifier(
                cv2.data.haarcascades + "haarcascade_profileface.xml"
            )
        else:
            self.haar_frontal = None
            self.haar_profile = None

    def _run_yunet(
        self, bgr_img: np.ndarray, score_thresh: float = 0.48, max_dim: float = 1280.0
    ) -> List[dict]:
        h, w = bgr_img.shape[:2]
        scale = min(1.0, max_dim / max(h, w))
        if scale < 1.0:
            det_img = cv2.resize(bgr_img, (int(w * scale), int(h * scale)))
        else:
            det_img = bgr_img

        dh, dw = det_img.shape[:2]
        self.yunet.setInputSize((dw, dh))
        self.yunet.setScoreThreshold(score_thresh)
        _, faces = self.yunet.detect(det_img)
        results: List[dict] = []
        if faces is None:
            return results

        inv = 1.0 / scale
        for row in faces:
            x, y, bw, bh = row[0] * inv, row[1] * inv, row[2] * inv, row[3] * inv
            x1 = max(0, int(round(x)))
            y1 = max(0, int(round(y)))
            x2 = min(w, int(round(x + bw)))
            y2 = min(h, int(round(y + bh)))
            cw, ch = x2 - x1, y2 - y1
            if cw < 18 or ch < 18:
                continue
            landmarks = {
                "right_eye": [round(float(row[4] * inv), 1), round(float(row[5] * inv), 1)],
                "left_eye": [round(float(row[6] * inv), 1), round(float(row[7] * inv), 1)],
                "nose": [round(float(row[8] * inv), 1), round(float(row[9] * inv), 1)],
                "mouth_right": [round(float(row[10] * inv), 1), round(float(row[11] * inv), 1)],
                "mouth_left": [round(float(row[12] * inv), 1), round(float(row[13] * inv), 1)],
            }
            results.append(
                {
                    "bbox": [x1, y1, cw, ch],
                    "det_score": float(row[14]),
                    "landmarks": landmarks,
                    "detector": "YuNet",
                }
            )
        return results

    def _run_haar_fallback(self, bgr_img: np.ndarray) -> List[dict]:
        gray = cv2.cvtColor(bgr_img, cv2.COLOR_BGR2GRAY)
        gray = cv2.equalizeHist(gray)
        results: List[dict] = []
        for clf, tag in ((self.haar_frontal, "Haar-Frontal"), (self.haar_profile, "Haar-Profile")):
            if clf is None or clf.empty():
                continue
            rects = clf.detectMultiScale(gray, scaleFactor=1.12, minNeighbors=5, minSize=(32, 32))
            for (x, y, w, h) in rects:
                results.append(
                    {
                        "bbox": [int(x), int(y), int(w), int(h)],
                        "det_score": 0.45,
                        "landmarks": None,
                        "detector": tag,
                    }
                )
        return results

    def detect_faces(
        self, bgr_img: np.ndarray, conditions: dict | None = None
    ) -> Tuple[List[dict], np.ndarray, bool]:
        """Detect faces robustly across lighting, blur, group shots, and off-angle conditions."""
        if conditions is None:
            conditions = analyze_visual_conditions(bgr_img)

        h, w = bgr_img.shape[:2]
        candidates = self._run_yunet(bgr_img, score_thresh=0.48)
        used_enhanced = False
        working_img = bgr_img

        # High-res multi-scale pass for wide group photos with smaller distant faces
        if max(h, w) > 1400 and len(candidates) <= 2:
            hi_res = self._run_yunet(bgr_img, score_thresh=0.46, max_dim=1920.0)
            candidates.extend(hi_res)

        # If lighting is challenging or no faces detected, run adaptive enhancement pass
        if conditions["needs_enhancement"] or len(candidates) == 0:
            enhanced = enhance_for_conditions(bgr_img, conditions)
            enh_faces = self._run_yunet(enhanced, score_thresh=0.42)
            if enh_faces:
                used_enhanced = True
                if conditions["needs_enhancement"]:
                    working_img = enhanced
                candidates.extend(enh_faces)

        # Final fallback for extreme angles/occlusions if still empty
        if len(candidates) == 0:
            source = enhance_for_conditions(bgr_img, conditions) if not used_enhanced else working_img
            candidates.extend(self._run_haar_fallback(source))
            if candidates:
                used_enhanced = True

        deduped = _nms_boxes(candidates, iou_thresh=0.40)
        deduped.sort(key=lambda f: (f["bbox"][0], f["bbox"][1]))
        return deduped, working_img, used_enhanced

    @staticmethod
    def _align_and_crop_face(
        bgr_img: np.ndarray,
        bbox: List[int],
        landmarks: dict | None = None,
        margin: float = 0.20,
    ) -> np.ndarray:
        """Crop face with optional eye-line roll alignment so tilted heads match ViT training geometry."""
        h, w = bgr_img.shape[:2]
        x, y, bw, bh = bbox
        pad_x = int(bw * margin)
        pad_y = int(bh * margin)
        x1 = max(0, x - pad_x)
        y1 = max(0, y - pad_y)
        x2 = min(w, x + bw + pad_x)
        y2 = min(h, y + bh + pad_y)

        if landmarks and landmarks.get("left_eye") and landmarks.get("right_eye"):
            re = landmarks["right_eye"]
            le = landmarks["left_eye"]
            dx = le[0] - re[0]
            dy = le[1] - re[1]
            eye_dist = math.hypot(dx, dy)
            if eye_dist > 6.0:
                angle_deg = math.degrees(math.atan2(dy, dx))
                # Only rotate if head roll is meaningful yet plausible (4..38 deg)
                if 4.0 < abs(angle_deg) <= 38.0:
                    # Take slightly larger ROI around face before rotating to avoid corner clipping
                    extra_x = int(bw * 0.35)
                    extra_y = int(bh * 0.35)
                    rx1 = max(0, x - extra_x)
                    ry1 = max(0, y - extra_y)
                    rx2 = min(w, x + bw + extra_x)
                    ry2 = min(h, y + bh + extra_y)
                    roi = bgr_img[ry1:ry2, rx1:rx2]
                    if roi.size > 0:
                        cx = 0.5 * (re[0] + le[0]) - rx1
                        cy = 0.5 * (re[1] + le[1]) - ry1
                        mat = cv2.getRotationMatrix2D((cx, cy), angle_deg, 1.0)
                        rotated = cv2.warpAffine(
                            roi,
                            mat,
                            (roi.shape[1], roi.shape[0]),
                            flags=cv2.INTER_LINEAR,
                            borderMode=cv2.BORDER_REFLECT_101,
                        )
                        # Crop aligned face inside ROI
                        ax1 = max(0, (x - pad_x) - rx1)
                        ay1 = max(0, (y - pad_y) - ry1)
                        ax2 = min(rotated.shape[1], (x + bw + pad_x) - rx1)
                        ay2 = min(rotated.shape[0], (y + bh + pad_y) - ry1)
                        if ax2 > ax1 + 12 and ay2 > ay1 + 12:
                            return enhance_face_crop(rotated[ay1:ay2, ax1:ax2])

        crop = bgr_img[y1:y2, x1:x2]
        return enhance_face_crop(crop)

    @staticmethod
    def _estimate_pose_tag(landmarks: dict | None, bbox: List[int]) -> str:
        if not landmarks:
            return "Angled / Partial"
        re = landmarks["right_eye"]
        le = landmarks["left_eye"]
        nose = landmarks["nose"]
        eye_dist = abs(le[0] - re[0])
        if eye_dist < 4:
            return "Profile"
        eye_mid_x = 0.5 * (le[0] + re[0])
        yaw_ratio = abs(nose[0] - eye_mid_x) / eye_dist
        angle_deg = abs(math.degrees(math.atan2(le[1] - re[1], max(1e-3, le[0] - re[0]))))
        if yaw_ratio > 0.35:
            return "Three-Quarter / Tilted"
        if angle_deg > 10.0:
            return f"Tilted ({int(round(angle_deg))}°)"
        return "Frontal"

    def _batch_predict_probs(self, bgr_crops: List[np.ndarray]) -> np.ndarray:
        if not bgr_crops:
            return np.empty((0, len(self.id2label)), dtype=np.float32)
        pil_crops = [Image.fromarray(cv2.cvtColor(c, cv2.COLOR_BGR2RGB)) for c in bgr_crops]
        inputs = self.processor(images=pil_crops, return_tensors="pt").to(self.device)
        logits = self.model(**inputs).logits
        return torch.softmax(logits, dim=-1).cpu().numpy()

    @torch.inference_mode()
    def classify_faces(
        self,
        bgr_img: np.ndarray,
        face_detections: List[dict],
        high_accuracy: bool = True,
    ) -> List[dict]:
        """
        Run batched ViT emotion classification on landmark-aligned face crops.
        With high_accuracy=True (or <=2 faces), applies horizontal-flip TTA and dual-scale
        tight-crop refinement for ambiguous expressions.
        """
        if not face_detections:
            return []

        std_crops: List[np.ndarray] = []
        crop_qualities: List[dict] = []
        for det in face_detections:
            crop = self._align_and_crop_face(
                bgr_img, det["bbox"], det.get("landmarks"), margin=0.20
            )
            std_crops.append(crop)
            gray_crop = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
            crop_qualities.append(
                {
                    "face_sharpness": round(float(cv2.Laplacian(gray_crop, cv2.CV_64F).var()), 1),
                    "face_brightness": round(float(np.mean(gray_crop)), 1),
                    "pose": self._estimate_pose_tag(det.get("landmarks"), det["bbox"]),
                }
            )

        use_tta = high_accuracy or len(face_detections) <= 2
        if use_tta:
            flipped_crops = [cv2.flip(c, 1) for c in std_crops]
            all_probs = self._batch_predict_probs(std_crops + flipped_crops)
            n = len(std_crops)
            probs = 0.5 * (all_probs[:n] + all_probs[n:])
        else:
            probs = self._batch_predict_probs(std_crops)

        # Dual-scale tight-crop refinement for subtle/ambiguous expressions in high-accuracy mode
        if high_accuracy:
            ambig_indices = [
                i for i in range(len(face_detections)) if float(np.max(probs[i])) < 0.72
            ]
            if ambig_indices:
                tight_crops = [
                    self._align_and_crop_face(
                        bgr_img,
                        face_detections[i]["bbox"],
                        face_detections[i].get("landmarks"),
                        margin=0.08,
                    )
                    for i in ambig_indices
                ]
                tight_probs = self._batch_predict_probs(tight_crops)
                for local_k, face_i in enumerate(ambig_indices):
                    probs[face_i] = 0.65 * probs[face_i] + 0.35 * tight_probs[local_k]

        enriched: List[dict] = []
        for idx, det in enumerate(face_detections):
            raw_probs = probs[idx]
            scores: Dict[str, float] = {lbl: 0.0 for lbl in EMOTION_LABELS}
            for cls_id, prob in enumerate(raw_probs):
                lbl = self.id2label.get(cls_id, "neutral")
                if lbl in scores:
                    scores[lbl] = round(float(prob), 4)

            total = sum(scores.values()) or 1.0
            scores = {k: round(v / total, 4) for k, v in scores.items()}
            ordered = sorted(scores.items(), key=lambda kv: kv[1], reverse=True)
            dom_emotion, dom_conf = ordered[0]
            sec_emotion, sec_conf = ordered[1]

            valence = sum(scores[e] * EMOTION_VA[e][0] for e in EMOTION_LABELS)
            arousal = sum(scores[e] * EMOTION_VA[e][1] for e in EMOTION_LABELS)
            expression_intensity = round(max(0.0, 1.0 - scores.get("neutral", 0.0)), 3)
            emotion_blend = (
                f"{dom_emotion.title()} + {sec_emotion.title()}"
                if sec_conf >= 0.20
                else dom_emotion.title()
            )

            item = dict(det)
            item.update(
                {
                    "person_id": f"Person #{idx + 1}",
                    "emotion": dom_emotion,
                    "confidence": round(float(dom_conf), 4),
                    "secondary_emotion": sec_emotion,
                    "secondary_confidence": round(float(sec_conf), 4),
                    "emotion_blend": emotion_blend,
                    "expression_intensity": expression_intensity,
                    "scores": scores,
                    "valence": round(float(valence), 3),
                    "arousal": round(float(arousal), 3),
                    "theme": EMOTION_THEME[dom_emotion],
                    **crop_qualities[idx],
                }
            )
            enriched.append(item)

        return enriched

    def analyze_frame(self, bgr_img: np.ndarray, high_accuracy: bool = True) -> dict:
        """Full single-frame analysis: visual conditions + adaptive face detection + emotion scores."""
        conditions = analyze_visual_conditions(bgr_img)
        raw_faces, working_img, enhanced_used = self.detect_faces(bgr_img, conditions)
        faces = self.classify_faces(working_img, raw_faces, high_accuracy=high_accuracy)

        scene = summarize_scene_emotions(faces)
        return {
            "faces": faces,
            "face_count": len(faces),
            "scene": scene,
            "conditions": {**conditions, "enhancement_applied": enhanced_used},
        }


def summarize_scene_emotions(faces: List[dict]) -> dict:
    """Aggregate emotion probabilities across all people in the frame."""
    if not faces:
        empty_scores = {lbl: 0.0 for lbl in EMOTION_LABELS}
        return {
            "dominant_emotion": "neutral",
            "confidence": 0.0,
            "scores": empty_scores,
            "valence": 0.0,
            "arousal": 0.0,
            "mood_label": "No Faces Detected",
            "theme": EMOTION_THEME["neutral"],
        }

    weights = []
    for f in faces:
        bw, bh = f["bbox"][2], f["bbox"][3]
        area_w = max(1.0, (bw * bh) ** 0.5)
        weights.append(area_w * max(0.3, f.get("det_score", 0.7)))
    w_sum = sum(weights) or 1.0

    agg_scores = {lbl: 0.0 for lbl in EMOTION_LABELS}
    for f, w in zip(faces, weights):
        for lbl in EMOTION_LABELS:
            agg_scores[lbl] += f["scores"].get(lbl, 0.0) * (w / w_sum)

    agg_scores = {k: round(v, 4) for k, v in agg_scores.items()}
    ordered = sorted(agg_scores.items(), key=lambda kv: kv[1], reverse=True)
    dom, conf = ordered[0]
    valence = sum(agg_scores[e] * EMOTION_VA[e][0] for e in EMOTION_LABELS)
    arousal = sum(agg_scores[e] * EMOTION_VA[e][1] for e in EMOTION_LABELS)

    return {
        "dominant_emotion": dom,
        "confidence": round(float(conf), 4),
        "scores": agg_scores,
        "valence": round(float(valence), 3),
        "arousal": round(float(arousal), 3),
        "mood_label": EMOTION_THEME[dom]["mood"],
        "theme": EMOTION_THEME[dom],
    }
