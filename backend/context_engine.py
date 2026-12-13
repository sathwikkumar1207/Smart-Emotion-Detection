from __future__ import annotations

import io
import json
import os
import sys
from collections import Counter
from typing import Dict, List, Optional
import cv2
import numpy as np
import torch
from PIL import Image
from ultralytics import YOLO

from backend.config import YOLO_MODEL_PATH

# Object-to-setting / activity heuristics for instant local context understanding
WORKSPACE_OBJS = {"laptop", "keyboard", "mouse", "monitor", "tv", "book", "desk", "cell phone"}
LIVING_OBJS = {"couch", "bed", "chair", "potted plant", "clock", "vase", "remote"}
DINING_OBJS = {"dining table", "cup", "wine glass", "bottle", "bowl", "fork", "knife", "spoon", "cake", "pizza"}
OUTDOOR_OBJS = {"car", "truck", "bus", "bicycle", "motorcycle", "traffic light", "bench", "backpack", "umbrella", "dog", "bird"}


class ContextEngine:
    """Understands scene environment, objects, social arrangement, lighting, and optional deep VLM context."""

    def __init__(self):
        use_cuda = (
            torch.cuda.is_available()
            and os.environ.get("SPACES_ZERO_GPU", "").lower() != "true"
            and "spaces" not in sys.modules
            and os.environ.get("AURA_FORCE_CPU", "").lower() not in ("1", "true")
        )
        self.device = "cuda" if use_cuda else "cpu"
        self.yolo = YOLO(str(YOLO_MODEL_PATH)) if YOLO_MODEL_PATH.exists() else None
        self._gemini_client = None
        api_key = os.environ.get("GEMINI_API_KEY", "").strip()
        if api_key:
            try:
                import warnings
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", FutureWarning)
                    import google.generativeai as genai
                genai.configure(api_key=api_key)
                self._gemini_client = genai.GenerativeModel("gemini-2.5-flash")
            except Exception:
                self._gemini_client = None

    def detect_objects(self, bgr_img: np.ndarray, conf: float = 0.30) -> List[dict]:
        if self.yolo is None or bgr_img is None or bgr_img.size == 0:
            return []
        preds = self.yolo.predict(bgr_img, conf=conf, imgsz=512, verbose=False, device=self.device)
        if not preds:
            return []
        res = preds[0]
        names = res.names or {}
        items: List[dict] = []
        if res.boxes is not None:
            for box in res.boxes:
                cls_id = int(box.cls[0].item())
                label = str(names.get(cls_id, cls_id))
                score = round(float(box.conf[0].item()), 3)
                x1, y1, x2, y2 = [int(round(v)) for v in box.xyxy[0].tolist()]
                items.append(
                    {
                        "label": label,
                        "confidence": score,
                        "bbox": [x1, y1, max(1, x2 - x1), max(1, y2 - y1)],
                    }
                )
        return items

    def analyze_local_context(
        self,
        bgr_img: np.ndarray,
        faces: List[dict],
        conditions: dict,
        objects: Optional[List[dict]] = None,
    ) -> dict:
        """Synthesize environment, setting, social group dynamics, and contextual explanation."""
        if objects is None:
            objects = self.detect_objects(bgr_img)

        obj_counts = Counter(o["label"] for o in objects)
        detected_labels = set(obj_counts.keys())
        person_yolo_count = obj_counts.get("person", 0)
        people_count = max(len(faces), person_yolo_count)

        # Setting inference
        scores_by_setting = {
            "Workspace / Desk": len(detected_labels & WORKSPACE_OBJS) * 2,
            "Dining / Social Gathering": len(detected_labels & DINING_OBJS) * 2,
            "Indoor Living Space": len(detected_labels & LIVING_OBJS) * 1.5,
            "Outdoor / Transit": len(detected_labels & OUTDOOR_OBJS) * 2,
        }
        best_setting, best_score = max(scores_by_setting.items(), key=lambda kv: kv[1])
        if best_score == 0:
            if people_count >= 3:
                setting = "Group / Social Scene"
            elif faces and max(f["bbox"][2] * f["bbox"][3] for f in faces) > (
                bgr_img.shape[0] * bgr_img.shape[1] * 0.14
            ):
                setting = "Close-Up / Studio Portrait"
            else:
                setting = "Indoor / General Environment"
        else:
            setting = best_setting

        # Activity cues
        cues: List[str] = []
        if "laptop" in detected_labels or "keyboard" in detected_labels:
            cues.append("Working on computer / screen focus")
        if "cell phone" in detected_labels:
            cues.append("Mobile device interaction")
        if "book" in detected_labels:
            cues.append("Reading or studying")
        if detected_labels & {"cup", "wine glass", "bottle", "dining table", "pizza", "cake"}:
            cues.append("Dining or beverage break")
        if "dog" in detected_labels or "cat" in detected_labels:
            cues.append("Companion pet present")
        if people_count >= 3:
            cues.append(f"Group interaction ({people_count} people)")
        elif people_count == 2:
            cues.append("Pair / conversational dyad")
        elif people_count == 1:
            cues.append("Solo subject")

        # Group emotional alignment if multi-person
        social_dynamic = "Solo subject"
        if len(faces) == 2:
            e1, e2 = faces[0]["emotion"], faces[1]["emotion"]
            if e1 == e2:
                social_dynamic = f"Shared {e1} alignment between both people"
            else:
                social_dynamic = f"Contrasting expressions ({faces[0]['person_id']}: {e1} vs {faces[1]['person_id']}: {e2})"
        elif len(faces) >= 3:
            emo_tally = Counter(f["emotion"] for f in faces)
            top_group_emo, top_n = emo_tally.most_common(1)[0]
            social_dynamic = (
                f"{top_n}/{len(faces)} people show {top_group_emo}; "
                f"group diversity: {', '.join(f'{k} ({v})' for k, v in emo_tally.most_common(3))}"
            )
        elif len(faces) == 0:
            social_dynamic = "No clear faces visible in frame"

        # Lighting & atmosphere description
        atmosphere = f"{conditions['lighting']} ({conditions['color_temperature']} tone, {conditions['blur']})"

        # Contextual summary
        top_objs = [f"{k}×{v}" if v > 1 else k for k, v in obj_counts.most_common(5) if k != "person"]
        obj_phrase = f" with {', '.join(top_objs)}" if top_objs else ""
        if faces:
            dom_list = ", ".join(
                f"{f['person_id']}: {f['emotion']} ({int(f['confidence'] * 100)}%)" for f in faces[:4]
            )
            summary = (
                f"{setting}{obj_phrase} under {conditions['lighting'].lower()} lighting. "
                f"Detected {len(faces)} face(s) — {dom_list}. {social_dynamic}."
            )
        else:
            summary = (
                f"{setting}{obj_phrase} under {conditions['lighting'].lower()} lighting. "
                f"No facial expressions clearly visible ({conditions['blur'].lower()})."
            )

        return {
            "setting": setting,
            "atmosphere": atmosphere,
            "social_dynamic": social_dynamic,
            "activity_cues": cues,
            "objects": [{"label": k, "count": v} for k, v in obj_counts.most_common(8)],
            "object_boxes": objects[:15],
            "people_estimated": people_count,
            "summary": summary,
            "deep_context": None,
        }

    def analyze_deep_vlm(self, bgr_img: np.ndarray, faces: List[dict], local_ctx: dict) -> Optional[dict]:
        """Optional Gemini multimodal scene, context & environmental reasoning (failsafe)."""
        if self._gemini_client is None or bgr_img is None:
            return None
        try:
            h, w = bgr_img.shape[:2]
            scale = min(1.0, 768.0 / max(h, w))
            resized = (
                cv2.resize(bgr_img, (int(w * scale), int(h * scale)))
                if scale < 1.0
                else bgr_img
            )
            rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
            pil_img = Image.fromarray(rgb)

            face_brief = [
                {
                    "id": f["person_id"],
                    "emotion": f["emotion"],
                    "confidence": f["confidence"],
                    "pose": f.get("pose"),
                }
                for f in faces[:6]
            ]
            prompt = (
                "Analyze the environment, social context, lighting conditions, and likely emotional triggers in this image. "
                f"Detected faces & scores: {json.dumps(face_brief)}. "
                f"Local telemetry: setting={local_ctx['setting']}, objects={local_ctx['objects']}. "
                "Respond ONLY with valid JSON containing keys: "
                '"environment" (short phrase describing place/setting), '
                '"lighting_and_conditions" (short description of lighting/camera conditions), '
                '"context_explanation" (2 concise sentences explaining what is happening and why the people feel that way), '
                '"interpersonal_vibe" (short phrase for group/subject energy).'
            )
            response = self._gemini_client.generate_content(
                [prompt, pil_img],
                generation_config={"response_mime_type": "application/json", "temperature": 0.25},
                request_options={"timeout": 8},
            )
            text = (response.text or "").strip()
            if text.startswith("```"):
                text = text.strip("`").lstrip("json").strip()
            parsed = json.loads(text)
            if isinstance(parsed, dict) and "context_explanation" in parsed:
                return parsed
        except Exception:
            return None
        return None
