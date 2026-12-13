from __future__ import annotations

import math
from pathlib import Path
from typing import Callable, Dict, List, Optional
import cv2
import numpy as np

from backend.config import EMOTION_LABELS, EMOTION_THEME
from backend.context_engine import ContextEngine
from backend.emotion_engine import EmotionEngine, summarize_scene_emotions
from backend.tracker import MultiPersonTracker


def _fmt_time(seconds: float) -> str:
    mins = int(seconds // 60)
    secs = seconds % 60.0
    return f"{mins:02d}:{secs:05.2f}"


def _hex_to_bgr(hex_color: str) -> tuple[int, int, int]:
    h = hex_color.lstrip("#")
    r, g, b = int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)
    return (b, g, r)


def annotate_frame(
    bgr_img: np.ndarray,
    faces: List[dict],
    banner_text: Optional[str] = None,
) -> np.ndarray:
    """Draw sleek bounding boxes, person IDs, emotion scores, and optional change banner."""
    canvas = bgr_img.copy()
    h, w = canvas.shape[:2]
    thickness = max(2, int(round(min(h, w) / 360)))

    for f in faces:
        x, y, bw, bh = f["bbox"]
        emo = f["emotion"]
        conf = int(round(f["confidence"] * 100))
        color = _hex_to_bgr(EMOTION_THEME.get(emo, EMOTION_THEME["neutral"])["color"])

        # Corner-accented bounding box
        cv2.rectangle(canvas, (x, y), (x + bw, y + bh), color, thickness)
        corner = max(10, int(min(bw, bh) * 0.22))
        t2 = thickness + 2
        for (px, py, dx, dy) in (
            (x, y, 1, 1),
            (x + bw, y, -1, 1),
            (x, y + bh, 1, -1),
            (x + bw, y + bh, -1, -1),
        ):
            cv2.line(canvas, (px, py), (px + dx * corner, py), color, t2)
            cv2.line(canvas, (px, py), (px, py + dy * corner), color, t2)

        label = f"{f['person_id']} | {emo.upper()} {conf}%"
        font_scale = max(0.45, min(0.75, w / 1400.0))
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, font_scale, 2)
        ty = max(th + 10, y)
        cv2.rectangle(canvas, (x, ty - th - 10), (x + tw + 12, ty), color, -1)
        cv2.putText(
            canvas,
            label,
            (x + 6, ty - 6),
            cv2.FONT_HERSHEY_SIMPLEX,
            font_scale,
            (15, 15, 20),
            2,
            cv2.LINE_AA,
        )

    if banner_text:
        cv2.rectangle(canvas, (0, 0), (w, 34), (16, 18, 28), -1)
        cv2.putText(
            canvas,
            banner_text[:110],
            (12, 23),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (240, 244, 255),
            1,
            cv2.LINE_AA,
        )
    return canvas


def analyze_video_emotion_changes(
    video_path: Path,
    frames_output_dir: Optional[Path],
    frames_url_prefix: str,
    emotion_engine: EmotionEngine,
    context_engine: ContextEngine,
    sample_fps: float = 3.0,
    sensitivity: str = "balanced",
    enable_deep_context: bool = False,
    progress_cb: Optional[Callable[[float, str], None]] = None,
    frame_store: Optional[Dict[str, bytes]] = None,
    cancel_check: Optional[Callable[[], bool]] = None,
) -> dict:
    """
    Process a video, track multiple people, understand environment/context,
    and return an annotated keyframe at EVERY point where emotion changes.
    When frame_store is provided, annotated keyframes are stored strictly in RAM.
    """
    if frame_store is None and frames_output_dir is not None:
        frames_output_dir.mkdir(parents=True, exist_ok=True)
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise ValueError(f"Could not open video file: {video_path}")

    native_fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    duration_sec = (total_frames / native_fps) if native_fps > 0 else 0.0

    # Adaptive sampling: keep total analyzed frames fast while preserving resolution on transitions
    eff_sample_fps = max(1.0, min(sample_fps, native_fps))
    if duration_sec > 90:
        eff_sample_fps = min(eff_sample_fps, 2.0)
    frame_step = max(1, int(round(native_fps / eff_sample_fps)))

    # Sensitivity tuning
    # strict -> fewer noise transitions; sensitive -> catches micro-shifts
    if sensitivity == "high":
        min_margin = 0.04
        confirm_samples = 1
        ema_alpha = 0.62
    elif sensitivity == "low":
        min_margin = 0.14
        confirm_samples = 2
        ema_alpha = 0.38
    else:  # balanced
        min_margin = 0.08
        confirm_samples = 2
        ema_alpha = 0.50

    tracker = MultiPersonTracker(ema_alpha=ema_alpha, max_missed=max(6, int(eff_sample_fps * 3)))

    # Per-person committed emotion state for hysteresis-based transition detection
    committed_person_emo: Dict[str, str] = {}
    pending_shift: Dict[str, tuple[str, int]] = {}
    last_scene_emo: Optional[str] = None
    last_cached_objects: List[dict] = []

    transitions: List[dict] = []
    timeline: List[dict] = []
    person_profiles: Dict[str, dict] = {}

    frame_idx = 0
    sampled_idx = 0
    context_every_n = max(1, int(round(eff_sample_fps * 1.5)))

    try:
        while True:
            if cancel_check and cancel_check():
                break
            ret, frame = cap.read()
            if not ret:
                break

            if frame_idx % frame_step != 0:
                frame_idx += 1
                continue

            ts_sec = frame_idx / native_fps if native_fps > 0 else 0.0
            analysis = emotion_engine.analyze_frame(frame, high_accuracy=True)
            tracked_faces = tracker.update(analysis["faces"])
            scene = summarize_scene_emotions(tracked_faces)
            conditions = analysis["conditions"]

            # Run YOLO object context periodically or when transitions occur
            if sampled_idx % context_every_n == 0:
                last_cached_objects = context_engine.detect_objects(frame)

            # Update per-person profiles
            for f in tracked_faces:
                pid = f["person_id"]
                prof = person_profiles.setdefault(
                    pid,
                    {
                        "person_id": pid,
                        "appearances": 0,
                        "emotion_counts": {lbl: 0 for lbl in EMOTION_LABELS},
                        "first_seen_sec": round(ts_sec, 2),
                        "last_seen_sec": round(ts_sec, 2),
                    },
                )
                prof["appearances"] += 1
                prof["last_seen_sec"] = round(ts_sec, 2)
                prof["emotion_counts"][f["emotion"]] += 1

            # Record timeline point
            timeline.append(
                {
                    "timestamp_sec": round(ts_sec, 2),
                    "timestamp_formatted": _fmt_time(ts_sec),
                    "frame_number": frame_idx,
                    "face_count": len(tracked_faces),
                    "scene_emotion": scene["dominant_emotion"],
                    "scene_confidence": scene["confidence"],
                    "valence": scene["valence"],
                    "arousal": scene["arousal"],
                    "scores": scene["scores"],
                    "people": [
                        {
                            "person_id": f["person_id"],
                            "emotion": f["emotion"],
                            "confidence": f["confidence"],
                        }
                        for f in tracked_faces
                    ],
                }
            )

            # Detect emotion changes per tracked person AND overall scene
            change_events: List[dict] = []
            for f in tracked_faces:
                pid = f["person_id"]
                cur_emo = f["emotion"]
                cur_conf = f["confidence"]
                prev_emo = committed_person_emo.get(pid)

                if prev_emo is None:
                    committed_person_emo[pid] = cur_emo
                    change_events.append(
                        {
                            "kind": "person_entered",
                            "person_id": pid,
                            "from_emotion": None,
                            "to_emotion": cur_emo,
                            "confidence": cur_conf,
                            "reason": f"{pid} detected with {cur_emo.upper()} ({int(cur_conf * 100)}%)",
                        }
                    )
                elif cur_emo != prev_emo:
                    prev_score_now = f["scores"].get(prev_emo, 0.0)
                    margin = cur_conf - prev_score_now
                    cand, count = pending_shift.get(pid, (cur_emo, 0))
                    count = count + 1 if cand == cur_emo else 1
                    pending_shift[pid] = (cur_emo, count)

                    # Commit if confirmed across samples, OR strong decisive jump
                    if (count >= confirm_samples and margin >= min_margin) or (
                        margin >= max(0.28, min_margin * 2.5) and cur_conf >= 0.58
                    ):
                        committed_person_emo[pid] = cur_emo
                        pending_shift.pop(pid, None)
                        change_events.append(
                            {
                                "kind": "emotion_shift",
                                "person_id": pid,
                                "from_emotion": prev_emo,
                                "to_emotion": cur_emo,
                                "confidence": cur_conf,
                                "reason": (
                                    f"{pid} shifted {prev_emo.upper()} -> {cur_emo.upper()} "
                                    f"({int(cur_conf * 100)}%)"
                                ),
                            }
                        )
                else:
                    pending_shift.pop(pid, None)

            # Also check scene-level dominant emotion shift if not already captured
            scene_dom = scene["dominant_emotion"]
            if tracked_faces and last_scene_emo is not None and scene_dom != last_scene_emo and not change_events:
                change_events.append(
                    {
                        "kind": "scene_shift",
                        "person_id": "Scene",
                        "from_emotion": last_scene_emo,
                        "to_emotion": scene_dom,
                        "confidence": scene["confidence"],
                        "reason": f"Overall scene mood shifted {last_scene_emo.upper()} -> {scene_dom.upper()}",
                    }
                )
            if tracked_faces:
                last_scene_emo = scene_dom

            if change_events:
                # Refresh object context on transition frames for accuracy
                objs = context_engine.detect_objects(frame)
                last_cached_objects = objs
                local_ctx = context_engine.analyze_local_context(frame, tracked_faces, conditions, objs)

                if enable_deep_context and len(transitions) < 8:
                    deep = context_engine.analyze_deep_vlm(frame, tracked_faces, local_ctx)
                    if deep:
                        local_ctx["deep_context"] = deep

                primary_ev = change_events[0]
                banner = f"t={_fmt_time(ts_sec)} | {primary_ev['reason']}"
                annotated = annotate_frame(frame, tracked_faces, banner_text=banner)

                # Resize saved keyframe nicely (max width 960) so browser loads fast
                ah, aw = annotated.shape[:2]
                if aw > 960:
                    annotated = cv2.resize(annotated, (960, int(ah * (960.0 / aw))))

                fname = f"change_{len(transitions) + 1:03d}_f{frame_idx}.jpg"
                if frame_store is not None:
                    ok, encoded = cv2.imencode(".jpg", annotated, [int(cv2.IMWRITE_JPEG_QUALITY), 86])
                    if ok:
                        frame_store[fname] = encoded.tobytes()
                elif frames_output_dir is not None:
                    fpath = frames_output_dir / fname
                    cv2.imwrite(str(fpath), annotated, [int(cv2.IMWRITE_JPEG_QUALITY), 86])

                transitions.append(
                    {
                        "index": len(transitions) + 1,
                        "frame_number": frame_idx,
                        "timestamp_sec": round(ts_sec, 2),
                        "timestamp_formatted": _fmt_time(ts_sec),
                        "image_url": f"{frames_url_prefix}/{fname}",
                        "events": change_events,
                        "primary_reason": primary_ev["reason"],
                        "person_id": primary_ev["person_id"],
                        "from_emotion": primary_ev["from_emotion"],
                        "to_emotion": primary_ev["to_emotion"],
                        "confidence": primary_ev["confidence"],
                        "scene": scene,
                        "faces": tracked_faces,
                        "conditions": conditions,
                        "context": local_ctx,
                    }
                )

            sampled_idx += 1
            if progress_cb and total_frames > 0:
                pct = min(0.98, frame_idx / total_frames)
                progress_cb(pct, f"Analyzed {frame_idx}/{total_frames} frames ({len(transitions)} changes)")

            frame_idx += 1
    finally:
        cap.release()

    # Summarize person profiles
    people_summary = []
    for pid, prof in person_profiles.items():
        top_emo = max(prof["emotion_counts"].items(), key=lambda kv: kv[1])[0]
        total_app = max(1, prof["appearances"])
        dist = {k: round(v / total_app, 3) for k, v in prof["emotion_counts"].items()}
        people_summary.append(
            {
                "person_id": pid,
                "dominant_emotion": top_emo,
                "appearances": prof["appearances"],
                "first_seen_sec": prof["first_seen_sec"],
                "last_seen_sec": prof["last_seen_sec"],
                "emotion_distribution": dist,
            }
        )

    # Overall video dominant emotion
    if timeline:
        emo_tallies = {lbl: 0.0 for lbl in EMOTION_LABELS}
        valid_pts = [pt for pt in timeline if pt["face_count"] > 0]
        for pt in valid_pts:
            for lbl in EMOTION_LABELS:
                emo_tallies[lbl] += pt["scores"].get(lbl, 0.0)
        denom = max(1, len(valid_pts))
        avg_scores = {k: round(v / denom, 4) for k, v in emo_tallies.items()}
        overall_dom = max(avg_scores.items(), key=lambda kv: kv[1])[0] if valid_pts else "neutral"
    else:
        avg_scores = {lbl: 0.0 for lbl in EMOTION_LABELS}
        overall_dom = "neutral"

    if progress_cb:
        progress_cb(1.0, "Video analysis complete")

    return {
        "video_metadata": {
            "duration_sec": round(duration_sec, 2),
            "duration_formatted": _fmt_time(duration_sec),
            "native_fps": round(native_fps, 2),
            "sampled_fps": round(eff_sample_fps, 2),
            "total_frames": total_frames,
            "sampled_frames": len(timeline),
        },
        "overall_emotion": overall_dom,
        "overall_scores": avg_scores,
        "overall_theme": EMOTION_THEME[overall_dom],
        "transition_count": len(transitions),
        "transitions": transitions,
        "timeline": timeline,
        "people_summary": people_summary,
    }
