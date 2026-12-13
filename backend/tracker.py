from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List
import math

from backend.config import EMOTION_LABELS


def _iou(box_a: List[int], box_b: List[int]) -> float:
    ax1, ay1, aw, ah = box_a
    bx1, by1, bw, bh = box_b
    ax2, ay2 = ax1 + aw, ay1 + ah
    bx2, by2 = bx1 + bw, by1 + bh

    ix1 = max(ax1, bx1)
    iy1 = max(ay1, by1)
    ix2 = min(ax2, bx2)
    iy2 = min(ay2, by2)

    iw = max(0, ix2 - ix1)
    ih = max(0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0:
        return 0.0
    union = aw * ah + bw * bh - inter
    return inter / max(union, 1e-6)


@dataclass
class TrackedPerson:
    person_id: str
    bbox: List[int]
    ema_scores: Dict[str, float] = field(default_factory=dict)
    dominant_emotion: str = "neutral"
    missed_frames: int = 0
    seen_frames: int = 1


class MultiPersonTracker:
    """Assigns stable Person #IDs and smooths emotion probability vectors across frames."""

    def __init__(self, ema_alpha: float = 0.48, max_missed: int = 12):
        self.ema_alpha = ema_alpha
        self.max_missed = max_missed
        self._next_num = 1
        self.tracks: Dict[str, TrackedPerson] = {}

    def update(self, detections: List[dict]) -> List[dict]:
        """Match current frame face detections to active tracks and return enriched detections."""
        if not detections:
            to_delete = []
            for pid, tr in self.tracks.items():
                tr.missed_frames += 1
                if tr.missed_frames > self.max_missed:
                    to_delete.append(pid)
            for pid in to_delete:
                del self.tracks[pid]
            return []

        unmatched_tracks = set(self.tracks.keys())
        assignments: Dict[int, str] = {}

        # Greedy IoU + normalized center distance matching
        pairs = []
        for det_idx, det in enumerate(detections):
            dbox = det["bbox"]
            dcx = dbox[0] + dbox[2] * 0.5
            dcy = dbox[1] + dbox[3] * 0.5
            diag = max(math.hypot(dbox[2], dbox[3]), 24.0)

            for pid, tr in self.tracks.items():
                tbox = tr.bbox
                iou = _iou(dbox, tbox)
                tcx = tbox[0] + tbox[2] * 0.5
                tcy = tbox[1] + tbox[3] * 0.5
                dist_norm = math.hypot(dcx - tcx, dcy - tcy) / diag
                if iou >= 0.22 or dist_norm <= 0.85:
                    score = iou * 2.0 + max(0.0, 1.0 - dist_norm)
                    pairs.append((score, det_idx, pid))

        pairs.sort(key=lambda x: x[0], reverse=True)
        used_dets = set()
        for _, det_idx, pid in pairs:
            if det_idx in used_dets or pid not in unmatched_tracks:
                continue
            assignments[det_idx] = pid
            used_dets.add(det_idx)
            unmatched_tracks.remove(pid)

        # Increment missed counter for unmatched tracks
        for pid in list(unmatched_tracks):
            self.tracks[pid].missed_frames += 1
            if self.tracks[pid].missed_frames > self.max_missed:
                del self.tracks[pid]

        enriched = []
        for det_idx, det in enumerate(detections):
            raw_scores = det["scores"]
            if det_idx in assignments:
                pid = assignments[det_idx]
                tr = self.tracks[pid]
                tr.bbox = det["bbox"]
                tr.missed_frames = 0
                tr.seen_frames += 1

                smoothed = {}
                for lbl in EMOTION_LABELS:
                    prev = tr.ema_scores.get(lbl, raw_scores.get(lbl, 0.0))
                    cur = raw_scores.get(lbl, 0.0)
                    smoothed[lbl] = round(self.ema_alpha * cur + (1.0 - self.ema_alpha) * prev, 4)

                # Renormalize smoothed vector so sum == 1.0
                total = sum(smoothed.values()) or 1.0
                smoothed = {k: round(v / total, 4) for k, v in smoothed.items()}
                tr.ema_scores = smoothed
                dom = max(smoothed.items(), key=lambda kv: kv[1])[0]
                tr.dominant_emotion = dom
            else:
                pid = f"Person #{self._next_num}"
                self._next_num += 1
                smoothed = {lbl: round(float(raw_scores.get(lbl, 0.0)), 4) for lbl in EMOTION_LABELS}
                dom = max(smoothed.items(), key=lambda kv: kv[1])[0]
                self.tracks[pid] = TrackedPerson(
                    person_id=pid,
                    bbox=det["bbox"],
                    ema_scores=smoothed,
                    dominant_emotion=dom,
                )

            sorted_scores = sorted(smoothed.items(), key=lambda kv: kv[1], reverse=True)
            top_emotion, top_conf = sorted_scores[0]
            sec_emotion, sec_conf = sorted_scores[1]

            item = dict(det)
            item["person_id"] = pid
            item["raw_scores"] = raw_scores
            item["scores"] = smoothed
            item["emotion"] = top_emotion
            item["confidence"] = round(float(top_conf), 4)
            item["secondary_emotion"] = sec_emotion
            item["secondary_confidence"] = round(float(sec_conf), 4)
            item["track_frames"] = self.tracks[pid].seen_frames
            enriched.append(item)

        return enriched
