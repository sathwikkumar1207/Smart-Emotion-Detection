import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import cv2
import numpy as np
from fastapi.testclient import TestClient

import backend  # noqa: F401 - ensures USE_TF=0 before transformers
from backend.app import app
from backend.config import ROOT_DIR, OUTPUTS_DIR


def _make_dark_variant(bgr_img: np.ndarray, factor: float = 0.22) -> np.ndarray:
    """Simulate harsh low-light conditions."""
    return np.clip(bgr_img.astype(np.float32) * factor, 0, 255).astype(np.uint8)


def _rotate_image(bgr_img: np.ndarray, angle_deg: float) -> np.ndarray:
    h, w = bgr_img.shape[:2]
    mat = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), angle_deg, 1.0)
    return cv2.warpAffine(bgr_img, mat, (w, h), borderMode=cv2.BORDER_REFLECT_101)


def _make_multi_person_canvas(img_paths: list[Path], target_h: int = 420) -> np.ndarray:
    """Compose multiple real face images side-by-side to test multi-person detection & tracking."""
    tiles = []
    for p in img_paths:
        im = cv2.imread(str(p))
        if im is None:
            continue
        h, w = im.shape[:2]
        scale = target_h / float(h)
        tiles.append(cv2.resize(im, (max(120, int(w * scale)), target_h)))
    if not tiles:
        raise RuntimeError("No valid sample images found for multi-person test.")
    return np.hstack(tiles)


def _build_transition_video(out_path: Path, sample_images: list[Path], fps: float = 10.0) -> Path:
    """Create a synthetic multi-scene video where faces/emotions change cleanly over time."""
    loaded = [cv2.imread(str(p)) for p in sample_images if p.exists()]
    loaded = [im for im in loaded if im is not None]
    assert len(loaded) >= 2, "Need at least 2 sample images to build transition test video."

    w, h = 640, 480
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(out_path), fourcc, fps, (w, h))
    try:
        for img in loaded:
            frame = cv2.resize(img, (w, h))
            for _ in range(int(fps * 1.5)):
                writer.write(frame)
    finally:
        writer.release()
    return out_path


def run_all_tests():
    session_id = "pytest_ephemeral_sess"
    with TestClient(app) as client:
        # 1. Health & privacy baseline
        r = client.get("/api/health")
        assert r.status_code == 200, r.text
        health = r.json()
        print("HEALTH:", health)
        assert health["status"] == "ready"
        assert health["privacy_mode"] == "ephemeral-ram-only"

        # 2. Single photo analysis across all workspace fixtures (RAM-only base64 response)
        fixtures_dir = ROOT_DIR / "tests" / "fixtures"
        samples = [
            fixtures_dir / "ex.webp",
            fixtures_dir / "ex1.jpeg",
            fixtures_dir / "ex4.webp",
            fixtures_dir / "download.jpg",
        ]
        existing = [p for p in samples if p.exists()]
        assert existing, "No sample images found in workspace"

        for p in existing:
            with open(p, "rb") as f:
                resp = client.post(
                    "/api/analyze/image",
                    files={"file": (p.name, f, "image/jpeg")},
                    data={"enable_deep_context": "false", "session_id": session_id},
                )
            assert resp.status_code == 200, f"{p.name} failed: {resp.text}"
            data = resp.json()
            print(
                f"PHOTO {p.name}: faces={data['face_count']} "
                f"scene={data['scene']['dominant_emotion']} ({data['scene']['confidence']}) "
                f"lighting={data['conditions']['lighting']} setting={data['context']['setting']}"
            )
            assert data["storage"] == "ram-only"
            assert data["annotated_image_url"].startswith("data:image/jpeg;base64,")
            assert "scores" in data["scene"]

        # 3. Tilted head + landmark roll alignment accuracy test (+18 deg)
        base_img = cv2.imread(str(existing[0]))
        tilted_img = _rotate_image(base_img, 18.0)
        ok, tbuf = cv2.imencode(".jpg", tilted_img)
        assert ok
        tilt_resp = client.post(
            "/api/analyze/image",
            files={"file": ("tilted.jpg", tbuf.tobytes(), "image/jpeg")},
            data={"enable_deep_context": "false", "session_id": session_id},
        )
        assert tilt_resp.status_code == 200
        tilt_data = tilt_resp.json()
        print(
            f"TILTED (+18 deg) TEST: faces={tilt_data['face_count']} "
            f"emo={tilt_data['scene']['dominant_emotion']} ({tilt_data['scene']['confidence']}) "
            f"pose={tilt_data['faces'][0].get('pose') if tilt_data['faces'] else None}"
        )
        assert tilt_data["face_count"] >= 1
        assert tilt_data["scene"]["dominant_emotion"] == "happy"

        # 4. Low-light / dark condition test
        dark_img = _make_dark_variant(base_img, factor=0.20)
        ok, buf = cv2.imencode(".jpg", dark_img)
        assert ok
        dark_resp = client.post(
            "/api/analyze/image",
            files={"file": ("dark_test.jpg", buf.tobytes(), "image/jpeg")},
            data={"enable_deep_context": "false", "session_id": session_id},
        )
        assert dark_resp.status_code == 200
        dark_data = dark_resp.json()
        print(
            f"LOW-LIGHT TEST: faces={dark_data['face_count']} "
            f"lighting={dark_data['conditions']['lighting']} "
            f"enhanced={dark_data['conditions']['enhancement_applied']}"
        )
        assert dark_data["conditions"]["enhancement_applied"] is True
        assert dark_data["face_count"] >= 1

        # 5. Multi-person composite test
        multi_img = _make_multi_person_canvas(existing[:3])
        ok, mbuf = cv2.imencode(".jpg", multi_img)
        assert ok
        multi_resp = client.post(
            "/api/analyze/image",
            files={"file": ("multi.jpg", mbuf.tobytes(), "image/jpeg")},
            data={"enable_deep_context": "false", "session_id": session_id},
        )
        assert multi_resp.status_code == 200
        multi_data = multi_resp.json()
        print(
            f"MULTI-PERSON TEST: faces={multi_data['face_count']} "
            f"dynamic={multi_data['context']['social_dynamic']}"
        )
        assert multi_data["face_count"] >= 2

        # 6. Live frame tracking session test
        for idx in range(3):
            ok, fbuf = cv2.imencode(".jpg", multi_img)
            live_resp = client.post(
                "/api/analyze/frame",
                files={"file": ("frame.jpg", fbuf.tobytes(), "image/jpeg")},
                data={"session_id": session_id, "run_context": "true" if idx == 0 else "false"},
            )
            assert live_resp.status_code == 200
            ldata = live_resp.json()
            assert ldata["face_count"] >= 2
        print("LIVE TRACKING TEST: OK, tracked IDs =", [f["person_id"] for f in ldata["faces"]])

        # 7. Video emotion-change frame extraction + Ephemeral RAM keyframe test
        OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
        test_vid = OUTPUTS_DIR / "test_transitions_local.mp4"
        _build_transition_video(test_vid, existing[:3], fps=10.0)
        with open(test_vid, "rb") as vf:
            vid_resp = client.post(
                "/api/analyze/video",
                files={"file": ("test_transitions.mp4", vf, "video/mp4")},
                data={
                    "sample_fps": "4.0",
                    "sensitivity": "high",
                    "enable_deep_context": "false",
                    "session_id": session_id,
                },
            )
        # Remove local test input file so disk check is purely app storage
        test_vid.unlink(missing_ok=True)

        assert vid_resp.status_code == 200, vid_resp.text
        job_id = vid_resp.json()["job_id"]

        for _ in range(60):
            jr = client.get(f"/api/jobs/{job_id}")
            assert jr.status_code == 200
            job = jr.json()
            if job["status"] in ("completed", "failed"):
                break
            time.sleep(0.5)
        else:
            raise TimeoutError("Video analysis job timed out")

        assert job["status"] == "completed", f"Video job failed: {job}"
        res = job["result"]
        print(
            f"VIDEO TEST: transitions={res['transition_count']} "
            f"sampled_frames={res['video_metadata']['sampled_frames']} "
            f"overall={res['overall_emotion']}"
        )
        assert res["transition_count"] >= 1
        first_frame_url = res["transitions"][0]["image_url"]
        assert first_frame_url.startswith(f"/api/ephemeral/{session_id}/{job_id}/")

        # Keyframe accessible while session active
        kf_resp = client.get(first_frame_url)
        assert kf_resp.status_code == 200
        assert kf_resp.headers["content-type"].startswith("image/jpeg")

        # Confirm zero user files stored on disk!
        priv_before = client.get("/api/privacy/status").json()
        print("PRIVACY BEFORE PURGE:", priv_before)
        assert priv_before["disk_user_files"] == 0

        # 8. End session -> verify immediate deletion of all RAM frames, jobs, and trackers!
        purge_resp = client.post(f"/api/session/end?session_id={session_id}")
        assert purge_resp.status_code == 200
        purge_data = purge_resp.json()
        print("SESSION PURGE:", purge_data)
        assert purge_data["purged"] is True
        assert purge_data["cleared_frames"] >= 1
        assert purge_data["cleared_video_jobs"] >= 1

        # Verify ephemeral frames and job are now gone (404)
        assert client.get(first_frame_url).status_code == 404
        assert client.get(f"/api/jobs/{job_id}").status_code == 404
        priv_after = client.get("/api/privacy/status").json()
        print("PRIVACY AFTER PURGE:", priv_after)
        assert priv_after["active_sessions"] == 0
        assert priv_after["ram_keyframes"] == 0
        assert priv_after["disk_user_files"] == 0


if __name__ == "__main__":
    run_all_tests()
    print("ALL BACKEND & PRIVACY TESTS PASSED!")
