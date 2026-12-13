import os
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CACHE_DIR = ROOT / ".cache"
MODELS_DIR = CACHE_DIR / "models"
HF_DIR = CACHE_DIR / "huggingface"
YOLO_DIR = CACHE_DIR / "ultralytics"

YUNET_URL = (
    "https://github.com/opencv/opencv_zoo/raw/main/models/"
    "face_detection_yunet/face_detection_yunet_2023mar.onnx"
)
EMOTION_MODEL_ID = "trpakov/vit-face-expression"


def ensure_models() -> None:
    """Download YuNet, ViT emotion classifier, and YOLOv8n into .cache/ if not already present."""
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    HF_DIR.mkdir(parents=True, exist_ok=True)
    YOLO_DIR.mkdir(parents=True, exist_ok=True)

    os.environ.setdefault("HF_HOME", str(HF_DIR))
    os.environ.setdefault("YOLO_CONFIG_DIR", str(YOLO_DIR))
    os.environ.setdefault("USE_TF", "0")
    os.environ.setdefault("USE_TORCH", "1")
    os.environ.setdefault("TRANSFORMERS_NO_ADVISORY_WARNINGS", "1")

    yunet_path = MODELS_DIR / "face_detection_yunet_2023mar.onnx"
    if not yunet_path.exists():
        print(f"Downloading YuNet to {yunet_path}...")
        urllib.request.urlretrieve(YUNET_URL, yunet_path)
    print("YuNet ready:", yunet_path.exists(), yunet_path.stat().st_size if yunet_path.exists() else 0)

    from transformers import AutoImageProcessor, AutoModelForImageClassification

    try:
        AutoImageProcessor.from_pretrained(EMOTION_MODEL_ID, cache_dir=str(HF_DIR), local_files_only=True)
        AutoModelForImageClassification.from_pretrained(EMOTION_MODEL_ID, cache_dir=str(HF_DIR), local_files_only=True)
    except Exception:
        print(f"Downloading {EMOTION_MODEL_ID}...")
        AutoImageProcessor.from_pretrained(EMOTION_MODEL_ID, cache_dir=str(HF_DIR))
        AutoModelForImageClassification.from_pretrained(EMOTION_MODEL_ID, cache_dir=str(HF_DIR))
    print("Emotion ViT ready.")

    yolo_path = MODELS_DIR / "yolov8n.pt"
    if not yolo_path.exists():
        from ultralytics import YOLO

        print("Downloading YOLOv8n...")
        YOLO(str(yolo_path))
    print("YOLOv8n ready:", yolo_path.exists())


if __name__ == "__main__":
    ensure_models()
