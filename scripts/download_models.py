import os
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CACHE_DIR = ROOT / ".cache"
MODELS_DIR = CACHE_DIR / "models"
HF_DIR = CACHE_DIR / "huggingface"
YOLO_DIR = CACHE_DIR / "ultralytics"

MODELS_DIR.mkdir(parents=True, exist_ok=True)
HF_DIR.mkdir(parents=True, exist_ok=True)
YOLO_DIR.mkdir(parents=True, exist_ok=True)

os.environ["HF_HOME"] = str(HF_DIR)
os.environ["YOLO_CONFIG_DIR"] = str(YOLO_DIR)
os.environ["USE_TF"] = "0"
os.environ["USE_TORCH"] = "1"

YUNET_URL = (
    "https://github.com/opencv/opencv_zoo/raw/main/models/"
    "face_detection_yunet/face_detection_yunet_2023mar.onnx"
)
yunet_path = MODELS_DIR / "face_detection_yunet_2023mar.onnx"
if not yunet_path.exists():
    print(f"Downloading YuNet to {yunet_path}...")
    urllib.request.urlretrieve(YUNET_URL, yunet_path)
print("YuNet ready:", yunet_path.exists(), yunet_path.stat().st_size if yunet_path.exists() else 0)

from transformers import AutoImageProcessor, AutoModelForImageClassification

EMOTION_MODEL_ID = "trpakov/vit-face-expression"
print(f"Downloading {EMOTION_MODEL_ID}...")
AutoImageProcessor.from_pretrained(EMOTION_MODEL_ID, cache_dir=str(HF_DIR))
AutoModelForImageClassification.from_pretrained(EMOTION_MODEL_ID, cache_dir=str(HF_DIR))
print("Emotion ViT ready.")

from ultralytics import YOLO

yolo_path = MODELS_DIR / "yolov8n.pt"
print("Downloading YOLOv8n...")
model = YOLO(str(yolo_path))
print("YOLOv8n ready:", yolo_path.exists())
