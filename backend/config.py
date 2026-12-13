import os
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
CACHE_DIR = ROOT_DIR / ".cache"
MODELS_DIR = CACHE_DIR / "models"
HF_CACHE_DIR = CACHE_DIR / "huggingface"
YOLO_CACHE_DIR = CACHE_DIR / "ultralytics"
UPLOADS_DIR = ROOT_DIR / "uploads"
OUTPUTS_DIR = ROOT_DIR / "outputs"
FRONTEND_DIR = ROOT_DIR / "frontend"

for _d in (MODELS_DIR, HF_CACHE_DIR, YOLO_CACHE_DIR, UPLOADS_DIR, OUTPUTS_DIR):
    _d.mkdir(parents=True, exist_ok=True)

os.environ.setdefault("HF_HOME", str(HF_CACHE_DIR))
os.environ.setdefault("YOLO_CONFIG_DIR", str(YOLO_CACHE_DIR))
os.environ.setdefault("USE_TF", "0")
os.environ.setdefault("USE_TORCH", "1")
os.environ.setdefault("TRANSFORMERS_NO_ADVISORY_WARNINGS", "1")

YUNET_MODEL_PATH = MODELS_DIR / "face_detection_yunet_2023mar.onnx"
YOLO_MODEL_PATH = MODELS_DIR / "yolov8n.pt"
EMOTION_MODEL_ID = "trpakov/vit-face-expression"

EMOTION_LABELS = [
    "happy",
    "surprise",
    "neutral",
    "sad",
    "angry",
    "fear",
    "disgust",
]

# Valence (-1..1) and Arousal (0..1) coordinates for Russell's circumplex mood mapping
EMOTION_VA = {
    "happy": (0.90, 0.72),
    "surprise": (0.35, 0.88),
    "neutral": (0.00, 0.20),
    "sad": (-0.75, 0.25),
    "angry": (-0.78, 0.86),
    "fear": (-0.82, 0.82),
    "disgust": (-0.72, 0.58),
}

EMOTION_THEME = {
    "happy": {"color": "#FFB800", "accent": "#FF6B35", "mood": "Radiant & Uplifted"},
    "surprise": {"color": "#00F5D4", "accent": "#7B2CBF", "mood": "Electric & Alert"},
    "neutral": {"color": "#64DFDF", "accent": "#4EA8DE", "mood": "Calm & Balanced"},
    "sad": {"color": "#4361EE", "accent": "#3A0CA3", "mood": "Melancholic & Reflective"},
    "angry": {"color": "#FF2A54", "accent": "#FF7B00", "mood": "Intense & Charged"},
    "fear": {"color": "#9D4EDD", "accent": "#00BBF9", "mood": "Tense & Vigilant"},
    "disgust": {"color": "#80ED99", "accent": "#57CC99", "mood": "Aversive & Guarded"},
}
