import os
import socket

os.environ.setdefault("USE_TF", "0")
os.environ.setdefault("USE_TORCH", "1")
os.environ.setdefault("TRANSFORMERS_NO_ADVISORY_WARNINGS", "1")

from scripts.download_models import ensure_models

# Ensure YuNet, ViT emotion classifier, and YOLOv8n weights are cached before FastAPI startup
ensure_models()

import uvicorn
from backend.app import app as fastapi_app

try:
    import gradio as gr

    with gr.Blocks(title="AURA // Companion Status") as _gradio_status:
        gr.Markdown(
            "# AURA // Smart Emotion & Context Observatory\n"
            "The full interactive observatory runs at the root route `/`."
        )

    app = gr.mount_gradio_app(fastapi_app, _gradio_status, path="/gradio")
except ImportError:
    app = fastapi_app


def _is_port_free(host: str, port: int) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        try:
            s.bind((host, port))
            return True
        except OSError:
            return False


if __name__ == "__main__":
    host = os.environ.get("HOST", "0.0.0.0")
    env_port = os.environ.get("PORT")
    candidates = [7860]
    if env_port and int(env_port) not in candidates:
        candidates.append(int(env_port))
    candidates.extend([7861, 7862])

    port_status = {p: _is_port_free(host, p) for p in candidates}
    chosen_port = next((p for p in candidates if port_status[p]), 7860)
    print(
        f"Starting AURA server on {host}:{chosen_port} "
        f"(PORT={env_port}, GRADIO_SERVER_PORT={os.environ.get('GRADIO_SERVER_PORT')}, free={port_status})"
    )
    uvicorn.run(
        app,
        host=host,
        port=chosen_port,
        proxy_headers=True,
        forwarded_allow_ips="*",
        log_level="info",
    )
