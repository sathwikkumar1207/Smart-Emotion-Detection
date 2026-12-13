import os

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


if __name__ == "__main__":
    host = os.environ.get("HOST", "0.0.0.0")
    port = int(os.environ.get("PORT", "7860"))
    print(
        f"Starting AURA server on {host}:{port} "
        f"(PORT={os.environ.get('PORT')}, GRADIO_SERVER_PORT={os.environ.get('GRADIO_SERVER_PORT')})"
    )
    uvicorn.run(
        app,
        host=host,
        port=port,
        proxy_headers=True,
        forwarded_allow_ips="*",
        log_level="info",
    )
