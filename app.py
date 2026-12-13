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
    import spaces

    _HAS_SPACES = True
except ImportError:
    _HAS_SPACES = False

    class spaces:  # type: ignore[no-redef]
        @staticmethod
        def GPU(func=None, *args, **kwargs):
            if func is None:
                return lambda f: f
            return func


@spaces.GPU
def _gpu_status_ping(note: str = "AURA Ready") -> str:
    import torch

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    return f"{note} (device={dev})"


try:
    import gradio as gr

    with gr.Blocks(title="AURA // Companion Status") as _gradio_status:
        gr.Markdown(
            "# AURA // Smart Emotion & Context Observatory\n"
            "The full interactive observatory runs at the root route `/`."
        )
        _status_in = gr.Textbox(value="AURA Ready", label="Ping")
        _status_out = gr.Textbox(label="Accelerator Status")
        _ping_btn = gr.Button("Check Device")
        _ping_btn.click(fn=_gpu_status_ping, inputs=_status_in, outputs=_status_out)

    try:
        app = gr.mount_gradio_app(fastapi_app, _gradio_status, path="/gradio", ssr_mode=False)
    except TypeError:
        app = gr.mount_gradio_app(fastapi_app, _gradio_status, path="/gradio")
except ImportError:
    _gradio_status = None
    app = fastapi_app


def _is_port_free(host: str, port: int) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        try:
            s.bind((host, port))
            return True
        except OSError:
            return False


if __name__ == "__main__":
    # When running on Hugging Face ZeroGPU, invoke a loopback launch() so the `spaces`
    # runtime detects and registers the @spaces.GPU function before Uvicorn serves `/`.
    if _HAS_SPACES and _gradio_status is not None:
        try:
            _gradio_status.launch(
                prevent_thread_lock=True,
                server_name="127.0.0.1",
                server_port=7865,
                quiet=True,
                show_error=False,
            )
        except Exception as exc:
            print(f"[ZeroGPU] Loopback registration note: {exc}")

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
        f"(PORT={env_port}, spaces={_HAS_SPACES}, free={port_status})"
    )
    uvicorn.run(
        app,
        host=host,
        port=chosen_port,
        proxy_headers=True,
        forwarded_allow_ips="*",
        log_level="info",
    )
