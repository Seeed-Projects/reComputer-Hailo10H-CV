#!/usr/bin/env python3
"""Qwen2-VL-2B-Instruct image question answering on Hailo-10H."""

import argparse
import io
import socket
import time
from contextlib import asynccontextmanager
from pathlib import Path
from threading import Lock

import cv2
import numpy as np
import uvicorn
from fastapi import FastAPI, File, Form, UploadFile
from fastapi.responses import HTMLResponse
from hailo_platform import VDevice
from hailo_platform.genai import VLM

MODEL_NAME = "Qwen2-VL-2B-Instruct"
MODEL_SLUG = "qwen2_vl_2b_instruct"
IMAGE_SIZE = (336, 336)
DEFAULT_PROMPT = "Describe this image in one detail-rich paragraph."

def access_host() -> str:
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        sock.connect(("8.8.8.8", 80))
        return sock.getsockname()[0]
    except OSError:
        try:
            return socket.gethostbyname(socket.gethostname())
        except OSError:
            return "127.0.0.1"
    finally:
        sock.close()


@asynccontextmanager
async def lifespan(application: FastAPI):
    application.state.engine = create_engine(application.state.hef_path)
    application.state.engine.load()
    print(f"Open http://{access_host()}:{application.state.port}/ in a browser", flush=True)
    try:
        yield
    finally:
        application.state.engine.close()


app = FastAPI(title=f"{MODEL_NAME} on Hailo-10H", lifespan=lifespan)
app.state.hef_path = "model/qwen2-vl-2b-instruct.hef"
app.state.port = 8000

HTML_PAGE = f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>{MODEL_NAME} | Hailo-10H</title>
  <style>
    :root {{ color-scheme: light; font-family: system-ui, sans-serif; }}
    body {{ margin: 0; background: #f4f6f8; color: #1f2933; }}
    main {{ max-width: 900px; margin: 32px auto; padding: 0 20px; }}
    h1 {{ font-size: 1.6rem; margin-bottom: 4px; }}
    .meta {{ color: #52606d; margin: 0 0 20px; }}
    .card {{ background: #fff; border: 1px solid #d9e2ec; border-radius: 12px; padding: 20px; }}
    label {{ display: block; font-weight: 600; margin: 14px 0 6px; }}
    textarea, input[type=number] {{ box-sizing: border-box; }}
    .file-row {{ display: flex; align-items: center; gap: 12px; }}
    .file-input {{ position: absolute; width: 1px; height: 1px; opacity: 0; overflow: hidden; }}
    label.file-button {{ display: inline-block; margin: 0; padding: 8px 16px;
                         border: 1px solid #9fb3c8; border-radius: 8px; background: #fff;
                         color: #0b7285; font-weight: 600; cursor: pointer; }}
    .file-input:focus-visible + .file-button {{ outline: 2px solid #0b7285; outline-offset: 2px; }}
    #file-name {{ color: #52606d; font-size: 0.95rem; }}
    textarea {{ min-height: 90px; padding: 8px; width: 100%; overflow: auto; }}
    input[type=number] {{ padding: 6px; width: 120px; }}
    button {{ margin-top: 16px; padding: 10px 22px; border: 0; border-radius: 8px;
              background: #0b7285; color: #fff; font-size: 1rem; cursor: pointer; }}
    button:disabled {{ background: #9fb3c8; cursor: wait; }}
    #preview {{ display: none; max-width: 100%; max-height: 320px; margin-top: 14px; border-radius: 8px; }}
    #answer {{ white-space: pre-wrap; line-height: 1.55; margin-top: 18px; padding: 14px;
               background: #f0f4f8; border-radius: 8px; min-height: 24px; }}
  </style>
</head>
<body>
<main>
  <h1>{MODEL_NAME}</h1>
  <p class="meta">Hailo-10H &middot; 336x336 image input &middot; Qwen2-VL vision language model</p>
  <div class="card">
    <form id="form">
      <label for="image">Image</label>
      <div class="file-row">
        <input id="image" name="image" type="file" accept="image/*" required class="file-input">
        <label for="image" class="file-button">Choose file</label>
        <span id="file-name">No file chosen</span>
      </div>
      <img id="preview" alt="Selected image preview">
      <label for="prompt">Question</label>
      <textarea id="prompt" name="prompt">{DEFAULT_PROMPT}</textarea>
      <label for="max_tokens">Maximum generated tokens</label>
      <input id="max_tokens" name="max_tokens" type="number" min="16" max="512" value="200">
      <button id="submit" type="submit">Analyze image</button>
    </form>
    <div id="answer">Choose an image and ask a question.</div>
  </div>
</main>
<script>
const form = document.getElementById('form');
const imageInput = document.getElementById('image');
const preview = document.getElementById('preview');
const fileName = document.getElementById('file-name');
const answer = document.getElementById('answer');
const button = document.getElementById('submit');
imageInput.addEventListener('change', () => {{
  const file = imageInput.files[0];
  if (!file) {{
    fileName.textContent = 'No file chosen';
    preview.removeAttribute('src');
    preview.style.display = 'none';
    return;
  }}
  fileName.textContent = file.name;
  preview.src = URL.createObjectURL(file);
  preview.style.display = 'block';
}});
form.addEventListener('submit', async (event) => {{
  event.preventDefault();
  button.disabled = true;
  answer.textContent = 'Running inference on Hailo-10H...';
  try {{
    const response = await fetch('/api/models/{MODEL_SLUG}/predict', {{ method: 'POST', body: new FormData(form) }});
    const data = await response.json();
    if (!response.ok) throw new Error(data.detail || 'Request failed');
    answer.textContent = data.answer + '\\n\\nInference time: ' + data.inference_time_s.toFixed(2) + ' s';
  }} catch (error) {{
    answer.textContent = 'Error: ' + error.message;
  }} finally {{
    button.disabled = false;
  }}
}});
</script>
</body>
</html>"""


class VlmEngine:
    def __init__(self, hef_path: str) -> None:
        self.hef_path = Path(hef_path)
        self._vdevice = None
        self._vlm = None
        self._lock = Lock()

    @property
    def loaded(self) -> bool:
        return self._vlm is not None

    def load(self) -> None:
        if self._vlm is not None:
            return
        if not self.hef_path.is_file():
            raise FileNotFoundError(f"HEF not found: {self.hef_path}")
        started = time.perf_counter()
        self._vdevice = VDevice()
        self._vlm = VLM(self._vdevice, str(self.hef_path))
        print(f"Loaded {self.hef_path.name} in {time.perf_counter() - started:.2f} s", flush=True)

    @staticmethod
    def preprocess(image_bytes: bytes) -> np.ndarray:
        buffer = np.frombuffer(image_bytes, dtype=np.uint8)
        image = cv2.imdecode(buffer, cv2.IMREAD_COLOR)
        if image is None:
            raise ValueError("The uploaded file is not a decodable image")
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        target_w, target_h = IMAGE_SIZE
        height, width = image.shape[:2]
        scale = max(target_w / width, target_h / height)
        resized = cv2.resize(
            image,
            (max(target_w, int(width * scale)), max(target_h, int(height * scale))),
            interpolation=cv2.INTER_LINEAR,
        )
        x_start = (resized.shape[1] - target_w) // 2
        y_start = (resized.shape[0] - target_h) // 2
        cropped = resized[y_start:y_start + target_h, x_start:x_start + target_w]
        return cropped.astype(np.uint8)

    def infer(
        self,
        image_bytes: bytes,
        prompt: str,
        max_generated_tokens: int = 200,
        temperature: float = 0.1,
    ) -> tuple[str, float]:
        image = self.preprocess(image_bytes)
        prompt_messages = [
            {"role": "user", "content": [{"type": "image"}, {"type": "text", "text": prompt}]},
        ]
        with self._lock:
            self.load()
            started = time.perf_counter()
            try:
                response = self._vlm.generate_all(
                    prompt=prompt_messages,
                    frames=[image],
                    temperature=temperature,
                    seed=42,
                    max_generated_tokens=max_generated_tokens,
                )
            finally:
                try:
                    self._vlm.clear_context()
                except Exception:
                    pass
            elapsed = time.perf_counter() - started
        text = str(response).split(". [{'type'")[0].split("<|im_end|>")[0].strip()
        return text, elapsed

    def close(self) -> None:
        if self._vlm is not None:
            self._vlm.clear_context()
            self._vlm.release()
            self._vlm = None
        if self._vdevice is not None:
            self._vdevice.release()
            self._vdevice = None


def create_engine(hef_path: str) -> VlmEngine:
    return VlmEngine(hef_path)


@app.get("/", response_class=HTMLResponse)
def index() -> str:
    return HTML_PAGE


@app.get("/health")
def health() -> dict:
    return {
        "status": "ok" if app.state.engine.loaded else "starting",
        "model": MODEL_NAME,
        "model_loaded": app.state.engine.loaded,
        "hef": str(app.state.engine.hef_path),
    }


@app.get("/api/version")
def version() -> dict:
    return {"model": MODEL_NAME, "model_slug": MODEL_SLUG, "input_size": "336x336"}


@app.post(f"/api/models/{MODEL_SLUG}/predict")
async def predict(
    image: UploadFile = File(...),
    prompt: str = Form(DEFAULT_PROMPT),
    max_tokens: int = Form(200),
    temperature: float = Form(0.1),
) -> dict:
    image_bytes = await image.read()
    if not image_bytes:
        return {"success": False, "error": "Empty image upload"}
    try:
        answer, elapsed = app.state.engine.infer(
            image_bytes=image_bytes,
            prompt=prompt.strip() or DEFAULT_PROMPT,
            max_generated_tokens=max(16, min(512, max_tokens)),
            temperature=max(0.01, min(1.0, temperature)),
        )
    except Exception as exc:
        return {"success": False, "error": str(exc)}
    return {
        "success": True,
        "model": MODEL_NAME,
        "prompt": prompt,
        "answer": answer,
        "inference_time_s": round(elapsed, 3),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=f"{MODEL_NAME} on Hailo-10H")
    parser.add_argument("--hef-path", default="model/qwen2-vl-2b-instruct.hef")
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8000)
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    app.state.hef_path = args.hef_path
    app.state.port = args.port
    uvicorn.run(app, host=args.host, port=args.port)