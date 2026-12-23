"""Modal H100 deployment for Loxi-Edit (Gradio UI + Live Realtime WebSocket Studio).

Usage:
    # 1. Authenticate Modal once:
    modal setup

    # 2. (Optional, recommended) Pre-download weights to the Modal Volume:
    modal run modal_app.py::download_weights

    # 3. Live-reload dev server on Modal H100:
    modal serve modal_app.py

    # 4. Production deployment:
    modal deploy modal_app.py
"""

from __future__ import annotations

import os
from pathlib import Path

import modal

APP_NAME = "loxi-edit-h100"
WEIGHTS_DIR = "/vol/weights/Loxi-Edit"
COMPILE_CACHE_DIR = "/vol/cache"
LOXI_REPO_DIR = "/opt/loxi-edit"
HF_REPO_ID = "Soul-AILab/Loxi-Edit"

# Default 16:9 widescreen resolution on B200 (all 16:9 & 4:3 presets switchable live)
DEFAULT_WIDTH = int(os.environ.get("LOXI_WIDTH", "832"))
DEFAULT_HEIGHT = int(os.environ.get("LOXI_HEIGHT", "480"))
ENABLE_COMPILE_STEADY = os.environ.get("LOXI_COMPILE_STEADY", "1") == "1"
ENABLE_WARMUP = os.environ.get("LOXI_WARMUP", "1") == "1"
WARMUP_PRESETS = os.environ.get("LOXI_WARMUP_PRESETS", "832x480")

LOCAL_ROOT = Path(__file__).resolve().parent

weights_volume = modal.Volume.from_name("loxi-edit-weights", create_if_missing=True)
compile_cache_volume = modal.Volume.from_name(
    "loxi-edit-compile-cache", create_if_missing=True
)

# Container image: CUDA 12.8 + PyTorch 2.8.0 + vLLM 0.11.0 (FP8 GEMM) + SageAttention v2.2.0 (sm_90a)
image = (
    modal.Image.from_registry(
        "nvidia/cuda:12.8.0-devel-ubuntu22.04",
        add_python="3.11",
    )
    .entrypoint([])
    .apt_install(
        "git",
        "ffmpeg",
        "sox",
        "libgl1",
        "libglib2.0-0",
        "build-essential",
        "ninja-build",
        "cmake",
        "curl",
    )
    .pip_install(
        "wheel",
        "setuptools",
        "ninja",
        "packaging",
    )
    # PyTorch 2.8.0 (CUDA 12.8) + vLLM 0.11.0 for native Hopper FP8 GEMM
    .run_commands(
        "pip install --no-cache-dir "
        "torch==2.8.0 torchvision==0.23.0 torchaudio==2.8.0 "
        "--index-url https://download.pytorch.org/whl/cu128",
        "pip install --no-cache-dir vllm==0.11.0",
    )
    # Compile SageAttention v2.2.0 targeting NVIDIA H100 (sm_90a)
    .run_commands(
        "git clone --depth 1 --branch v2.2.0 https://github.com/thu-ml/SageAttention.git /tmp/SageAttention",
        "cd /tmp/SageAttention && "
        "CC=gcc CXX=g++ LDSHARED='g++ -pthread -shared' "
        "TORCH_CUDA_ARCH_LIST='9.0' "
        "EXT_PARALLEL=4 "
        "MAX_JOBS=8 "
        "LIBRARY_PATH=\"/usr/local/cuda/lib64/stubs:${LIBRARY_PATH:-}\" "
        "pip install --no-build-isolation --no-deps .",
        "rm -rf /tmp/SageAttention",
    )
    # Clone official Soul-AILab/Loxi-Edit repo (contains wan/, lightvae/, fp8_gemm.py, replace.npz)
    .run_commands(
        f"git clone --depth 1 https://github.com/Soul-AILab/Loxi-Edit.git {LOXI_REPO_DIR}"
    )
    # Install inference, media, Gradio, and FastAPI/WebSocket dependencies
    .pip_install(
        "opencv-python-headless>=4.11.0.86",
        "diffusers>=0.31.0",
        "transformers>=4.49.0",
        "tokenizers>=0.20.3",
        "accelerate>=1.12.1",
        "safetensors>=0.4.5",
        "einops",
        "easydict",
        "ftfy",
        "regex",
        "tqdm",
        "imageio",
        "imageio-ffmpeg",
        "scikit-image",
        "loguru",
        "Pillow>=10.0.0",
        "gradio>=5.0.0",
        "fastapi[standard]>=0.115.0",
        "uvicorn[standard]>=0.30.0",
        "websockets>=12.0",
        "python-multipart>=0.0.9",
        "huggingface_hub[hf_transfer]>=0.26.0",
    )
    .env(
        {
            "CC": "gcc",
            "CXX": "g++",
            "HF_XET_HIGH_PERFORMANCE": "1",
            "TORCHINDUCTOR_CACHE_DIR": f"{COMPILE_CACHE_DIR}/b200/inductor",
            "TRITON_CACHE_DIR": f"{COMPILE_CACHE_DIR}/b200/triton",
            "TORCHINDUCTOR_FX_GRAPH_CACHE": "1",
            "LOXI_WIDTH": str(DEFAULT_WIDTH),
            "LOXI_HEIGHT": str(DEFAULT_HEIGHT),
            "LOXI_COMPILE_STEADY": "1" if ENABLE_COMPILE_STEADY else "0",
            "LOXI_WARMUP": "1" if ENABLE_WARMUP else "0",
            "LOXI_WARMUP_PRESETS": WARMUP_PRESETS,
            "PYTHONUNBUFFERED": "1",
        }
    )
    # Add local project files last so edits never bust the CUDA / SageAttention image layers
    .add_local_file(str(LOCAL_ROOT / "loxi_engine.py"), "/app/loxi_engine.py")
    .add_local_file(str(LOCAL_ROOT / "ui.py"), "/app/ui.py")
    .add_local_dir(str(LOCAL_ROOT / "static"), "/app/static")
)

app = modal.App(APP_NAME, image=image)


def _weights_present(ckpt_dir: Path) -> bool:
    return (
        (ckpt_dir / "Wan2.1_VAE.pth").is_file()
        and (ckpt_dir / "high_noise_model" / "config.json").is_file()
        and (ckpt_dir / "low_noise_model" / "config.json").is_file()
    )


def _ensure_weights_downloaded() -> Path:
    from huggingface_hub import snapshot_download

    ckpt_dir = Path(WEIGHTS_DIR)
    if _weights_present(ckpt_dir):
        print(f"Found cached Loxi-Edit checkpoints at {ckpt_dir}")
        return ckpt_dir

    ckpt_dir.mkdir(parents=True, exist_ok=True)
    print(f"Downloading {HF_REPO_ID} checkpoints to {ckpt_dir} ...")
    snapshot_download(
        repo_id=HF_REPO_ID,
        local_dir=str(ckpt_dir),
    )
    weights_volume.commit()
    print("Checkpoint download complete and committed to Modal Volume.")
    return ckpt_dir


download_image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("huggingface_hub>=0.26.0")
    .env({"HF_XET_HIGH_PERFORMANCE": "1"})
)

@app.function(
    image=download_image,
    volumes={"/vol/weights": weights_volume},
    timeout=1800,
)
def download_weights() -> str:
    """Pre-download Loxi-Edit model checkpoints to the persistent Modal Volume."""
    ckpt_dir = _ensure_weights_downloaded()
    return str(ckpt_dir)


@app.cls(
    image=image,
    gpu="B200",
    volumes={
        "/vol/weights": weights_volume,
        COMPILE_CACHE_DIR: compile_cache_volume,
    },
    scaledown_window=180,
    max_containers=1,
    startup_timeout=900,
    timeout=1800,
    memory=32768,
)
@modal.concurrent(max_inputs=32)
class LoxiEditService:
    @modal.enter()
    def startup(self):
        import sys

        if "/app" not in sys.path:
            sys.path.insert(0, "/app")

        ckpt_dir = _ensure_weights_downloaded()

        from loxi_engine import LoxiEditEngine

        width = int(os.environ.get("LOXI_WIDTH", str(DEFAULT_WIDTH)))
        height = int(os.environ.get("LOXI_HEIGHT", str(DEFAULT_HEIGHT)))
        do_fp8 = os.environ.get("LOXI_USE_FP8", "0") == "1"
        do_sage = os.environ.get("LOXI_USE_SAGEATTN", "0") == "1"
        do_compile_steady = os.environ.get("LOXI_COMPILE_STEADY", "1" if ENABLE_COMPILE_STEADY else "0") == "1"
        do_warmup = os.environ.get("LOXI_WARMUP", "1" if ENABLE_WARMUP else "0") == "1"

        self.engine = LoxiEditEngine(
            ckpt_dir=ckpt_dir,
            repo_dir=LOXI_REPO_DIR,
            height=height,
            width=width,
            use_fp8=do_fp8,
            use_sageattn=do_sage,
            fuse_qkv=True,
            compile_steady=do_compile_steady,
            on_compile_complete=compile_cache_volume.commit,
        )

        if do_warmup:
            import threading
            from loxi_engine import RESOLUTION_PRESETS

            preset_keys = [
                k.strip() for k in WARMUP_PRESETS.split(",") if k.strip() in RESOLUTION_PRESETS
            ]
            targets = [RESOLUTION_PRESETS[k] for k in preset_keys] or [(width, height)]

            def _bg_warmup():
                try:
                    self.engine.warmup(resolutions=targets)
                    if do_compile_steady:
                        compile_cache_volume.commit()
                except Exception as exc:
                    print(f"[warmup] Background warmup error: {exc}", flush=True)

            # Run warmup asynchronously so /live opens immediately (~8s after boot)
            # while steady-state DiT finishes compiling in the background.
            threading.Thread(target=_bg_warmup, daemon=True, name="loxi-warmup").start()

    @modal.asgi_app()
    def web(self):
        import sys

        if "/app" not in sys.path:
            sys.path.insert(0, "/app")

        from ui import create_asgi_app

        return create_asgi_app(self.engine)


@app.local_entrypoint()
def main():
    """Verify setup by downloading model weights to the Modal Volume."""
    path = download_weights.remote()
    print(f"Weights ready on Modal Volume at: {path}")
    print("Next step: run `modal serve modal_app.py` for live testing or `modal deploy modal_app.py` to publish.")
