"""FastAPI + Gradio web interface and pipelined binary WebSocket server for Loxi-Edit."""

from __future__ import annotations

import asyncio
import base64
from concurrent.futures import ThreadPoolExecutor
import io
import json
import logging
import struct
import tempfile
import uuid
from pathlib import Path
from typing import Any, List, Tuple

import cv2
import gradio as gr
import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from PIL import Image

from loxi_engine import RESOLUTION_PRESETS

logger = logging.getLogger("loxi-ui")

STATIC_DIR = Path(__file__).resolve().parent / "static"
OUTPUT_DIR = Path(tempfile.gettempdir()) / "loxi_gradio_outputs"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Dedicated CPU pool for parallel OpenCV JPEG encode/decode (OpenCV releases the GIL)
_JPEG_POOL = ThreadPoolExecutor(max_workers=4, thread_name_prefix="loxi-jpeg")

# Binary WebSocket headers (little-endian)
# Client -> Server: [seq_id: uint32][num_frames: uint16] then N x ([len: uint32][jpeg bytes])
_C2S_HEADER = struct.Struct("<IH")
# Server -> Client: [seq_id: uint32][total, dit, enc, dec, fps: 5x float32][flags: uint8][num_frames: uint16]
_S2C_HEADER = struct.Struct("<IfffffBH")
_U32 = struct.Struct("<I")


def _decode_b64_image_to_pil(data: str) -> Image.Image:
    if "," in data:
        data = data.split(",", 1)[1]
    raw = base64.b64decode(data)
    return Image.open(io.BytesIO(raw)).convert("RGB")


def _decode_jpeg_bytes_to_rgb(raw: bytes | memoryview) -> np.ndarray:
    arr = np.frombuffer(raw, dtype=np.uint8)
    bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if bgr is None:
        raise ValueError("Failed to decode JPEG frame")
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def _encode_rgb_to_image_bytes(
    frame_rgb: np.ndarray, quality: int = 80, fmt: str = "jpeg"
) -> bytes:
    bgr = cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2BGR)
    if fmt == "webp":
        ok, buf = cv2.imencode(".webp", bgr, [int(cv2.IMWRITE_WEBP_QUALITY), int(quality)])
    else:
        ok, buf = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), int(quality)])
    if not ok:
        raise RuntimeError(f"Failed to encode {fmt} frame")
    return buf.tobytes()


def _parse_c2s_binary_chunk(payload: bytes) -> Tuple[int, List[memoryview]]:
    if len(payload) < _C2S_HEADER.size:
        raise ValueError("Binary chunk too short")
    seq_id, num_frames = _C2S_HEADER.unpack_from(payload, 0)
    offset = _C2S_HEADER.size
    mv = memoryview(payload)
    slices: List[memoryview] = []
    for _ in range(num_frames):
        if offset + 4 > len(payload):
            raise ValueError("Truncated frame length in binary chunk")
        (flen,) = _U32.unpack_from(payload, offset)
        offset += 4
        if offset + flen > len(payload):
            raise ValueError("Truncated frame payload in binary chunk")
        slices.append(mv[offset : offset + flen])
        offset += flen
    return seq_id, slices


def _pack_s2c_binary_chunk(
    seq_id: int,
    stats: Any,
    img_blobs: List[bytes],
    is_webp: bool = False,
) -> bytes:
    flags = (1 if getattr(stats, "used_compiled_dit", False) else 0) | (2 if is_webp else 0)
    header = _S2C_HEADER.pack(
        int(seq_id),
        float(stats.total_ms),
        float(stats.dit_ms),
        float(stats.encode_ms),
        float(stats.decode_ms),
        float(stats.fps),
        flags,
        len(img_blobs),
    )
    parts = [header]
    for blob in img_blobs:
        parts.append(_U32.pack(len(blob)))
        parts.append(blob)
    return b"".join(parts)


async def _decode_batch_parallel(jpeg_slices: List[memoryview | bytes]) -> List[np.ndarray]:
    loop = asyncio.get_running_loop()
    tasks = [
        loop.run_in_executor(_JPEG_POOL, _decode_jpeg_bytes_to_rgb, raw)
        for raw in jpeg_slices
    ]
    return list(await asyncio.gather(*tasks))


async def _encode_batch_parallel(
    frames_rgb: List[np.ndarray], quality: int, fmt: str = "jpeg"
) -> List[bytes]:
    loop = asyncio.get_running_loop()
    tasks = [
        loop.run_in_executor(_JPEG_POOL, _encode_rgb_to_image_bytes, frame, quality, fmt)
        for frame in frames_rgb
    ]
    return list(await asyncio.gather(*tasks))


def build_gradio_blocks(engine: Any) -> gr.Blocks:
    """Create the Gradio Blocks testing & browser recording UI."""

    preset_choices = [
        "832x480 (16:9 Widescreen · Default)",
        "768x432 (16:9 Fast Real-Time)",
        "1024x576 (16:9 HD)",
        "640x368 (16:9 Max FPS)",
        "768x576 (4:3 High Quality)",
        "640x480 (4:3 Balanced)",
        "512x384 (4:3 Fast)",
    ]
    default_key = f"{engine.width}x{engine.height}"
    default_preset = next(
        (c for c in preset_choices if c.startswith(default_key)),
        preset_choices[0],
    )

    def _extract_video_path(val: Any) -> str | None:
        if isinstance(val, dict):
            val = val.get("video")
        if not val:
            return None
        return str(val)

    def _on_video_change(val: Any) -> str:
        path = _extract_video_path(val)
        if not path:
            return "No driving clip loaded yet. For webcam: click **Record**, then **Stop**, and wait ~1s for the clip preview before clicking Generate."
        return f"Driving clip ready: `{Path(path).name}`"

    def run_swap(
        ref_image: Image.Image | None,
        driving_video: Any,
        resolution_label: str,
        output_mode_label: str,
        preserve_audio: bool,
        compile_steady: bool,
        max_chunks: int,
        seed: int,
        progress=gr.Progress(track_tqdm=False),
    ):
        if ref_image is None:
            raise gr.Error("Please upload a reference character image first.")
        video_path = _extract_video_path(driving_video)
        if not video_path:
            raise gr.Error(
                "No driving video received yet. If recording from webcam, click Stop first "
                "and wait for the clip preview to finish uploading before clicking Generate."
            )

        res_key = resolution_label.split(" ", 1)[0]
        width, height = RESOLUTION_PRESETS.get(res_key, (engine.width, engine.height))
        output_mode = (
            "side_by_side" if output_mode_label == "Side-by-Side Comparison" else "replaced"
        )
        out_path = OUTPUT_DIR / f"loxi_{uuid.uuid4().hex}.mp4"
        progress(0.02, desc=f"Normalizing driving video ({width}×{height} @ 24 FPS)…")

        def _on_chunk(done: int, total: int, stats):
            frac = 0.05 + 0.90 * (done / max(total, 1))
            tag = "compiled" if stats.used_compiled_dit else "eager"
            progress(
                frac,
                desc=(
                    f"Chunk {done}/{total} ({tag}) · {stats.total_ms:.0f} ms "
                    f"({stats.fps:.1f} FPS)"
                ),
            )

        result = engine.process_video(
            ref_image=ref_image,
            video_path=video_path,
            output_path=out_path,
            width=width,
            height=height,
            target_fps=24,
            output_mode=output_mode,
            preserve_audio=bool(preserve_audio),
            compile_steady=bool(compile_steady),
            max_chunks=int(max_chunks) if max_chunks and int(max_chunks) > 0 else None,
            seed=int(seed),
            progress_cb=_on_chunk,
        )
        progress(1.0, desc="Done!")

        summary = (
            f"**Done!** Processed **{result.chunks_processed} chunks** "
            f"({result.frames_generated} frames @ {result.fps:.0f} FPS) in **{result.total_seconds:.2f}s**  \n"
            f"- Resolution: **{width}×{height}**  \n"
            f"- Average chunk time: **{result.mean_chunk_ms:.0f} ms**  \n"
            f"- Steady-state GPU throughput: **{result.steady_state_fps:.1f} FPS**  \n"
            f"- Engine: `{engine.gpu_name}` · BF16 + FlashAttention SDPA · Steady Compile=`{compile_steady}`"
        )
        return result.output_path, summary

    with gr.Blocks(title="Loxi-Edit on Modal B200", theme=gr.themes.Soft()) as demo:
        gr.Markdown(
            f"""
            # Loxi-Edit Character Swap Studio ({engine.gpu_name})
            **Real-time reference-guided character replacement** powered by `Soul-AILab/Loxi-Edit`
            on **{engine.gpu_name}** with full BF16 precision, steady-state `torch.compile`, and pipelined binary WebSocket streaming.

            > Open the full-screen **[Live Realtime Studio](/live)** (also embedded in Tab 2) for continuous low-latency webcam character replacement.
            """
        )

        with gr.Tabs():
            with gr.Tab("Record / Upload Clip (Gradio)"):
                gr.Markdown(
                    "> **Important — start videos with both hands in frame:** Keep **both hands clearly visible** during the first ~1 second of your recording/video (and use a half-body white-background reference image with hands visible) so Loxi-Edit locks in your character's hand skin tone."
                )
                with gr.Row():
                    with gr.Column(scale=1):
                        ref_img = gr.Image(
                            type="pil",
                            label="1. Reference Character Image (person, anime, or animal)",
                            height=280,
                        )
                        drv_vid = gr.Video(
                            sources=["webcam", "upload"],
                            format="mp4",
                            include_audio=True,
                            label="2. Driving Video (Record from webcam → click Stop, or upload MP4/WebM)",
                            height=300,
                        )
                        vid_status = gr.Markdown(
                            "No driving clip loaded yet. For webcam: click **Record**, then **Stop**, and wait ~1s for the clip preview before clicking Generate."
                        )
                        with gr.Row():
                            res_dd = gr.Dropdown(
                                choices=preset_choices,
                                value=default_preset,
                                label="4:3 Resolution Preset",
                            )
                            out_mode = gr.Radio(
                                choices=["Replaced Only", "Side-by-Side Comparison"],
                                value="Replaced Only",
                                label="Output Layout",
                            )
                        with gr.Row():
                            preserve_audio = gr.Checkbox(
                                value=True,
                                label="Preserve original audio",
                            )
                            compile_steady = gr.Checkbox(
                                value=True,
                                label="Steady-state compiled DiT (faster after chunk 5)",
                            )
                        with gr.Accordion("Advanced Settings", open=False):
                            max_chunks = gr.Slider(
                                minimum=0,
                                maximum=180,
                                value=0,
                                step=1,
                                label="Max Chunks (0 = full video; 6 chunks ≈ 1 second @ 24 FPS)",
                            )
                            seed = gr.Number(value=43, precision=0, label="Random Seed")

                        run_btn = gr.Button("Generate Character Swap", variant="primary", size="lg")

                    with gr.Column(scale=1):
                        out_vid = gr.Video(
                            label="Swapped Output Video",
                            autoplay=True,
                            height=480,
                        )
                        stats_md = gr.Markdown(
                            "Upload a reference character image and record/upload a driving clip to begin."
                        )

                drv_vid.change(
                    fn=_on_video_change,
                    inputs=[drv_vid],
                    outputs=[vid_status],
                )
                run_btn.click(
                    fn=run_swap,
                    inputs=[
                        ref_img,
                        drv_vid,
                        res_dd,
                        out_mode,
                        preserve_audio,
                        compile_steady,
                        max_chunks,
                        seed,
                    ],
                    outputs=[out_vid, stats_md],
                )

            with gr.Tab("Live Realtime Stream (Binary WebSocket)"):
                gr.Markdown(
                    """
                    ### Continuous Live Webcam Streaming + Live Browser Recording
                    Uses raw binary WebSocket frames with a 3-stage overlapped CPU/GPU pipeline,
                    4:3 resolution presets (`512×384`, `640×480`, `768×576`), and steady-state compiled DiT.

                    For best webcam permissions and full-screen layout, **[open `/live` in its own tab](/live)**.
                    """
                )
                gr.HTML(
                    """
                    <iframe
                      src="/live"
                      allow="camera; microphone; autoplay"
                      style="width:100%; height:820px; border:1px solid #252e42; border-radius:12px; background:#0b0e14;"
                    ></iframe>
                    """
                )

    return demo


def create_asgi_app(engine: Any) -> FastAPI:
    """Build the FastAPI ASGI app with REST API, Binary WebSocket Studio, and Gradio at `/`."""
    web_app = FastAPI(title="Loxi-Edit Modal B200")
    web_app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=False,
        allow_methods=["*"],
        allow_headers=["*"],
    )
    preview_clients: set[WebSocket] = set()

    async def _broadcast_preview(packet: bytes) -> None:
        if not preview_clients:
            return
        dead: List[WebSocket] = []
        for client in list(preview_clients):
            try:
                await client.send_bytes(packet)
            except Exception:
                dead.append(client)
        for client in dead:
            preview_clients.discard(client)

    @web_app.get("/api/health")
    def health():
        return {
            "status": "ready",
            "gpu": engine.gpu_name,
            "width": engine.width,
            "height": engine.height,
            "presets": {k: {"width": v[0], "height": v[1]} for k, v in RESOLUTION_PRESETS.items()},
            "compiled_resolutions": [
                f"{w}x{h}" for (w, h) in sorted(engine.compiled_resolutions)
            ],
            "use_fp8": engine.use_fp8,
            "use_sageattn": engine.use_sageattn,
            "compile_steady": engine.compile_steady,
            "warmed_up": engine.warmed_up,
        }

    @web_app.get("/live")
    def live_studio():
        html_path = STATIC_DIR / "live.html"
        if not html_path.is_file():
            raise HTTPException(status_code=404, detail="live.html not found")
        return FileResponse(html_path, media_type="text/html")

    @web_app.get("/preview")
    def obs_preview_page():
        html_path = STATIC_DIR / "preview.html"
        if not html_path.is_file():
            raise HTTPException(status_code=404, detail="preview.html not found")
        return FileResponse(html_path, media_type="text/html")

    @web_app.websocket("/ws/preview")
    async def ws_preview(websocket: WebSocket):
        """Read-only binary frame mirror for OBS Browser Source."""
        await websocket.accept()
        preview_clients.add(websocket)
        try:
            while True:
                await websocket.receive()
        except WebSocketDisconnect:
            pass
        finally:
            preview_clients.discard(websocket)

    @web_app.post("/api/swap")
    async def api_swap(
        image: UploadFile = File(...),
        video: UploadFile = File(...),
        width: int = Form(0),
        height: int = Form(0),
        output_mode: str = Form("replaced"),
        preserve_audio: bool = Form(True),
        compile_steady: bool = Form(True),
        max_chunks: int = Form(0),
        seed: int = Form(43),
    ):
        """Programmatic clip swap endpoint for external apps/frontends."""
        if output_mode not in {"replaced", "side_by_side"}:
            raise HTTPException(status_code=400, detail="output_mode must be 'replaced' or 'side_by_side'")

        img_bytes = await image.read()
        vid_bytes = await video.read()
        if not img_bytes or not vid_bytes:
            raise HTTPException(status_code=400, detail="Both image and video files must be non-empty")

        pil_img = Image.open(io.BytesIO(img_bytes)).convert("RGB")
        job_id = uuid.uuid4().hex
        in_vid = OUTPUT_DIR / f"in_{job_id}.bin"
        out_vid = OUTPUT_DIR / f"out_{job_id}.mp4"
        in_vid.write_bytes(vid_bytes)

        try:
            await asyncio.to_thread(
                engine.process_video,
                pil_img,
                in_vid,
                out_vid,
                width=width if width > 0 else None,
                height=height if height > 0 else None,
                output_mode=output_mode,
                preserve_audio=preserve_audio,
                compile_steady=compile_steady,
                max_chunks=max_chunks if max_chunks > 0 else None,
                seed=seed,
            )
        finally:
            in_vid.unlink(missing_ok=True)

        return FileResponse(out_vid, media_type="video/mp4", filename=f"loxi_swap_{job_id}.mp4")

    @web_app.websocket("/ws/stream")
    async def ws_stream(websocket: WebSocket):
        """Pipelined real-time character replacement WebSocket (binary + JSON fallback)."""
        await websocket.accept()
        lock_acquired = False
        jpeg_quality = 82

        try:
            init_msg = await websocket.receive_json()
            if init_msg.get("type") != "init" or not init_msg.get("image"):
                await websocket.send_json(
                    {"type": "error", "message": "Expected initial 'init' message with 'image'."}
                )
                await websocket.close()
                return

            ref_pil = _decode_b64_image_to_pil(init_msg["image"])
            seed = int(init_msg.get("seed", 43))
            jpeg_quality = max(40, min(95, int(init_msg.get("output_quality", init_msg.get("jpeg_quality", 78)))))
            out_fmt = "webp" if str(init_msg.get("output_format", "jpeg")).lower() == "webp" else "jpeg"
            req_w = int(init_msg.get("width", engine.width))
            req_h = int(init_msg.get("height", engine.height))
            req_compile = bool(init_msg.get("compile_steady", engine.compile_steady))

            if req_w % 16 != 0 or req_h % 16 != 0 or req_w < 256 or req_h < 256 or req_w > 1280 or req_h > 1024:
                await websocket.send_json(
                    {"type": "error", "message": f"Invalid resolution {req_w}x{req_h} (must be mod-16, width<=1280, height<=1024)."}
                )
                await websocket.close()
                return

            lock_acquired = await asyncio.to_thread(engine.lock.acquire, True, 15.0)
            if not lock_acquired:
                await websocket.send_json(
                    {"type": "error", "message": "GPU is currently busy with another session. Please retry shortly."}
                )
                await websocket.close()
                return

            await asyncio.to_thread(
                engine.start_session,
                ref_pil,
                seed,
                req_w,
                req_h,
                req_compile,
            )
            await websocket.send_json(
                {
                    "type": "ready",
                    "width": engine.width,
                    "height": engine.height,
                    "initial_frames": 5,
                    "chunk_frames": 4,
                    "binary": True,
                    "compile_steady": req_compile,
                    "compiled_ready": (engine.width, engine.height) in engine.compiled_resolutions,
                }
            )

            # 3-stage overlapped pipeline:
            #   Stage 1 (recv_decode): receives binary WS chunks & parallel-decodes JPEGs on CPU
            #   Stage 2 (gpu_worker):  runs VAE+DiT+VAE on H100 with zero wait for encode/send
            #   Stage 3 (encode_send): parallel-encodes output JPEGs on CPU & sends binary WS packet
            decoded_q: asyncio.Queue = asyncio.Queue(maxsize=5)
            encoded_q: asyncio.Queue = asyncio.Queue(maxsize=5)
            stop_sentinel = object()

            async def recv_decode_worker():
                try:
                    while True:
                        raw_msg = await websocket.receive()
                        if raw_msg["type"] == "websocket.disconnect":
                            break
                        if raw_msg.get("bytes") is not None:
                            seq_id, jpeg_slices = _parse_c2s_binary_chunk(raw_msg["bytes"])
                            frames_rgb = await _decode_batch_parallel(jpeg_slices)
                            await decoded_q.put(("binary", seq_id, frames_rgb))
                        elif raw_msg.get("text") is not None:
                            msg = json.loads(raw_msg["text"])
                            mtype = msg.get("type")
                            if mtype == "stop":
                                break
                            if mtype == "chunk":
                                raw_frames = [base64.b64decode(f) for f in (msg.get("frames") or [])]
                                frames_rgb = await _decode_batch_parallel(raw_frames)
                                await decoded_q.put(("json", 0, frames_rgb))
                finally:
                    await decoded_q.put(stop_sentinel)

            async def gpu_worker():
                try:
                    while True:
                        item = await decoded_q.get()
                        if item is stop_sentinel:
                            break
                        mode, seq_id, frames_rgb = item
                        out_frames, stats = await asyncio.to_thread(engine.step_frames, frames_rgb)
                        await encoded_q.put((mode, seq_id, out_frames, stats))
                finally:
                    await encoded_q.put(stop_sentinel)

            async def encode_send_worker():
                while True:
                    item = await encoded_q.get()
                    if item is stop_sentinel:
                        break
                    mode, seq_id, out_frames, stats = item
                    jpeg_blobs = await _encode_batch_parallel(out_frames, jpeg_quality, out_fmt)
                    if mode == "binary":
                        packet = _pack_s2c_binary_chunk(seq_id, stats, jpeg_blobs, is_webp=(out_fmt == "webp"))
                        await websocket.send_bytes(packet)
                        if preview_clients:
                            asyncio.create_task(_broadcast_preview(packet))
                    else:
                        await websocket.send_json(
                            {
                                "type": "frames",
                                "frames": [base64.b64encode(b).decode("ascii") for b in jpeg_blobs],
                                "stats": {
                                    "chunk_id": stats.chunk_id,
                                    "num_frames": stats.num_frames,
                                    "encode_ms": round(stats.encode_ms, 2),
                                    "dit_ms": round(stats.dit_ms, 2),
                                    "decode_ms": round(stats.decode_ms, 2),
                                    "total_ms": round(stats.total_ms, 2),
                                    "fps": round(stats.fps, 2),
                                    "used_compiled_dit": stats.used_compiled_dit,
                                },
                            }
                        )

            tasks = [
                asyncio.create_task(recv_decode_worker()),
                asyncio.create_task(gpu_worker()),
                asyncio.create_task(encode_send_worker()),
            ]
            done, pending = await asyncio.wait(tasks, return_when=asyncio.FIRST_EXCEPTION)
            for t in pending:
                t.cancel()
            await asyncio.gather(*pending, return_exceptions=True)
            for t in done:
                exc = t.exception()
                if exc is not None and not isinstance(exc, (WebSocketDisconnect, asyncio.CancelledError)):
                    raise exc

        except WebSocketDisconnect:
            logger.info("Live stream client disconnected.")
        except Exception as exc:
            logger.exception("WebSocket streaming error")
            try:
                await websocket.send_json({"type": "error", "message": str(exc)})
            except Exception:
                pass
        finally:
            if lock_acquired:
                try:
                    await asyncio.to_thread(engine.end_session)
                finally:
                    engine.lock.release()

    demo = build_gradio_blocks(engine)
    demo.queue(default_concurrency_limit=1)
    gr.mount_gradio_app(web_app, demo, path="/")
    return web_app
