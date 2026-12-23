"""Streaming-first Loxi-Edit inference engine optimized for NVIDIA H100 GPUs.

Features:
- Native Hopper BF16 Tensor Cores + PyTorch FlashAttention SDPA (verified lossless
  and faster than eager vLLM FP8 on H100; SageAttention sm_90a disabled by default).
- Instant 4:3 (and arbitrary mod-16) resolution switching without reloading weights:
    * 512x384 (Fast Real-Time)
    * 640x480 (Balanced Real-Time)
    * 768x576 (High Quality)
- Selective steady-state `torch.compile` (Inductor, dynamic=False) ONLY for
  `start_idx >= 6` (2 static graphs per resolution instead of 10), keeping startup
  fast while accelerating 95%+ of a live stream.
- Constant-memory rolling KV-cache streaming API:
    * start_session(ref_image, seed=43, width=None, height=None, compile_steady=True)
    * step_frames(frames_rgb) -> (list[np.ndarray], ChunkStats)
    * end_session()
- High-level process_video(...) built directly on top of the streaming API.
"""

from __future__ import annotations

import logging
import os
import subprocess
import sys
import tempfile
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

import cv2
import numpy as np
from PIL import Image, ImageOps

logger = logging.getLogger("loxi-engine")
if not logging.getLogger().handlers:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )

RESOLUTION_PRESETS: Dict[str, Tuple[int, int]] = {
    "640x368": (640, 368),
    "768x432": (768, 432),
    "832x480": (832, 480),
    "1024x576": (1024, 576),
    "512x384": (512, 384),
    "640x480": (640, 480),
    "768x576": (768, 576),
}


def _ensure_loxi_repo_on_path(repo_dir: str | Path) -> Path:
    path = Path(repo_dir).expanduser().resolve()
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))
    return path


def center_rescale_crop_keep_ratio(
    image: Image.Image | np.ndarray,
    target_size: Tuple[int, int] | int,
    mode: str = "crop",
    fill_color: Tuple[int, int, int] = (255, 255, 255),
) -> Image.Image:
    """Match official Loxi-Edit image/frame resizing (pad for reference, crop for driving)."""
    if isinstance(image, np.ndarray):
        image = Image.fromarray(image)
    if isinstance(target_size, int):
        target_h = target_w = target_size
    else:
        target_h, target_w = target_size
    w, h = image.size
    if mode == "crop":
        scale = max(target_w / w, target_h / h)
        new_w = int(round(w * scale))
        new_h = int(round(h * scale))
        image = image.resize((new_w, new_h), resample=Image.BICUBIC)
        left = (new_w - target_w) // 2
        top = (new_h - target_h) // 2
        return image.crop((left, top, left + target_w, top + target_h))
    if mode == "pad":
        scale = min(target_w / w, target_h / h)
        new_w = int(round(w * scale))
        new_h = int(round(h * scale))
        resized = image.resize((new_w, new_h), resample=Image.BICUBIC)
        mode_str = image.mode if image.mode in ("RGB", "RGBA") else "RGB"
        canvas = Image.new(mode_str, (target_w, target_h), fill_color)
        paste_x = (target_w - new_w) // 2
        paste_y = (target_h - new_h) // 2
        canvas.paste(
            resized,
            (paste_x, paste_y),
            mask=resized if resized.mode == "RGBA" else None,
        )
        return canvas.convert("RGB")
    raise ValueError(f"Unsupported mode: {mode!r}; expected 'crop' or 'pad'")


@dataclass
class ChunkStats:
    chunk_id: int
    num_frames: int
    encode_ms: float
    dit_ms: float
    decode_ms: float
    total_ms: float
    used_compiled_dit: bool = False

    @property
    def fps(self) -> float:
        return (self.num_frames / (self.total_ms / 1000.0)) if self.total_ms > 0 else 0.0


@dataclass
class VideoResult:
    output_path: str
    chunks_processed: int
    frames_generated: int
    fps: float
    total_seconds: float
    mean_chunk_ms: float
    steady_state_fps: float


class LoxiEditEngine:
    """Single-GPU H100 resident streaming engine for Loxi-Edit."""

    def __init__(
        self,
        ckpt_dir: str | Path,
        repo_dir: str | Path = "/opt/loxi-edit",
        height: int = 480,
        width: int = 640,
        use_fp8: bool = False,
        use_sageattn: bool = False,
        fuse_qkv: bool = True,
        compile_steady: bool = True,
        on_compile_complete: Optional[Callable[[], None]] = None,
    ) -> None:
        if height % 16 != 0 or width % 16 != 0:
            raise ValueError(f"height ({height}) and width ({width}) must be multiples of 16")

        self.repo_dir = _ensure_loxi_repo_on_path(repo_dir)
        self.ckpt_dir = Path(ckpt_dir).expanduser().resolve()
        self.height = height
        self.width = width
        self.use_fp8 = use_fp8
        self.fuse_qkv = fuse_qkv
        self.compile_steady = compile_steady
        self._on_compile_complete = on_compile_complete
        self.lock = threading.Lock()
        self.warmed_up = False
        self.compiled_resolutions: set[Tuple[int, int]] = set()

        os.environ["USE_TRT_ENCODER"] = "0"
        os.environ["USE_TRT_DECODER"] = "0"

        import torch
        from torchvision import transforms

        self.torch = torch
        self._transforms = transforms
        self.device = torch.device("cuda")
        self.gpu_name = (
            torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
        )

        # Import Loxi-Edit modules after path setup
        from lightvae.vae import WanVAE
        import wan.modules.model_loxiedit as model_loxiedit
        from wan.modules.model_loxiedit import WanModel

        # Explicitly control SageAttention (H100 sm_90a kernel in v2.2.0 can NaN;
        # PyTorch native H100 FlashAttention SDPA is both clean and fast).
        model_loxiedit.USE_SAGEATTN = bool(use_sageattn and model_loxiedit.USE_SAGEATTN)
        self.use_sageattn = bool(model_loxiedit.USE_SAGEATTN)
        logger.info(
            "Loading Loxi-Edit on %s | default=%dx%d | FP8=%s | SageAttn=%s | compile_steady=%s",
            self.gpu_name,
            self.width,
            self.height,
            self.use_fp8,
            self.use_sageattn,
            self.compile_steady,
        )

        torch.backends.cudnn.benchmark = True
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = True
        torch.backends.cudnn.allow_tf32 = True
        torch._dynamo.config.cache_size_limit = 64

        self.high_noise = WanModel.from_pretrained(
            str(self.ckpt_dir / "high_noise_model"),
            torch_dtype=torch.bfloat16,
        ).to(self.device, dtype=torch.bfloat16)
        self.high_noise.freqs = self.high_noise.freqs.to(self.device)

        self.low_noise = WanModel.from_pretrained(
            str(self.ckpt_dir / "low_noise_model"),
            torch_dtype=torch.bfloat16,
        ).to(self.device, dtype=torch.bfloat16)
        self.low_noise.freqs = self.low_noise.freqs.to(self.device)

        self.vae = WanVAE(
            vae_path=str(self.ckpt_dir / "Wan2.1_VAE.pth"),
            device="cuda",
            dtype=torch.bfloat16,
            use_lightvae=False,
        )
        self.vae.model = self.vae.model.to(self.device, dtype=torch.bfloat16)

        for model in (self.high_noise, self.low_noise, self.vae.model):
            for param in model.parameters():
                param.requires_grad = False
            model.eval()

        if self.fuse_qkv:
            for model in (self.high_noise, self.low_noise):
                for block in model.blocks:
                    block.self_attn.fuse_qkv()
            logger.info("Fused self-attention QKV projections.")

        if self.use_fp8:
            from fp8_gemm import FP8GemmOptions, enable_fp8_gemm

            def _filter_blocks(name: str, _module) -> bool:
                return "blocks." in name

            self.high_noise = enable_fp8_gemm(
                self.high_noise,
                options=FP8GemmOptions(),
                module_filter=_filter_blocks,
            )
            self.low_noise = enable_fp8_gemm(
                self.low_noise,
                options=FP8GemmOptions(),
                module_filter=_filter_blocks,
            )
            logger.info("Enabled vLLM W8A8 FP8 GEMM for DiT blocks.")

        # Per-resolution compiled steady-state DiT wrappers: (width, height) -> (high_c, low_c)
        self._compiled_steady_map: Dict[Tuple[int, int], Tuple[object, object]] = {}

        replace_npz = self.repo_dir / "replace.npz"
        if not replace_npz.is_file():
            raise FileNotFoundError(f"Missing replace.npz at {replace_npz}")
        self.context = torch.from_numpy(np.load(str(replace_npz))["context"]).to(
            self.device, torch.bfloat16
        )

        # Precompute 4-step diffusion schedule (Python floats prevent CUDA syncs in loop)
        self.timestep_values = (1000.0, 937.5, 833.3333, 625.0, 0.0)
        self.timesteps = [
            torch.tensor([t], device=self.device, dtype=torch.float32)
            for t in self.timestep_values
        ]

        # Base RoPE tables kept on GPU for fast resolution reconfiguration
        self._base_visual_id_freqs = (
            self.low_noise.visual_id_freqs.clone().detach().to(self.device)
        )
        self._base_freqs = self.low_noise.freqs.clone().detach().to(self.device)

        # Resolution-dependent buffers (allocated via configure_resolution)
        self.kv_cache = None
        self.frame_len = 0
        self.freqs = None
        self.freqs_ref = None
        self.freqs_img = None
        self._ref_transform = None

        self.configure_resolution(width, height)

        # Active streaming session state (guarded by self.lock)
        self._session_active = False
        self._session_compile_steady = self.compile_steady
        self._ref_latent = None
        self._chunk_id = 0
        self._qk_freqs = None

        torch.cuda.empty_cache()

    def configure_resolution(self, width: int, height: int) -> None:
        """Reconfigure KV cache and RoPE tables for a new (W, H) without reloading weights.

        Caller must hold self.lock (except during __init__).
        """
        width, height = int(width), int(height)
        if height % 16 != 0 or width % 16 != 0:
            raise ValueError(f"Resolution {width}x{height} must be multiples of 16")

        if self.kv_cache is not None and self.width == width and self.height == height:
            return

        torch = self.torch
        self.width = width
        self.height = height

        # Free old KV cache first
        self.kv_cache = None
        h_tok, w_tok = self.height // 16, self.width // 16
        self.frame_len = h_tok * w_tok

        self.kv_cache = {
            i: {
                layer_id: {
                    "k": torch.zeros(
                        [1, self.frame_len * 8, 12, 128],
                        dtype=torch.bfloat16,
                        device=self.device,
                    ),
                    "v": torch.zeros(
                        [1, self.frame_len * 8, 12, 128],
                        dtype=torch.bfloat16,
                        device=self.device,
                    ),
                }
                for layer_id in range(30)
            }
            for i in range(len(self.timesteps) - 1)
        }

        c = 128 // 2
        freqs = self._base_freqs.split([c - 2 * (c // 3), c // 3, c // 3], dim=1)
        freqs = torch.cat(
            [
                freqs[0][:6].view(6, 1, 1, -1).expand(6, h_tok, w_tok, -1),
                freqs[1][:h_tok].view(1, h_tok, 1, -1).expand(6, h_tok, w_tok, -1),
                freqs[2][:w_tok].view(1, 1, w_tok, -1).expand(6, h_tok, w_tok, -1),
            ],
            dim=-1,
        ).reshape(6 * h_tok * w_tok, 1, -1)
        self.freqs = freqs
        self.freqs_ref = freqs * self._base_visual_id_freqs[1:2].view(1, 1, -1)
        self.freqs_img = (
            freqs[: self.frame_len] * self._base_visual_id_freqs[2:3].view(1, 1, -1)
        )

        self._ref_transform = self._transforms.Compose(
            [
                self._transforms.Lambda(
                    lambda pil_img: center_rescale_crop_keep_ratio(
                        pil_img, (self.height, self.width), mode="pad"
                    )
                ),
                self._transforms.ToTensor(),
                self._transforms.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5]),
            ]
        )
        logger.info("Configured engine resolution to %dx%d (frame_len=%d)", width, height, self.frame_len)

    def _get_steady_models(self):
        """Return compiled steady-state (high, low) DiT pair for current resolution."""
        key = (self.width, self.height)
        pair = self._compiled_steady_map.get(key)
        if pair is None:
            logger.info("Creating steady-state torch.compile graphs for %dx%d...", self.width, self.height)
            high_c = self.torch.compile(
                self.high_noise, backend="inductor", dynamic=False
            )
            low_c = self.torch.compile(
                self.low_noise, backend="inductor", dynamic=False
            )
            pair = (high_c, low_c)
            self._compiled_steady_map[key] = pair
        return pair

    def _reset_caches(self) -> None:
        self.vae.model.clear_cache()
        for step_cache in self.kv_cache.values():
            for layer_cache in step_cache.values():
                layer_cache["k"].zero_()
                layer_cache["v"].zero_()

    def _frames_to_tensor(self, frames_rgb: List[np.ndarray]) -> "torch.Tensor":
        """Convert list of HxWx3 uint8 RGB frames -> [1, 3, T, H, W] bfloat16 in [-1, 1]."""
        torch = self.torch
        F = torch.nn.functional
        first_h, first_w = frames_rgb[0].shape[:2]
        same_shape = all(f.shape[0] == first_h and f.shape[1] == first_w for f in frames_rgb)

        if same_shape:
            arr = np.stack(frames_rgb, axis=0)  # [T, H_in, W_in, 3]
            t_bchw = (
                torch.from_numpy(arr)
                .to(device=self.device, dtype=torch.bfloat16, non_blocking=True)
                .permute(0, 3, 1, 2)
            )
            if first_h != self.height or first_w != self.width:
                # Aspect-preserving center-crop + GPU bilinear resize (<0.1 ms on B200)
                src_ar = first_w / first_h
                dst_ar = self.width / self.height
                if abs(src_ar - dst_ar) > 0.02:
                    if src_ar > dst_ar:
                        crop_w = int(round(first_h * dst_ar))
                        x0 = max(0, (first_w - crop_w) // 2)
                        t_bchw = t_bchw[:, :, :, x0 : x0 + crop_w]
                    else:
                        crop_h = int(round(first_w / dst_ar))
                        y0 = max(0, (first_h - crop_h) // 2)
                        t_bchw = t_bchw[:, :, y0 : y0 + crop_h, :]
                t_bchw = F.interpolate(
                    t_bchw,
                    size=(self.height, self.width),
                    mode="bilinear",
                    align_corners=False,
                )
            tensor = t_bchw.permute(1, 0, 2, 3).unsqueeze(0).contiguous()
        else:
            processed = [
                np.asarray(
                    center_rescale_crop_keep_ratio(f, (self.height, self.width), mode="crop"),
                    dtype=np.uint8,
                )
                if (f.shape[0] != self.height or f.shape[1] != self.width)
                else f
                for f in frames_rgb
            ]
            arr = np.stack(processed, axis=0)
            tensor = (
                torch.from_numpy(arr)
                .to(device=self.device, dtype=torch.bfloat16, non_blocking=True)
                .permute(3, 0, 1, 2)
                .unsqueeze(0)
            )

        tensor = tensor.mul_(2.0 / 255.0).sub_(1.0)
        return tensor

    def _encode_cond_chunk(self, raw_chunk: "torch.Tensor") -> "torch.Tensor":
        """Encode 1 frame (latent 0) or 4 frames (latent >= 1) via cached causal VAE."""
        self.vae.model._enc_conv_idx = [0]
        h = self.vae.model.encoder(
            raw_chunk,
            feat_cache=self.vae.model._enc_feat_map,
            feat_idx=self.vae.model._enc_conv_idx,
        )
        mu, _ = self.vae.model.conv1(h).chunk(2, dim=1)
        scale0 = self.vae.scale[0].view(1, self.vae.model.z_dim, 1, 1, 1)
        scale1 = self.vae.scale[1].view(1, self.vae.model.z_dim, 1, 1, 1)
        mu = (mu - scale0) * scale1
        return mu.squeeze(0)  # [16, 1, h, w]

    def _decode_gen_latent(self, latent_chunk: "torch.Tensor") -> "torch.Tensor":
        """Decode [16, f, h, w] latent chunk via cached causal VAE -> [3, T_out, H, W]."""
        torch = self.torch
        z = latent_chunk.unsqueeze(0)  # [1, 16, f, h, w]
        scale0 = self.vae.scale[0].view(1, self.vae.model.z_dim, 1, 1, 1)
        scale1 = self.vae.scale[1].view(1, self.vae.model.z_dim, 1, 1, 1)
        z = z / scale1 + scale0
        x = self.vae.model.conv2(z)

        decoded_chunks = []
        for decode_i in range(x.shape[2]):
            self.vae.model._conv_idx = [0]
            decoded = self.vae.model.decoder(
                x[:, :, decode_i : decode_i + 1, :, :],
                feat_cache=self.vae.model._feat_map,
                feat_idx=self.vae.model._conv_idx,
            )
            decoded_chunks.append(decoded)
        decoded_chunk = torch.cat(decoded_chunks, dim=2).clamp_(-1, 1)
        return decoded_chunk.squeeze(0)  # [3, T_out, H, W]

    def start_session(
        self,
        ref_image: Image.Image | str | Path,
        seed: int = 43,
        width: Optional[int] = None,
        height: Optional[int] = None,
        compile_steady: Optional[bool] = None,
    ) -> None:
        """Initialize a new streaming character-swap session (caller must hold self.lock)."""
        torch = self.torch
        if width is not None and height is not None:
            self.configure_resolution(width, height)

        if isinstance(ref_image, (str, Path)):
            with Image.open(ref_image) as img:
                pil_img = ImageOps.exif_transpose(img).convert("RGB")
        else:
            pil_img = ImageOps.exif_transpose(ref_image).convert("RGB")

        self._session_compile_steady = (
            self.compile_steady if compile_steady is None else bool(compile_steady)
        )

        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            torch.manual_seed(int(seed))
            self._reset_caches()
            cond_image = (
                self._ref_transform(pil_img)
                .unsqueeze(1)
                .unsqueeze(0)
                .to(self.device, dtype=torch.bfloat16)
            )
            self._ref_latent = self.vae.encode(cond_image).to(self.device)
            # Clear encode cache after encoding standalone reference image so
            # driving video stream starts cleanly at latent_idx 0.
            self.vae.model.clear_cache()
            self._chunk_id = 0
            self._qk_freqs = None
            self._session_active = True

    def step_frames(
        self, frames_rgb: List[np.ndarray]
    ) -> Tuple[List[np.ndarray], ChunkStats]:
        """Run one streaming diffusion chunk.

        - Chunk 0 requires exactly 5 RGB frames -> returns 5 replaced RGB frames.
        - Chunk >= 1 requires exactly 4 RGB frames -> returns 4 replaced RGB frames.
        - Chunks 0..4 (start_idx < 6) run eager; chunks 5+ (start_idx >= 6) use the
          compiled steady-state DiT graphs when compile_steady is enabled.
        Caller must hold self.lock and have called start_session(...).
        """
        if not self._session_active:
            raise RuntimeError("No active streaming session; call start_session() first.")

        torch = self.torch
        chunk_id = self._chunk_id
        expected = 5 if chunk_id == 0 else 4
        if len(frames_rgb) != expected:
            raise ValueError(
                f"Chunk {chunk_id} expects {expected} RGB frames, got {len(frames_rgb)}"
            )

        t0 = time.perf_counter()
        use_compiled_now = False
        newly_compiled = False

        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            start_idx = 0 if chunk_id == 0 else chunk_id + 1
            f = 2 if start_idx == 0 else 1

            raw_tensor = self._frames_to_tensor(frames_rgb)
            if start_idx == 0:
                lat0 = self._encode_cond_chunk(raw_tensor[:, :, :1, :, :])
                lat1 = self._encode_cond_chunk(raw_tensor[:, :, 1:5, :, :])
                cond_latent_chunk = torch.cat([lat0, lat1], dim=1)
            else:
                cond_latent_chunk = self._encode_cond_chunk(raw_tensor)

            noise = torch.randn(
                16,
                f,
                self.height // 8,
                self.width // 8,
                dtype=torch.bfloat16,
                device=self.device,
            )
            latent = noise

            if start_idx == 0:
                input_tensor = torch.cat(
                    [self._ref_latent, noise, cond_latent_chunk], dim=1
                )
                freqs_k = torch.cat(
                    [
                        self.freqs_img,
                        self.freqs[start_idx * self.frame_len : (start_idx + f) * self.frame_len],
                        self.freqs_ref[start_idx * self.frame_len : (start_idx + f) * self.frame_len],
                    ],
                    dim=0,
                )
                self._qk_freqs = {"q": freqs_k, "k": freqs_k}
            else:
                input_tensor = torch.cat([noise, cond_latent_chunk], dim=1)
                if start_idx <= 5:
                    rope_idx = min(start_idx, 5)
                    freqs_q = torch.cat(
                        [
                            self.freqs[rope_idx * self.frame_len : (rope_idx + f) * self.frame_len],
                            self.freqs_ref[rope_idx * self.frame_len : (rope_idx + f) * self.frame_len],
                        ],
                        dim=0,
                    )
                    freqs_k = torch.cat(
                        [
                            self.freqs_img,
                            self.freqs[: (rope_idx + f) * self.frame_len],
                            self.freqs_ref[rope_idx * self.frame_len : (rope_idx + f) * self.frame_len],
                        ],
                        dim=0,
                    )
                    self._qk_freqs = {"q": freqs_q, "k": freqs_k}

            torch.cuda.synchronize()
            t1 = time.perf_counter()

            # Select eager vs steady-state compiled DiT (start_idx >= 6 has static shapes)
            if self._session_compile_steady and start_idx >= 6:
                res_key = (self.width, self.height)
                newly_compiled = res_key not in self.compiled_resolutions
                high_model, low_model = self._get_steady_models()
                use_compiled_now = True
            else:
                high_model, low_model = self.high_noise, self.low_noise

            stage_copy_start = self.frame_len * 2
            for i in range(len(self.timesteps) - 1):
                timestep = self.timesteps[i]
                t_val = self.timestep_values[i]
                next_sigma = self.timestep_values[i + 1] / 1000.0
                model = high_model if t_val >= 834.0 else low_model
                if chunk_id == 0:
                    input_tensor[:, 1 : 1 + latent.size(1)].copy_(latent)
                else:
                    input_tensor[:, : latent.size(1)].copy_(latent)

                noise_pred = model(
                    x=input_tensor.unsqueeze(0),
                    t=timestep,
                    context=self.context,
                    start_idx=min(start_idx, 6),
                    qk_freqs=self._qk_freqs,
                    kv_cache=self.kv_cache[i],
                )[0]

                # Stage-Local Forcing KV propagation (matches eval_loxi_edit.py lines 394-398)
                if i in (1, 3):
                    for layer_id, cache in self.kv_cache[i].items():
                        for key in ("k", "v"):
                            self.kv_cache[i - 1][layer_id][key][:, stage_copy_start:].copy_(
                                cache[key][:, stage_copy_start:]
                            )

                noise_pred = (
                    noise_pred[:, 1 : 1 + latent.size(1)]
                    if start_idx == 0
                    else noise_pred[:, : latent.size(1)]
                )
                x0_pred = latent + (-noise_pred) * (t_val / 1000.0)
                if next_sigma > 0.0:
                    latent = (1.0 - next_sigma) * x0_pred + torch.randn_like(x0_pred) * next_sigma
                else:
                    latent = x0_pred

            torch.cuda.synchronize()
            t2 = time.perf_counter()

            decoded = self._decode_gen_latent(latent)  # [3, T_out, H, W] in [-1, 1]
            out_u8 = (
                ((decoded.float() + 1.0) * 127.5)
                .clamp_(0, 255)
                .to(torch.uint8)
                .permute(1, 2, 3, 0)
                .cpu()
                .numpy()
            )
            torch.cuda.synchronize()
            t3 = time.perf_counter()

        if newly_compiled:
            self.compiled_resolutions.add((self.width, self.height))
            logger.info(
                "Steady-state DiT compiled for %dx%d in %.1fs",
                self.width,
                self.height,
                (t2 - t1),
            )
            if self._on_compile_complete is not None:
                try:
                    self._on_compile_complete()
                except Exception as exc:
                    logger.warning("on_compile_complete callback failed: %s", exc)

        self._chunk_id += 1
        out_frames = [np.ascontiguousarray(out_u8[idx]) for idx in range(out_u8.shape[0])]
        stats = ChunkStats(
            chunk_id=chunk_id,
            num_frames=len(out_frames),
            encode_ms=(t1 - t0) * 1000.0,
            dit_ms=(t2 - t1) * 1000.0,
            decode_ms=(t3 - t2) * 1000.0,
            total_ms=(t3 - t0) * 1000.0,
            used_compiled_dit=use_compiled_now,
        )
        return out_frames, stats

    def end_session(self) -> None:
        """Clear session buffers after streaming ends (caller must hold self.lock)."""
        self._session_active = False
        self._ref_latent = None
        self._qk_freqs = None
        self._chunk_id = 0
        self.vae.model.clear_cache()
        self.torch.cuda.empty_cache()

    def warmup(self, resolutions: Optional[List[Tuple[int, int]]] = None) -> float:
        """Warm up Triton RoPE, cuDNN, and (if compile_steady=True) steady-state DiT graphs.

        Running 7 chunks reaches start_idx=6 (chunk 5) and verifies steady-state chunk 6.
        """
        t0 = time.perf_counter()
        targets = resolutions or [(self.width, self.height)]
        orig_w, orig_h = self.width, self.height
        with self.lock:
            for (w, h) in targets:
                dummy_ref = Image.new("RGB", (w, h), (128, 128, 128))
                dummy_frame = np.full((h, w, 3), 128, dtype=np.uint8)
                n_chunks = 7 if self.compile_steady else 2
                try:
                    self.start_session(
                        dummy_ref,
                        seed=43,
                        width=w,
                        height=h,
                        compile_steady=self.compile_steady,
                    )
                    for chunk_idx in range(n_chunks):
                        n_in = 5 if chunk_idx == 0 else 4
                        _, st = self.step_frames([dummy_frame] * n_in)
                        logger.info(
                            "Warmup %dx%d chunk %d/%d (compiled=%s): %.1f ms (%.1f FPS)",
                            w,
                            h,
                            chunk_idx + 1,
                            n_chunks,
                            st.used_compiled_dit,
                            st.total_ms,
                            st.fps,
                        )
                finally:
                    self.end_session()
            self.configure_resolution(orig_w, orig_h)
            self.warmed_up = True
        elapsed = time.perf_counter() - t0
        logger.info("Engine warmup finished in %.1fs", elapsed)
        return elapsed

    def process_video(
        self,
        ref_image: Image.Image | str | Path,
        video_path: str | Path,
        output_path: str | Path,
        *,
        width: Optional[int] = None,
        height: Optional[int] = None,
        target_fps: int = 24,
        output_mode: str = "replaced",
        preserve_audio: bool = True,
        max_chunks: Optional[int] = None,
        seed: int = 43,
        compile_steady: Optional[bool] = None,
        progress_cb: Optional[Callable[[int, int, ChunkStats], None]] = None,
    ) -> VideoResult:
        """Process a recorded/uploaded driving video through the streaming chunk engine."""
        video_path = Path(video_path)
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        use_w = int(width) if width is not None else self.width
        use_h = int(height) if height is not None else self.height

        with tempfile.TemporaryDirectory(prefix="loxi_job_") as tmpdir:
            tmp = Path(tmpdir)
            norm_video = tmp / "driving_norm.mp4"
            raw_out = tmp / "raw_out.mp4"

            # Normalize browser WebM / mobile MP4 to CFR target_fps + center-crop to WxH
            vf = (
                f"fps={target_fps},"
                f"scale={use_w}:{use_h}:force_original_aspect_ratio=increase,"
                f"crop={use_w}:{use_h}"
            )
            _run_ffmpeg(
                [
                    "ffmpeg",
                    "-nostdin",
                    "-y",
                    "-i",
                    str(video_path),
                    "-vf",
                    vf,
                    "-c:v",
                    "libx264",
                    "-preset",
                    "veryfast",
                    "-crf",
                    "18",
                    "-pix_fmt",
                    "yuv420p",
                    "-an",
                    str(norm_video),
                ]
            )

            cap = cv2.VideoCapture(str(norm_video))
            frames_rgb: List[np.ndarray] = []
            try:
                while True:
                    ok, frame_bgr = cap.read()
                    if not ok:
                        break
                    frames_rgb.append(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB))
            finally:
                cap.release()

            if len(frames_rgb) < 5:
                raise ValueError(
                    f"Driving video must have at least 5 frames at {target_fps} FPS "
                    f"(got {len(frames_rgb)} frames)."
                )

            total_latents = 1 + (len(frames_rgb) - 1) // 4
            n_chunks = total_latents - 1
            if max_chunks is not None and max_chunks > 0:
                n_chunks = min(n_chunks, int(max_chunks))

            out_w = use_w * 2 if output_mode == "side_by_side" else use_w
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            writer = cv2.VideoWriter(str(raw_out), fourcc, float(target_fps), (out_w, use_h))

            chunk_times: List[float] = []
            frames_written = 0
            t_start = time.perf_counter()

            with self.lock:
                try:
                    self.start_session(
                        ref_image,
                        seed=seed,
                        width=use_w,
                        height=use_h,
                        compile_steady=compile_steady,
                    )
                    cursor = 0
                    for chunk_id in range(n_chunks):
                        n_in = 5 if chunk_id == 0 else 4
                        driving_batch = frames_rgb[cursor : cursor + n_in]
                        cursor += n_in
                        gen_batch, stats = self.step_frames(driving_batch)
                        chunk_times.append(stats.total_ms)

                        for drv_f, gen_f in zip(driving_batch, gen_batch):
                            if output_mode == "side_by_side":
                                combined = np.concatenate([drv_f, gen_f], axis=1)
                                writer.write(cv2.cvtColor(combined, cv2.COLOR_RGB2BGR))
                            else:
                                writer.write(cv2.cvtColor(gen_f, cv2.COLOR_RGB2BGR))
                            frames_written += 1

                        if progress_cb is not None:
                            progress_cb(chunk_id + 1, n_chunks, stats)
                finally:
                    writer.release()
                    self.end_session()

            total_seconds = time.perf_counter() - t_start

            has_audio = preserve_audio and _video_has_audio(video_path)
            if has_audio:
                _run_ffmpeg(
                    [
                        "ffmpeg",
                        "-nostdin",
                        "-y",
                        "-i",
                        str(raw_out),
                        "-i",
                        str(video_path),
                        "-map",
                        "0:v:0",
                        "-map",
                        "1:a:0",
                        "-c:v",
                        "libx264",
                        "-pix_fmt",
                        "yuv420p",
                        "-c:a",
                        "aac",
                        "-shortest",
                        "-movflags",
                        "+faststart",
                        str(output_path),
                    ]
                )
            else:
                _run_ffmpeg(
                    [
                        "ffmpeg",
                        "-nostdin",
                        "-y",
                        "-i",
                        str(raw_out),
                        "-an",
                        "-c:v",
                        "libx264",
                        "-pix_fmt",
                        "yuv420p",
                        "-movflags",
                        "+faststart",
                        str(output_path),
                    ]
                )

        mean_ms = float(np.mean(chunk_times)) if chunk_times else 0.0
        steady_chunks = chunk_times[1:] if len(chunk_times) > 1 else chunk_times
        steady_fps = (
            4.0 / (float(np.mean(steady_chunks)) / 1000.0)
            if steady_chunks and np.mean(steady_chunks) > 0
            else 0.0
        )

        return VideoResult(
            output_path=str(output_path),
            chunks_processed=n_chunks,
            frames_generated=frames_written,
            fps=float(target_fps),
            total_seconds=total_seconds,
            mean_chunk_ms=mean_ms,
            steady_state_fps=steady_fps,
        )


def _run_ffmpeg(cmd: List[str], timeout: int = 600) -> None:
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    if proc.returncode != 0:
        raise RuntimeError(f"ffmpeg failed ({proc.returncode}): {proc.stderr[-1500:]}")


def _video_has_audio(path: Path) -> bool:
    proc = subprocess.run(
        [
            "ffprobe",
            "-v",
            "error",
            "-select_streams",
            "a:0",
            "-show_entries",
            "stream=codec_type",
            "-of",
            "default=noprint_wrappers=1:nokey=1",
            str(path),
        ],
        capture_output=True,
        text=True,
        timeout=30,
    )
    return proc.returncode == 0 and "audio" in proc.stdout
