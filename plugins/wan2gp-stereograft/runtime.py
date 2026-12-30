# LTX-2.3 / LTX-2.5 StereoGraft Video-to-Stereo runtime for Wan2GP (12 GB VRAM friendly via mmgp offload)
from __future__ import annotations

import gc
import os
import sys
import time
from dataclasses import replace
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from tqdm import tqdm

from shared.utils import offload_registry
from shared.utils.phase_progress import control_video_encoding

from .core import branch as donor_branch
from .core import (
    HOLE_SEED_OFFSET,
    REFRESH_SEED_STRIDE,
    build_v2s_schedule,
    clip_depth_range,
    compose_stereo,
    composite_inpainted_holes,
    disparity_cells,
    hole_mask,
    normalize_depth,
    pad_right,
    pixel_holes_to_latent,
    pixel_warp_video,
    shift_cells,
)
from .core import refresh as donor_refresh
from .depth import estimate_inverse_depth

RUNTIME_NAME = "StereoGraft 3D (LTX-2)"
TEMPORAL_STRIDE = 8
SPATIAL_BLOCK_SIZE = 32
DEFAULT_WINDOW_FRAMES = 49
MAX_WINDOW_FRAMES = 121
WINDOW_OVERLAP_FRAMES = 9
INVERT_SEED_OFFSET = 424242

MODEL_TYPES = {
    "stereograft_ltx23": "ltx2_22B_distilled_1_1",
    "stereograft_ltx25": "ltx2_25_22B_distilled",
}
FAKE_MODEL_TYPES = {
    "stereograft_ltx23": "stereograft_ltx23",
    "stereograft_ltx25": "stereograft_ltx25",
}
INPAINT_LORA_FILENAME = "ltx-2.3-22b-ic-lora-in-outpainting-0.9.safetensors"
INPAINT_LORA_URL = f"https://huggingface.co/DeepBeepMeep/LTX-2/resolve/main/{INPAINT_LORA_FILENAME}"


def _report(progress_callback, phase: str, current: int | None = None, total: int | None = None, unit: str | None = None):
    if callable(progress_callback):
        progress_callback(phase, current, total, *([unit] if unit else []))


def supported_spatial_size(size: int) -> int:
    return max(SPATIAL_BLOCK_SIZE, round(int(size) / SPATIAL_BLOCK_SIZE) * SPATIAL_BLOCK_SIZE)


def pad_window_frames(video: torch.Tensor) -> torch.Tensor:
    frame_count = int(video.shape[1])
    padded = max(TEMPORAL_STRIDE + 1, ((frame_count - 1 + TEMPORAL_STRIDE - 1) // TEMPORAL_STRIDE) * TEMPORAL_STRIDE + 1)
    if padded == frame_count:
        return video
    return torch.cat((video, video[:, -1:].expand(-1, padded - frame_count, -1, -1)), dim=1)


def window_starts(frame_count: int, window_size: int, window_overlap: int) -> tuple[int, ...]:
    if window_overlap >= window_size:
        window_overlap = max(0, window_size - TEMPORAL_STRIDE)
    if frame_count <= window_size:
        return (0,)
    return tuple(range(0, frame_count - window_overlap, window_size - window_overlap))


def crossfade_frames(previous: torch.Tensor, current: torch.Tensor) -> torch.Tensor:
    weights = (
        torch.linspace(0.0, torch.pi, previous.shape[1], device=previous.device, dtype=torch.float32)
        .cos_()
        .mul_(-0.5)
        .add_(0.5)
        .view(1, -1, 1, 1)
    )
    return previous.float().lerp_(current.float(), weights).round_().to(previous.dtype)


def _build_debug_pixel_warp_cfhw(
    warped_cfhw: torch.Tensor,
    depths: list[np.ndarray],
    holes_fhw: torch.Tensor,
    orig_frames: int,
    orig_h: int,
    orig_w: int,
) -> torch.Tensor:
    """Build 2-panel debug video (3, F, orig_h, orig_w*2) uint8 for 1x1 pixel-accurate mode:
    Left: grayscale depth map.
    Right: 1x1 pixel-warped video with exact 1x1 pixel red tint on disocclusion holes.
    """
    with torch.device("cpu"):
        lo, hi = clip_depth_range(depths)
        n_out = min(orig_frames, len(depths), int(warped_cfhw.shape[1]))
        d_frames = [(normalize_depth(depths[i], lo, hi) * 255.0).round().clip(0, 255).astype(np.uint8) for i in range(n_out)]
        depth_t = torch.from_numpy(np.stack(d_frames, axis=0)).unsqueeze(1).repeat(1, 3, 1, 1)
        if depth_t.shape[-2:] != (orig_h, orig_w):
            depth_t = (
                F.interpolate(depth_t.float(), size=(orig_h, orig_w), mode="bilinear", align_corners=False)
                .round()
                .clamp(0, 255)
                .to(torch.uint8)
            )
        depth_cfhw = depth_t.permute(1, 0, 2, 3).contiguous()

        vis = warped_cfhw[:, :n_out].cpu().float().clone()
        hm = holes_fhw[:n_out].cpu()  # (F, H, W)
        if bool(hm.any()):
            vis[0][hm] = vis[0][hm] * 0.45 + 255.0 * 0.55
            vis[1][hm] = vis[1][hm] * 0.45
            vis[2][hm] = vis[2][hm] * 0.45
        vis_t = vis.round().clamp(0, 255).to(torch.uint8).permute(1, 0, 2, 3)  # (F, 3, H, W)
        if vis_t.shape[-2:] != (orig_h, orig_w):
            vis_t = (
                F.interpolate(vis_t.float(), size=(orig_h, orig_w), mode="bilinear", align_corners=False)
                .round()
                .clamp(0, 255)
                .to(torch.uint8)
            )
        vis_cfhw = vis_t.permute(1, 0, 2, 3).contiguous()
        return torch.cat((depth_cfhw, vis_cfhw), dim=3).contiguous()


def _build_debug_depth_and_warp_cfhw(
    work_cfhw: torch.Tensor,
    depths: list[np.ndarray],
    disp: torch.Tensor,
    padding: int,
    orig_frames: int,
    orig_h: int,
    orig_w: int,
) -> torch.Tensor:
    """Build 2-panel debug video (3, F, orig_h, orig_w*2) uint8:
    Left: normalized grayscale depth map.
    Right: source video shifted by exact 32x32 LTX latent cells with hole fill,
           tinted red on holes H and yellow on right boundary padding.
    """
    from .core import _destinations, _nearest_background_col

    with torch.device("cpu"):
        # 1. Left panel: grayscale depth
        lo, hi = clip_depth_range(depths)
        n_out = min(orig_frames, len(depths), int(work_cfhw.shape[1]))
        d_frames = [(normalize_depth(depths[i], lo, hi) * 255.0).round().clip(0, 255).astype(np.uint8) for i in range(n_out)]
        depth_t = torch.from_numpy(np.stack(d_frames, axis=0)).unsqueeze(1).repeat(1, 3, 1, 1)  # (F, 3, H, W)
        if depth_t.shape[-2:] != (orig_h, orig_w):
            depth_t = (
                F.interpolate(depth_t.float(), size=(orig_h, orig_w), mode="bilinear", align_corners=False)
                .round()
                .clamp(0, 255)
                .to(torch.uint8)
            )
        depth_cfhw = depth_t.permute(1, 0, 2, 3).contiguous()

        # 2. Right panel: exact 32x32 cell shift + background fill + hole/padding tint
        f_lat, h_lat, w_lat = int(disp.shape[0]), int(disp.shape[1]), int(disp.shape[2])
        work_h, work_w = int(work_cfhw.shape[2]), int(work_cfhw.shape[3])
        cell_h, cell_w = work_h // h_lat, work_w // w_lat
        w_cells = shift_cells(disp.cpu())
        holes_all = hole_mask(disp.cpu())
        pad_all = pad_right(holes_all, padding, disp=disp.cpu()) if padding > 0 else torch.zeros_like(holes_all)

        warped_frames = []
        for p in range(n_out):
            fl = 0 if n_out <= 1 else int(round(p / (n_out - 1) * (f_lat - 1)))
            fl = max(0, min(f_lat - 1, fl))
            w_hw = w_cells[fl]
            n = h_lat * w_lat
            idx, dx, valid, fdest = _destinations(w_hw)
            e_src, e_dst = idx[valid], fdest[valid]
            covered = torch.zeros(n, dtype=torch.bool, device="cpu")
            covered[e_dst] = True
            key = dx[valid].abs() * n + e_src
            best = torch.full((n,), -1, dtype=key.dtype, device="cpu")
            best.scatter_reduce_(0, e_dst, key, reduce="amax", include_self=True)
            win = key == best[e_dst]
            src_of_dest = torch.zeros(n, dtype=torch.long, device="cpu")
            src_of_dest[e_dst[win]] = e_src[win]
            fg_dest = torch.zeros(n, dtype=torch.bool, device="cpu")
            fg_win = win & (dx[valid] != 0)
            fg_dest[e_dst[fg_win]] = True

            # Rearrange frame (3, h_lat*cell_h, w_lat*cell_w) -> (3, cell_h, cell_w, n)
            frame = work_cfhw[:, p].cpu()
            blocks = frame.view(3, h_lat, cell_h, w_lat, cell_w).permute(0, 2, 4, 1, 3).reshape(3, cell_h, cell_w, n)
            shifted = blocks[:, :, :, src_of_dest].clone()

            hole_1d = ~covered
            if bool(hole_1d.any()):
                bg_valid_hw = (covered & ~fg_dest).reshape(h_lat, w_lat)
                nb_col = _nearest_background_col(bg_valid_hw)
                rows = idx // w_lat
                nb_flat = rows * w_lat + nb_col.reshape(n).clamp(max=w_lat - 1)
                has_nb = (nb_col.reshape(n) < w_lat) & hole_1d
                edge = hole_1d & ~has_nb
                if bool(has_nb.any()):
                    shifted[:, :, :, has_nb] = shifted[:, :, :, nb_flat[has_nb]]
                if bool(edge.any()):
                    shifted[:, :, :, edge] = blocks[:, :, :, edge]

            img = shifted.reshape(3, cell_h, cell_w, h_lat, w_lat).permute(0, 3, 1, 4, 2).reshape(3, work_h, work_w).float()

            # Subtle overlay: red tint on holes H, yellow tint on boundary padding
            h_mask = F.interpolate(holes_all[fl][None, None].float(), size=(work_h, work_w), mode="nearest")[0, 0] > 0.5
            p_mask = F.interpolate(pad_all[fl][None, None].float(), size=(work_h, work_w), mode="nearest")[0, 0] > 0.5
            if bool(h_mask.any()):
                img[0, h_mask] = img[0, h_mask] * 0.55 + 255.0 * 0.45
                img[1, h_mask] = img[1, h_mask] * 0.55
                img[2, h_mask] = img[2, h_mask] * 0.55
            if bool(p_mask.any()):
                img[0, p_mask] = img[0, p_mask] * 0.70 + 255.0 * 0.30
                img[1, p_mask] = img[1, p_mask] * 0.70 + 220.0 * 0.30
                img[2, p_mask] = img[2, p_mask] * 0.70

            warped_frames.append(img.round().clamp(0, 255).to(torch.uint8))

        warped_t = torch.stack(warped_frames, dim=0)  # (F, 3, work_h, work_w)
        if warped_t.shape[-2:] != (orig_h, orig_w):
            warped_t = (
                F.interpolate(warped_t.float(), size=(orig_h, orig_w), mode="bilinear", align_corners=False)
                .round()
                .clamp(0, 255)
                .to(torch.uint8)
            )
        warped_cfhw = warped_t.permute(1, 0, 2, 3).contiguous()
        return torch.cat((depth_cfhw, warped_cfhw), dim=3).contiguous()


def _resolve_real_source_path(source_path: str | None) -> str | None:
    raw = str(source_path or "").strip()
    if not raw:
        return None
    try:
        from shared.utils.virtual_media import parse_virtual_media_path

        parsed = parse_virtual_media_path(raw)
        if isinstance(parsed, dict) and parsed.get("path"):
            raw = str(parsed["path"])
        elif isinstance(parsed, tuple) and parsed and parsed[0]:
            raw = str(parsed[0])
    except Exception:
        pass
    # Strip any trailing virtual query/fragment markers if parser signature differed
    if not os.path.exists(raw) and "::" in raw:
        cand = raw.split("::", 1)[0]
        if os.path.exists(cand) or os.path.isdir(os.path.dirname(cand)):
            raw = cand
    if os.path.isfile(raw) or (os.path.dirname(raw) and os.path.isdir(os.path.dirname(raw))):
        return os.path.abspath(raw)
    return None


def _save_depth_video_mp4(
    depth_cfhw: torch.Tensor,
    fps: float,
    frame_offset: int = 0,
    source_path: str | None = None,
) -> str | None:
    try:
        real_src = _resolve_real_source_path(source_path)
        stamp = time.strftime("%Y%m%d_%H%M%S")
        suffix = f"_f{int(frame_offset)}" if frame_offset else ""
        if real_src:
            save_dir = os.path.dirname(real_src)
            stem = os.path.splitext(os.path.basename(real_src))[0][:110]
            out_path = os.path.join(save_dir, f"{stem}_stereograft_mask_{stamp}{suffix}.mp4")
        else:
            wgp = sys.modules.get("wgp")
            save_dir = None
            if wgp is not None and hasattr(wgp, "server_config"):
                save_dir = wgp.server_config.get("save_path") or wgp.server_config.get("output_dir")
            if not save_dir:
                save_dir = os.path.join(os.getcwd(), "outputs")
            os.makedirs(save_dir, exist_ok=True)
            out_path = os.path.join(save_dir, f"stereograft_depth_{stamp}{suffix}.mp4")
        frames_fhwc = depth_cfhw.permute(1, 2, 3, 0).detach().cpu().numpy()
        try:
            import imageio

            with imageio.get_writer(out_path, fps=float(fps or 24.0), codec="libx264", quality=8) as writer:
                for frame in frames_fhwc:
                    writer.append_data(frame)
        except Exception:
            import cv2

            h, w = frames_fhwc.shape[1], frames_fhwc.shape[2]
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            vw = cv2.VideoWriter(out_path, fourcc, float(fps or 24.0), (w, h))
            try:
                for frame in frames_fhwc:
                    vw.write(cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))
            finally:
                vw.release()
        print(f"[StereoGraft] Saved processed depth video: {out_path}")
        return out_path
    except Exception as exc:
        print(f"[StereoGraft] Failed to save depth video: {exc}")
        return None


def _composite_inpainted_holes(
    warped_cfhw: torch.Tensor,
    inpainted_cfhw: torch.Tensor,
    holes_fhw: torch.Tensor,
    *,
    soft_seam_blend: bool = True,
) -> torch.Tensor:
    """Composite LTX inpainted pixels strictly onto disocclusion holes, keeping all non-hole
    warped pixels (faces, text, arms, clothing) 100% sharp at any resolution (320p..1080p+).

    Avoids Wan2GP's default low-res Laplacian dilation (6px at 64px = ~54px bleed on 320p)
    that would otherwise overwrite foreground subjects with hallucinated pixels.
    """
    with torch.device("cpu"):
        n_frames = min(int(warped_cfhw.shape[1]), int(inpainted_cfhw.shape[1]), int(holes_fhw.shape[0]))
        if n_frames <= 0:
            return inpainted_cfhw
        warped = warped_cfhw[:, :n_frames].detach().cpu().float()
        inpainted = inpainted_cfhw[:, :n_frames].detach().cpu().float()
        if inpainted.shape[-2:] != warped.shape[-2:]:
            inpainted = F.interpolate(
                inpainted.permute(1, 0, 2, 3),
                size=warped.shape[-2:],
                mode="bilinear",
                align_corners=False,
            ).permute(1, 0, 2, 3)

        hole = holes_fhw[:n_frames].detach().cpu().float().unsqueeze(1)  # (F, 1, H, W)
        H, W = int(warped.shape[2]), int(warped.shape[3])

        # Compensate tiny 1-3% VAE brightness/color drift using a narrow 4px border ring outside holes
        ring_dil = F.max_pool2d(hole, kernel_size=9, stride=1, padding=4)
        ring = (ring_dil - hole).clamp_(0.0, 1.0)  # (F, 1, H, W)
        ring_cfhw = ring.permute(1, 0, 2, 3)  # (1, F, H, W)
        ring_sum = ring_cfhw.sum(dim=(2, 3), keepdim=True)  # (1, F, 1, 1)
        valid_ring = ring_sum > 16.0
        delta = ((warped - inpainted) * ring_cfhw).sum(dim=(2, 3), keepdim=True) / ring_sum.clamp(min=1.0)
        delta = torch.where(valid_ring, delta.clamp(-12.0, 12.0), torch.zeros_like(delta))
        inpainted_adj = (inpainted + delta).clamp_(0.0, 255.0)

        if soft_seam_blend:
            # Resolution-proportional tight feather: 1px at 320p, 2px at 576-720p, 3px at 960p+
            feather_r = max(1, min(3, int(round(min(H, W) / 320.0))))
            k = feather_r * 2 + 1
            # Dilate 1px to cover the 1px preprocess border, then feather softly
            alpha = F.max_pool2d(hole, kernel_size=3, stride=1, padding=1)
            alpha = F.avg_pool2d(alpha, kernel_size=k, stride=1, padding=feather_r)
            alpha = F.avg_pool2d(alpha, kernel_size=k, stride=1, padding=feather_r)
            alpha = torch.maximum(alpha, hole).clamp_(0.0, 1.0)
        else:
            alpha = hole

        alpha_1fhw = alpha.permute(1, 0, 2, 3)  # (1, F, H, W)
        blended = inpainted_adj * alpha_1fhw + warped * (1.0 - alpha_1fhw)
        return blended.round().clamp(0.0, 255.0).to(torch.uint8).contiguous()


def _build_sigmas(steps: int, latent_5d: torch.Tensor, device: torch.device) -> torch.Tensor:
    try:
        from models.ltx2.ltx_core.components.schedulers import LTX2Scheduler

        sigmas = LTX2Scheduler().execute(steps=int(steps), latent=latent_5d).to(device=device, dtype=torch.float32)
        if sigmas.numel() == int(steps) + 1 and float(sigmas[-1]) == 0.0:
            return sigmas
    except Exception:
        pass
    return torch.linspace(1.0, 0.0, int(steps) + 1, device=device, dtype=torch.float32)


class StereoGraftRuntime:
    def __init__(self) -> None:
        self.variant: str | None = None
        self.model: Any = None
        self.offloadobj: Any = None
        self.loaded_profile: int | None = None
        self._loaded_loras_sig: tuple[tuple[str, ...], tuple[float, ...]] | None = None

    def load(self, variant: str, memory_profile: int = -1) -> None:
        import wgp

        resolved_profile = int(memory_profile)
        if resolved_profile < 0:
            if hasattr(wgp, "get_default_profile"):
                resolved_profile = int(wgp.get_default_profile("video"))
            else:
                resolved_profile = int(
                    wgp.server_config.get("video_profile", wgp.server_config.get("profile", 4))
                )
        if self.model is not None and self.variant == variant and self.loaded_profile == resolved_profile:
            return
        if variant not in MODEL_TYPES:
            raise ValueError(f"Unknown StereoGraft variant: {variant}")

        self.release()
        if not torch.cuda.is_available():
            raise RuntimeError("StereoGraft LTX-2 requires CUDA")
        self.variant = variant
        self.loaded_profile = resolved_profile
        print(f"[StereoGraft] Loading {variant} with MMGP Memory Profile {resolved_profile}...")
        try:
            # NOTE: extension=None is intentional — wgp.load_models() and init_pipe() hardcode
            # Profile 0 whenever extension is not None (via postprocessing.memory.configure).
            # Keeping track_as_main=False ensures we never overwrite Wan2GP's main model slot.
            self.model, self.offloadobj = wgp.load_models(
                MODEL_TYPES[variant],
                override_profile=resolved_profile,
                output_type="video",
                runtime_model_type=FAKE_MODEL_TYPES[variant],
                track_as_main=False,
                extension=None,
            )
            offload_registry.register_offloadobj(RUNTIME_NAME, self.offloadobj, self.release)
        except Exception:
            self.release()
            raise

    def _resolve_inpaint_lora_path(self, progress_callback=None) -> str | None:
        # 1. Check Wan2GP checkpoints (user already has ckpts/ltx-2.3-22b-ic-lora-in-outpainting-0.9.safetensors)
        try:
            from shared.utils import files_locator as fl

            found = fl.locate_file(INPAINT_LORA_FILENAME, error_if_none=False)
            if found and os.path.isfile(found):
                return found
        except Exception:
            pass
        # 2. Check Wan2GP loras/ltx2 folder (even before wgp lookup)
        default_lora_dir = os.path.join(os.getcwd(), "loras", "ltx2")
        local_default = os.path.join(default_lora_dir, INPAINT_LORA_FILENAME)
        if os.path.isfile(local_default):
            return local_default
        wgp = sys.modules.get("wgp")
        if wgp is not None and self.variant in MODEL_TYPES:
            try:
                lora_dir = wgp.get_lora_dir(MODEL_TYPES[self.variant])
                candidate = wgp.get_lora_local_path(lora_dir, INPAINT_LORA_URL)
                if candidate and os.path.isfile(candidate):
                    return candidate
                os.makedirs(lora_dir, exist_ok=True)
                _report(progress_callback, "Downloading LTX In-Outpainting IC-LoRA...")
                print(f"[StereoGraft] Downloading {INPAINT_LORA_FILENAME}...")
                wgp.download_file(INPAINT_LORA_URL, candidate)
                if os.path.isfile(candidate):
                    return candidate
            except Exception as exc:
                print(f"[StereoGraft] Could not download/locate in-outpainting LoRA: {exc}")
        return None

    def _resolve_extra_loras(self, extra_loras_str: str) -> list[tuple[str, float]]:
        """Parse comma/newline-separated 'filename.safetensors:0.8, other.safetensors' entries."""
        raw = str(extra_loras_str or "").strip()
        if not raw:
            return []
        entries = [part.strip() for chunk in raw.replace("\n", ",").split(",") for part in [chunk.strip()] if part]
        if not entries:
            return []

        wgp = sys.modules.get("wgp")
        lora_dir = None
        if wgp is not None and self.variant in MODEL_TYPES:
            try:
                lora_dir = wgp.get_lora_dir(MODEL_TYPES[self.variant])
            except Exception:
                lora_dir = None
        if not lora_dir:
            cand_dir = os.path.join(os.getcwd(), "loras", "ltx2")
            if os.path.isdir(cand_dir):
                lora_dir = cand_dir

        resolved: list[tuple[str, float]] = []
        for entry in entries:
            name = entry.strip().strip('"').strip("'")
            mult = 1.0
            if ":" in name:
                head, tail = name.rsplit(":", 1)
                try:
                    mult = float(tail.strip())
                    name = head.strip().strip('"').strip("'")
                except ValueError:
                    pass
            if not name:
                continue

            found_path = None
            # 1. Exact path
            if os.path.isfile(name):
                found_path = name
            # 2. Inside Wan2GP loras/<model> folder (direct or subfolder)
            if not found_path and lora_dir and os.path.isdir(lora_dir):
                direct = os.path.join(lora_dir, name)
                if os.path.isfile(direct):
                    found_path = direct
                else:
                    target_lower = os.path.basename(name).lower()
                    for root, _, files in os.walk(lora_dir):
                        for fn in files:
                            if fn.lower() == target_lower or (not target_lower.endswith(".safetensors") and fn.lower() == f"{target_lower}.safetensors"):
                                found_path = os.path.join(root, fn)
                                break
                        if found_path:
                            break
            # 3. Inside Wan2GP ckpts via files_locator
            if not found_path:
                try:
                    from shared.utils import files_locator as fl

                    cand = fl.locate_file(name, error_if_none=False)
                    if not cand and not name.lower().endswith(".safetensors"):
                        cand = fl.locate_file(f"{name}.safetensors", error_if_none=False)
                    if cand and os.path.isfile(cand):
                        found_path = cand
                except Exception:
                    pass

            if found_path:
                resolved.append((found_path, mult))
            else:
                print(f"[StereoGraft] Warning: Extra LoRA not found (skipped): {name}")
        return resolved

    def _ensure_loras(
        self,
        *,
        enable_inpaint: bool,
        extra_loras_str: str = "",
        progress_callback=None,
    ) -> tuple[str | None, list[str]]:
        inpaint_path = self._resolve_inpaint_lora_path(progress_callback=progress_callback) if enable_inpaint else None
        extra_list = self._resolve_extra_loras(extra_loras_str)

        paths: list[str] = []
        mults: list[float] = []
        seen: set[str] = set()
        if inpaint_path:
            norm = os.path.normcase(os.path.abspath(inpaint_path))
            seen.add(norm)
            paths.append(inpaint_path)
            mults.append(1.0)
        for p, m in extra_list:
            norm = os.path.normcase(os.path.abspath(p))
            if norm in seen:
                continue
            seen.add(norm)
            paths.append(p)
            mults.append(float(m))

        sig = (tuple(paths), tuple(mults))
        if self._loaded_loras_sig == sig:
            return inpaint_path, paths

        from mmgp import offload
        import wgp

        transformer, _ = self.model.get_trans_lora()
        if not paths:
            try:
                offload.load_loras_into_model(transformer, [], [], activate_all_loras=False)
            except Exception:
                pass
            self._loaded_loras_sig = sig
            return None, []

        offload.load_loras_into_model(
            transformer,
            paths,
            mults,
            activate_all_loras=True,
            preprocess_sd=wgp.get_loras_preprocessor(transformer, FAKE_MODEL_TYPES[self.variant]),
            pinnedLora=False,
            maxReservedLoras=wgp.server_config.get("max_reserved_loras", -1),
            split_linear_modules_map=getattr(transformer, "split_linear_modules_map", None),
        )
        if getattr(transformer, "_loras_errors", None):
            errs = ", ".join(msg for _, msg in transformer._loras_errors)
            print(f"[StereoGraft] Warning loading LoRAs: {errs}")
            if inpaint_path and not extra_list:
                return None, []
        self._loaded_loras_sig = sig
        summary = ", ".join(f"{os.path.basename(p)}:{m:g}" for p, m in zip(paths, mults))
        print(f"[StereoGraft] Active LoRAs: {summary}")
        return inpaint_path, paths

    def release(self) -> None:
        if self.offloadobj is not None:
            offload_registry.unregister_offloadobj(RUNTIME_NAME, self.offloadobj)
            self.offloadobj.release()
        self.variant = self.model = self.offloadobj = self.loaded_profile = self._loaded_loras_sig = None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def vae_tile_size(self, vae_config: int, output_height: int, output_width: int):
        device_memory = torch.cuda.get_device_properties(0).total_memory / 1048576
        mixed_precision = self.model.VAE_dtype == torch.float32
        return self.model.vae.get_VAE_tile_size(
            vae_config, device_memory, mixed_precision, output_height=output_height, output_width=output_width
        )

    @torch.no_grad()
    def _process_window(
        self,
        window_cfhw: torch.Tensor,
        *,
        prompt: str,
        seed: int,
        fps: float,
        steps: int,
        invert_iters: int,
        max_disparity: float,
        padding: int,
        depth_mode: str,
        save_depth_video: bool,
        soft_seam_blend: bool,
        warp_grid_size: int,
        use_inpaint_lora: bool,
        extra_loras: str,
        vae_tile_size,
        window_label: str,
        abort_callback=None,
        progress_callback=None,
    ) -> tuple[torch.Tensor | None, torch.Tensor | None]:
        from models.ltx2.ltx2 import _build_tiling_config
        from models.ltx2.ltx_core.model.video_vae import (
            decode_video_to_tensor as vae_decode_video_to_tensor,
            encode_video as vae_encode_video,
        )
        from models.ltx2.ltx_core.text_encoders.gemma import (
            encode_text,
            postprocess_text_embeddings,
            resolve_text_connectors,
        )
        from models.ltx2.ltx_core.tools import VideoLatentTools
        from models.ltx2.ltx_core.types import VideoLatentShape, VideoPixelShape
        from models.ltx2.ltx_pipelines.utils.helpers import (
            bind_interrupt_check,
            cleanup_memory,
            simple_denoising_func,
        )

        if callable(abort_callback) and abort_callback():
            return None

        pipeline = self.model.pipeline
        device = self.model.device
        dtype = torch.bfloat16
        prefix = f"{window_label} - " if window_label else ""

        _, orig_frames, orig_h, orig_w = map(int, window_cfhw.shape)
        padded_cfhw = pad_window_frames(window_cfhw)
        work_h, work_w = supported_spatial_size(orig_h), supported_spatial_size(orig_w)
        if padded_cfhw.shape[-2:] != (work_h, work_w):
            work_cfhw = (
                F.interpolate(
                    padded_cfhw.permute(1, 0, 2, 3).float(),
                    size=(work_h, work_w),
                    mode="bilinear",
                    align_corners=False,
                    antialias=True,
                )
                .round()
                .clamp(0, 255)
                .to(torch.uint8)
                .permute(1, 0, 2, 3)
                .contiguous()
            )
        else:
            work_cfhw = padded_cfhw
        work_frames = int(work_cfhw.shape[1])

        # 1. Estimate inverse depth on the source window (frees GPU memory before LTX-2 runs)
        depths = estimate_inverse_depth(
            work_cfhw,
            mode=depth_mode,
            device=device,
            progress_callback=lambda msg: _report(progress_callback, f"{prefix}{msg}"),
        )
        if callable(abort_callback) and abort_callback():
            return None

        # 2. If Pixel/Sub-block mode (< 32px) is active, warp in pixel space before VAE/inpainting
        warp_grid_size = int(warp_grid_size)
        pixel_accurate_warp = warp_grid_size < 32
        warped_work_cfhw = None
        holes_fhw = None
        if pixel_accurate_warp:
            _report(progress_callback, f"{prefix}{warp_grid_size}x{warp_grid_size}px depth warping")
            warped_work_cfhw, holes_fhw = pixel_warp_video(
                work_cfhw, depths, float(max_disparity), block_size=warp_grid_size
            )

        # 2b. Native Context-Aware LTX In-Outpainting IC-LoRA path (8 distilled steps + 7-level Laplacian Blend!)
        if pixel_accurate_warp and use_inpaint_lora:
            inpaint_lora_path, active_loras = self._ensure_loras(
                enable_inpaint=True,
                extra_loras_str=extra_loras,
                progress_callback=progress_callback,
            )
            if inpaint_lora_path:
                depth_cfhw = (
                    _build_debug_pixel_warp_cfhw(warped_work_cfhw, depths, holes_fhw, orig_frames, orig_h, orig_w)
                    if save_depth_video
                    else None
                )
                del depths
                if callable(abort_callback) and abort_callback():
                    return None

                clean_prompt = str(prompt or "").strip() or "seamless natural background continuation, straight architectural lines, consistent lighting and realistic motion"
                inpaint_steps = max(8, min(int(steps or 8), 24))

                def _status_cb(phase, pfx=prefix):
                    _report(progress_callback, f"{pfx}{phase}")

                def _step_cb(step_idx=-1, _latent=None, _force_refresh=False, read_state=False, **kwargs):
                    if callable(abort_callback) and abort_callback():
                        self.model._interrupt = True
                        return
                    if read_state:
                        return
                    tot = kwargs.get("override_num_inference_steps", inpaint_steps)
                    _report(progress_callback, f"{prefix}Context-Aware In-Outpainting", int(step_idx) + 1, tot, "step")

                _step_cb.checkpoint = lambda: _step_cb(read_state=True)
                self.model._interrupt = False

                # Protect Gemma4 embed_tokens against mmgp mixed CPU/CUDA device mismatch
                te_obj = pipeline._get_model("text_encoder")
                lm = getattr(getattr(te_obj, "model", None), "model", getattr(te_obj, "model", None))
                emb = getattr(lm, "embed_tokens", None) if lm is not None else None
                orig_lm_fwd = getattr(lm, "forward", None) if lm is not None else None
                if lm is not None and emb is not None and callable(orig_lm_fwd):
                    def _aligned_lm_fwd(*a, _orig=orig_lm_fwd, _emb=emb, **kw):
                        w_dev = getattr(getattr(_emb, "weight", None), "device", None)
                        if w_dev is not None:
                            a = tuple(t.to(w_dev) if torch.is_tensor(t) and t.device != w_dev else t for t in a)
                            for k in ("input_ids", "attention_mask", "position_ids"):
                                if k in kw and torch.is_tensor(kw[k]) and kw[k].device != w_dev:
                                    kw[k] = kw[k].to(w_dev)
                        return _orig(*a, **kw)
                    lm.forward = _aligned_lm_fwd

                import models.ltx2.ltx2 as ltx2_mod

                orig_lap_blend = getattr(ltx2_mod, "LTX2_INPAINTING_LAPLACIAN_BLEND", True)
                orig_pre_dil = getattr(ltx2_mod, "LTX2_INPAINTING_PREPROCESS_MASK_DILATION", 5)
                ltx2_mod.LTX2_INPAINTING_LAPLACIAN_BLEND = False
                ltx2_mod.LTX2_INPAINTING_PREPROCESS_MASK_DILATION = 1
                try:
                    # Mask: (1, F, H, W) uint8 (255 = hole to context-inpaint, 0 = preserve sharp warped pixels)
                    mask_1fhw = holes_fhw.unsqueeze(0).to(torch.uint8).mul(255).cpu().contiguous()
                    gen_res = self.model.generate(
                        input_prompt=clean_prompt,
                        n_prompt="",
                        sampling_steps=inpaint_steps,
                        guide_scale=1.0,
                        guide_phases=1,
                        input_frames=warped_work_cfhw.cpu().contiguous(),
                        input_masks=mask_1fhw,
                        video_prompt_type="VGMA",
                        denoising_strength=1.0,
                        masking_strength=0.0,
                        input_video_strength=1.0,
                        audio_cfg_scale=1.0,
                        audio_scale=1.0,
                        loras_selected=active_loras,
                        sample_solver="distilled_8_steps_ancestral" if self.variant == "stereograft_ltx25" else "",
                        frame_num=work_frames,
                        height=work_h,
                        width=work_w,
                        fps=float(fps),
                        seed=int(seed),
                        VAE_tile_size=vae_tile_size,
                        callback=_step_cb,
                        set_progress_status=_status_cb,
                    )
                finally:
                    ltx2_mod.LTX2_INPAINTING_LAPLACIAN_BLEND = orig_lap_blend
                    ltx2_mod.LTX2_INPAINTING_PREPROCESS_MASK_DILATION = orig_pre_dil
                    if lm is not None and orig_lm_fwd is not None:
                        lm.forward = orig_lm_fwd
                    del te_obj

                if gen_res is None or not isinstance(gen_res, dict) or gen_res.get("x") is None:
                    return None
                right_cfhw = gen_res["x"][:, :orig_frames].detach().cpu()
                if right_cfhw.dtype != torch.uint8:
                    rf = right_cfhw.float()
                    if rf.min() < -0.1:
                        rf = (rf.clamp(-1.0, 1.0) + 1.0) * 127.5
                    elif rf.max() <= 1.05:
                        rf = rf.clamp(0.0, 1.0) * 255.0
                    right_cfhw = rf.round().clamp(0, 255).to(torch.uint8)
                # Composite LTX inpainted pixels strictly onto disocclusion holes, keeping
                # all non-hole warped pixels (faces, hands, text, clothing) 100% sharp at 320p..1080p+
                right_cfhw = _composite_inpainted_holes(
                    warped_work_cfhw,
                    right_cfhw,
                    holes_fhw,
                    soft_seam_blend=soft_seam_blend,
                )
                if right_cfhw.shape[-2:] != (orig_h, orig_w):
                    right_cfhw = (
                        F.interpolate(
                            right_cfhw.permute(1, 0, 2, 3).float(),
                            size=(orig_h, orig_w),
                            mode="bilinear",
                            align_corners=False,
                            antialias=True,
                        )
                        .round()
                        .clamp(0, 255)
                        .to(torch.uint8)
                        .permute(1, 0, 2, 3)
                        .contiguous()
                    )
                return right_cfhw.contiguous(), depth_cfhw
        else:
            # Deactivate in-outpainting LoRA (keep any user-specified Extra LoRAs active if provided)
            self._ensure_loras(enable_inpaint=False, extra_loras_str=extra_loras)

        # 3. Encode prompt via Wan2GP's cached Gemma text encoder
        _report(progress_callback, f"{prefix}Encoding prompt")
        clean_prompt = str(prompt or "").strip() or "a natural video scene, sharp focus, realistic motion"
        text_encoder = pipeline._get_model("text_encoder")
        feature_extractor, video_connector, audio_connector = resolve_text_connectors(text_encoder, None)

        def _safe_encode_prompts(prompts):
            lm = getattr(getattr(text_encoder, "model", None), "model", getattr(text_encoder, "model", None))
            emb = getattr(lm, "embed_tokens", None) if lm is not None else None
            orig_fwd = getattr(lm, "forward", None) if lm is not None else None
            if lm is not None and emb is not None and callable(orig_fwd):
                def _aligned_lm_fwd(*a, _orig=orig_fwd, _emb=emb, **kw):
                    w_dev = getattr(getattr(_emb, "weight", None), "device", None)
                    if w_dev is not None:
                        a = tuple(t.to(w_dev) if torch.is_tensor(t) and t.device != w_dev else t for t in a)
                        for k in ("input_ids", "attention_mask", "position_ids"):
                            if k in kw and torch.is_tensor(kw[k]) and kw[k].device != w_dev:
                                kw[k] = kw[k].to(w_dev)
                    return _orig(*a, **kw)
                lm.forward = _aligned_lm_fwd
            try:
                return postprocess_text_embeddings(
                    encode_text(text_encoder, prompts=prompts),
                    feature_extractor,
                    video_connector,
                    audio_connector,
                )
            finally:
                if lm is not None and orig_fwd is not None:
                    lm.forward = orig_fwd

        contexts = pipeline.text_encoder_cache.encode(_safe_encode_prompts, [clean_prompt], device=device, parallel=True)
        video_context, _ = contexts[0]
        del text_encoder, contexts
        cleanup_memory()
        if callable(abort_callback) and abort_callback():
            return None

        # 4. VAE encode (warped right init in pixel-accurate mode, or left view in latent-block mode)
        _report(progress_callback, f"{prefix}VAE encoding {'warped view' if pixel_accurate_warp else 'left view'}")
        encode_src = warped_work_cfhw if pixel_accurate_warp else work_cfhw
        source_f = encode_src.to(dtype=torch.float32).div_(127.5).sub_(1.0).unsqueeze(0).to(device=device, dtype=dtype)
        tiling_config = _build_tiling_config(vae_tile_size, fps, self.model.vae.tile_latents)
        video_encoder = pipeline._get_model("video_encoder")
        with control_video_encoding():
            x0_5d = vae_encode_video(source_f, video_encoder, tiling_config).to(device=device, dtype=torch.float32)
        del source_f, video_encoder
        cleanup_memory()
        if callable(abort_callback) and abort_callback():
            return None

        # 5. Disparity / hole masks on latent grid (+ optional debug preview)
        _, _, f_lat, h_lat, w_lat = x0_5d.shape
        if pixel_accurate_warp:
            disp = None
            hole_lat = pixel_holes_to_latent(holes_fhw, (f_lat, h_lat, w_lat)).to(device)
            pad_lat = (
                (F.max_pool2d(hole_lat.float().unsqueeze(1), kernel_size=3, stride=1, padding=1)[:, 0] > 0.5) & ~hole_lat
                if soft_seam_blend
                else torch.zeros_like(hole_lat)
            )
            depth_cfhw = (
                _build_debug_pixel_warp_cfhw(warped_work_cfhw, depths, holes_fhw, orig_frames, orig_h, orig_w)
                if save_depth_video
                else None
            )
        else:
            hole_lat = None
            pad_lat = None
            disp = disparity_cells(depths, (f_lat, h_lat, w_lat), work_w, float(max_disparity))
            depth_cfhw = (
                _build_debug_depth_and_warp_cfhw(work_cfhw, depths, disp, int(padding), orig_frames, orig_h, orig_w)
                if save_depth_video
                else None
            )
        del depths

        # 5. Prepare LTX-2 patchifier, VideoLatentTools, sigmas, schedule
        output_shape = VideoPixelShape(batch=1, frames=work_frames, height=work_h, width=work_w, fps=float(fps))
        video_latent_shape = VideoLatentShape.from_pixel_shape(output_shape)
        patchifier = pipeline.pipeline_components.video_patchifier
        video_tools = VideoLatentTools(patchifier, video_latent_shape, float(fps))
        base_state = video_tools.create_initial_state(device, dtype, x0_5d.to(dtype))
        x0_tokens = patchifier.patchify(x0_5d).to(device=device, dtype=torch.float32)

        sigmas = _build_sigmas(steps, x0_5d, device)
        num_steps = int(sigmas.numel()) - 1
        schedule = build_v2s_schedule(num_steps)
        r0 = schedule[0]
        refresh_steps = set(schedule[1:])
        needed_steps = set(schedule)

        transformer = pipeline._get_model("transformer")
        bind_interrupt_check(transformer, abort_callback)
        denoise_fn = simple_denoising_func(
            video_context=video_context,
            audio_context=None,
            transformer=transformer,
            skip_audio_to_video=True,
        )

        def _predict_x0(tokens_f32: torch.Tensor, step_idx: int) -> torch.Tensor | None:
            st = replace(base_state, latent=tokens_f32.to(dtype))
            denoised_video, _ = denoise_fn(st, None, sigmas, step_idx)
            if denoised_video is None:
                return None
            return denoised_video.to(torch.float32)

        # 6. Build left trajectory states at the branch/refresh steps.
        # For distilled low-step runs (< 40 steps), reverse Euler inversion amplifies distilled
        # single-step error and blurs the right view while tripling runtime. Exact Rectified Flow
        # forward noising L(t) = (1 - t) * x0 + t * eps with a shared noise vector is 3x faster
        # and keeps the left reference razor-sharp. For >= 40 steps, use paper fixed-point inversion.
        left_states_cpu: dict[int, torch.Tensor] = {}
        inv_gen = torch.Generator(device=device).manual_seed(int(seed) + INVERT_SEED_OFFSET)
        xi = torch.randn(x0_tokens.shape, device=device, dtype=torch.float32, generator=inv_gen)

        if num_steps < 40:
            xi_5d = patchifier.unpatchify(xi, output_shape=video_latent_shape)
            for s in sorted(needed_steps):
                t_s = float(sigmas[s + 1])
                left_states_cpu[s] = ((1.0 - t_s) * x0_5d + t_s * xi_5d).detach().cpu()
            del xi_5d
        else:
            max_k = num_steps - 1 - r0
            x_prev = x0_tokens.clone()
            t_prev = 0.0
            for k in range(1, max_k + 1):
                if callable(abort_callback) and abort_callback():
                    return None
                fwd_j = num_steps - k
                t_curr = float(sigmas[fwd_j])
                _report(progress_callback, f"{prefix}StereoGraft inversion", k, max_k, "step")
                if k == 1:
                    x_curr = (1.0 - t_curr) * x_prev + t_curr * xi
                else:
                    x_curr = x_prev.clone()
                for _ in range(max(1, int(invert_iters))):
                    if callable(abort_callback) and abort_callback():
                        return None
                    x0_hat = _predict_x0(x_curr, fwd_j)
                    if x0_hat is None:
                        return None
                    v = (x_curr - x0_hat) / max(t_curr, 1e-6)
                    x_curr = x_prev + (t_curr - t_prev) * v
                x_prev = x_curr
                t_prev = t_curr
                after_step = fwd_j - 1
                if after_step in needed_steps:
                    unpatched = patchifier.unpatchify(x_curr, output_shape=video_latent_shape)
                    left_states_cpu[after_step] = unpatched.detach().cpu()
            if r0 not in left_states_cpu:
                left_states_cpu[r0] = patchifier.unpatchify(x_prev, output_shape=video_latent_shape).detach().cpu()

        # 7. Branch right view at r0 and denoise with donor-chain refreshes
        sigma_r0 = float(sigmas[r0 + 1])
        if pixel_accurate_warp:
            r_latent_5d = left_states_cpu[r0].to(device).to(torch.float32).clone()
            n_h = int(hole_lat.sum())
            if n_h > 0:
                gen_b = torch.Generator(device=device).manual_seed(int(seed) + 1337)
                eps_b = torch.randn(r_latent_5d.shape[1], n_h, device=device, dtype=torch.float32, generator=gen_b)
                r_latent_5d[0][:, hole_lat] = (1.0 - sigma_r0) * x0_5d[0][:, hole_lat] + sigma_r0 * eps_b
        else:
            r_latent_5d = donor_branch(
                left_states_cpu[r0].to(device),
                x0_5d,
                disp,
                sigma=sigma_r0,
                seed=int(seed),
                out_dtype=torch.float32,
            )
        r_tokens = patchifier.patchify(r_latent_5d).to(device=device, dtype=torch.float32)
        del r_latent_5d

        refresh_ordinal = 0
        total_right_steps = num_steps - (r0 + 1)
        for step_idx_local, j in enumerate(range(r0 + 1, num_steps), start=1):
            if callable(abort_callback) and abort_callback():
                return None
            _report(progress_callback, f"{prefix}Generating right eye", step_idx_local, total_right_steps, "step")
            sigma_curr = float(sigmas[j])
            sigma_next = float(sigmas[j + 1])
            right_x0_tokens = _predict_x0(r_tokens, j)
            if right_x0_tokens is None:
                return None
            v = (r_tokens - right_x0_tokens) / max(sigma_curr, 1e-6)
            r_tokens = r_tokens + (sigma_next - sigma_curr) * v

            if j in refresh_steps and j in left_states_cpu:
                right_x0_5d = patchifier.unpatchify(right_x0_tokens, output_shape=video_latent_shape)
                if pixel_accurate_warp:
                    refreshed_5d = left_states_cpu[j].to(device).to(torch.float32).clone()
                    n_h = int(hole_lat.sum())
                    if n_h > 0:
                        gen_r = torch.Generator(device=device).manual_seed(
                            int(seed) + HOLE_SEED_OFFSET + REFRESH_SEED_STRIDE * refresh_ordinal
                        )
                        eps_r = torch.randn(refreshed_5d.shape[1], n_h, device=device, dtype=torch.float32, generator=gen_r)
                        refreshed_5d[0][:, hole_lat] = (
                            (1.0 - sigma_next) * right_x0_5d[0][:, hole_lat] + sigma_next * eps_r
                        )
                    if soft_seam_blend and pad_lat is not None and bool(pad_lat.any()):
                        n_p = int(pad_lat.sum())
                        gen_p = torch.Generator(device=device).manual_seed(
                            int(seed) + HOLE_SEED_OFFSET + 99991 + REFRESH_SEED_STRIDE * refresh_ordinal
                        )
                        eps_p = torch.randn(refreshed_5d.shape[1], n_p, device=device, dtype=torch.float32, generator=gen_p)
                        donor_p = (1.0 - sigma_next) * right_x0_5d[0][:, pad_lat] + sigma_next * eps_p
                        refreshed_5d[0][:, pad_lat] = 0.5 * refreshed_5d[0][:, pad_lat] + 0.5 * donor_p
                else:
                    refreshed_5d, _ = donor_refresh(
                        left_states_cpu[j].to(device),
                        right_x0_5d,
                        disp,
                        sigma=sigma_next,
                        seed=int(seed),
                        k=refresh_ordinal,
                        padding=int(padding),
                        out_dtype=torch.float32,
                        soft_blend=soft_seam_blend,
                    )
                r_tokens = patchifier.patchify(refreshed_5d).to(device=device, dtype=torch.float32)
                refresh_ordinal += 1
                del right_x0_5d, refreshed_5d

        cleanup_fn = getattr(denoise_fn, "_cleanup", None)
        if callable(cleanup_fn):
            cleanup_fn()
        right_latent_5d = patchifier.unpatchify(r_tokens, output_shape=video_latent_shape).to(dtype)
        del left_states_cpu, x0_5d, x0_tokens, r_tokens, transformer, video_context, base_state
        cleanup_memory()

        if callable(abort_callback) and abort_callback():
            return None

        # 8. VAE decode right eye
        _report(progress_callback, f"{prefix}VAE decoding right eye")
        decoded = vae_decode_video_to_tensor(
            [right_latent_5d],
            pipeline._get_model("video_decoder"),
            tiling_config,
            expected_frames=work_frames,
            expected_height=work_h,
            expected_width=work_w,
            interrupt_check=abort_callback,
        )
        del right_latent_5d
        cleanup_memory()
        if decoded is None:
            return None

        # decoded is (F, H, W, 3) uint8
        right_cfhw = decoded[:orig_frames].permute(3, 0, 1, 2).contiguous()
        if pixel_accurate_warp and warped_work_cfhw is not None and holes_fhw is not None:
            right_cfhw = composite_inpainted_holes(
                warped_work_cfhw[:, :orig_frames],
                right_cfhw.cpu(),
                holes_fhw[:orig_frames],
                feather_px=5 if soft_seam_blend else 3,
            )
        if right_cfhw.shape[-2:] != (orig_h, orig_w):
            right_cfhw = (
                F.interpolate(
                    right_cfhw.permute(1, 0, 2, 3).float(),
                    size=(orig_h, orig_w),
                    mode="bilinear",
                    align_corners=False,
                    antialias=True,
                )
                .round()
                .clamp(0, 255)
                .to(torch.uint8)
                .permute(1, 0, 2, 3)
                .contiguous()
            )
        return right_cfhw, depth_cfhw

    @torch.no_grad()
    def convert_to_stereo(
        self,
        sample: torch.Tensor,
        *,
        prompt: str = "",
        seed: int = 0,
        fps: float = 24.0,
        steps: int = 16,
        invert_iters: int = 2,
        max_disparity: float = 48.0,
        padding: int = 1,
        stereo_layout: str = "sbs_full",
        depth_mode: str = "auto",
        window_size: int = DEFAULT_WINDOW_FRAMES,
        window_overlap: int = WINDOW_OVERLAP_FRAMES,
        save_depth_video: bool = False,
        soft_seam_blend: bool = False,
        warp_grid_size: int = 1,
        use_inpaint_lora: bool = True,
        extra_loras: str = "",
        source_path: str = "",
        frame_offset: int = 0,
        vae_config: int = 0,
        vae_tile_size=None,
        abort_callback=None,
        progress_callback=None,
    ):
        if self.model is None:
            raise RuntimeError("StereoGraft LTX-2 model is not loaded")

        # Ensure uint8 RGB (3, F, H, W)
        if sample.dtype != torch.uint8:
            src = sample.detach().float()
            if src.min() < -0.1:
                src = (src.clamp(-1.0, 1.0) + 1.0) * 127.5
            elif src.max() <= 1.05:
                src = src.clamp(0.0, 1.0) * 255.0
            left_uint8 = src.round().clamp(0, 255).to(torch.uint8).cpu()
        else:
            left_uint8 = sample.detach().cpu()

        frame_count, height, width = int(left_uint8.shape[1]), int(left_uint8.shape[2]), int(left_uint8.shape[3])
        if vae_tile_size is None:
            vae_tile_size = self.vae_tile_size(vae_config, supported_spatial_size(height), supported_spatial_size(width))

        starts = window_starts(frame_count, window_size, window_overlap)
        right_full: torch.Tensor | None = None
        depth_full: torch.Tensor | None = None

        for idx, start in enumerate(tqdm(starts, desc="StereoGraft windows", unit="window"), start=1):
            if callable(abort_callback) and abort_callback():
                return None, None
            stop = min(start + window_size, frame_count)
            win_label = f"Window {idx}/{len(starts)}" if len(starts) > 1 else ""
            res = self._process_window(
                left_uint8[:, start:stop],
                prompt=prompt,
                seed=seed,
                fps=fps,
                steps=steps,
                invert_iters=invert_iters,
                max_disparity=max_disparity,
                padding=padding,
                depth_mode=depth_mode,
                save_depth_video=save_depth_video,
                soft_seam_blend=soft_seam_blend,
                warp_grid_size=warp_grid_size,
                use_inpaint_lora=use_inpaint_lora,
                extra_loras=extra_loras,
                vae_tile_size=vae_tile_size,
                window_label=win_label,
                abort_callback=abort_callback,
                progress_callback=progress_callback,
            )
            if res is None or res[0] is None:
                return None, None
            right_win, depth_win = res
            right_win = right_win.cpu()
            if right_full is None:
                right_full = right_win.new_empty((3, frame_count, height, width))
                right_full[:, :stop].copy_(right_win)
            else:
                ov = min(window_overlap, int(right_win.shape[1]))
                if ov > 0:
                    right_full[:, start : start + ov].copy_(
                        crossfade_frames(right_full[:, start : start + ov], right_win[:, :ov])
                    )
                right_full[:, start + ov : stop].copy_(right_win[:, ov:])
            del right_win

            if save_depth_video and depth_win is not None:
                depth_win = depth_win.cpu()
                if depth_full is None:
                    depth_full = depth_win.new_empty((3, frame_count, depth_win.shape[2], depth_win.shape[3]))
                    depth_full[:, :stop].copy_(depth_win)
                else:
                    ov = min(window_overlap, int(depth_win.shape[1]))
                    if ov > 0:
                        depth_full[:, start : start + ov].copy_(
                            crossfade_frames(depth_full[:, start : start + ov], depth_win[:, :ov])
                        )
                    depth_full[:, start + ov : stop].copy_(depth_win[:, ov:])
                del depth_win

        if save_depth_video and depth_full is not None:
            _report(progress_callback, "Saving processed depth video")
            _save_depth_video_mp4(depth_full, fps=fps, frame_offset=frame_offset, source_path=source_path)
            del depth_full

        _report(progress_callback, "Composing stereo output")
        stereo_out = compose_stereo(left_uint8, right_full, stereo_layout)
        _report(progress_callback, "StereoGraft 3D complete")
        return stereo_out, None


RUNTIME = StereoGraftRuntime()


def load_model(variant: str, memory_profile: int = -1) -> None:
    RUNTIME.load(variant, memory_profile=memory_profile)


def release_model() -> None:
    RUNTIME.release()
