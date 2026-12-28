# Depth estimation wrapper for StereoGraft using Wan2GP's built-in Depth Anything V2 / V3
from __future__ import annotations

import gc
import os

import numpy as np
import torch


DEPTH_MODES = (
    ("Auto (DA3 if downloaded, else DA2 ViT-L)", "auto"),
    ("Depth Anything V2 ViT-L (Fast, Built-in)", "da2_vitl"),
    ("Depth Anything V3 Large (Paper Default)", "da3_large"),
)
DEPTH_MODE_VALUES = {value for _, value in DEPTH_MODES}


def _locate_optional_file(rel_path: str) -> str | None:
    try:
        from shared.utils import files_locator as fl

        found = fl.locate_file(rel_path, error_if_none=False)
        if found and os.path.isfile(found):
            return found
    except TypeError:
        try:
            from shared.utils import files_locator as fl

            found = fl.locate_file(rel_path)
            if found and os.path.isfile(found):
                return found
        except Exception:
            pass
    except Exception:
        pass
    return None


@torch.inference_mode()
def estimate_inverse_depth(
    video_cfhw: torch.Tensor,
    mode: str = "auto",
    device: torch.device | None = None,
    progress_callback=None,
) -> list[np.ndarray]:
    """Estimate per-frame inverse depth (larger = nearer) for a video tensor (3, F, H, W) uint8/float.

    Always frees the depth model from GPU memory before returning so LTX-2 has full VRAM.
    """
    mode = str(mode or "auto").strip().lower()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu") if device is None else torch.device(device)

    if video_cfhw.dtype == torch.uint8:
        frames_rgb = video_cfhw.permute(1, 2, 3, 0).detach().cpu().numpy()
    else:
        arr = video_cfhw.detach().float().cpu()
        if arr.min() < -0.1:
            arr = (arr.clamp(-1.0, 1.0) + 1.0) * 127.5
        elif arr.max() <= 1.05:
            arr = arr.clamp(0.0, 1.0) * 255.0
        frames_rgb = arr.round().clamp(0, 255).to(torch.uint8).permute(1, 2, 3, 0).numpy()

    frame_count, height, width = frames_rgb.shape[:3]

    # Resolve backend
    da3_path = _locate_optional_file("depth/depth_anything_v3_vitl_bf16.safetensors")
    da3_metric_path = _locate_optional_file("depth/depth_anything_v3_metric_large_bf16.safetensors")
    da2_vitl_path = _locate_optional_file("depth/depth_anything_v2_vitl.pth")
    da2_vitb_path = _locate_optional_file("depth/depth_anything_v2_vitb.pth")

    use_da3 = False
    da3_ckpt = None
    da3_name = "da3-large"
    if mode == "da3_large":
        if da3_path:
            use_da3, da3_ckpt, da3_name = True, da3_path, "da3-large"
        elif da3_metric_path:
            use_da3, da3_ckpt, da3_name = True, da3_metric_path, "da3metric-large"
        else:
            # Auto-download multi-view DA3 Large (bf16) from DeepBeepMeep/Wan2.1 into Wan2GP ckpts/depth/
            try:
                from huggingface_hub import hf_hub_download
                from shared.utils import files_locator as fl

                target_root = None
                try:
                    roots = fl.get_checkpoints_paths()
                    if roots:
                        target_root = roots[0]
                except Exception:
                    pass
                if not target_root:
                    target_root = os.path.join(os.getcwd(), "ckpts")
                os.makedirs(os.path.join(target_root, "depth"), exist_ok=True)
                if callable(progress_callback):
                    progress_callback("Downloading Depth Anything V3 Large (bf16)...")
                print("[StereoGraft] Downloading Depth Anything V3 Large (depth_anything_v3_vitl_bf16.safetensors)...")
                downloaded = hf_hub_download(
                    repo_id="DeepBeepMeep/Wan2.1",
                    filename="depth/depth_anything_v3_vitl_bf16.safetensors",
                    local_dir=target_root,
                )
                if downloaded and os.path.isfile(downloaded):
                    use_da3, da3_ckpt, da3_name = True, downloaded, "da3-large"
            except Exception as exc:
                print(f"[StereoGraft] Depth Anything V3 unavailable ({exc}), falling back to Depth Anything V2.")
    elif mode == "auto":
        if da3_path:
            use_da3, da3_ckpt, da3_name = True, da3_path, "da3-large"
        elif da3_metric_path:
            use_da3, da3_ckpt, da3_name = True, da3_metric_path, "da3metric-large"

    if use_da3 and da3_ckpt:
        if callable(progress_callback):
            progress_callback("Estimating depth (Depth Anything V3)")
        from preprocessing.depth_anything_v3.depth import (
            _load_da3,
            _run_da3_depth_prediction,
            _run_da3_prediction,
            resolve_da3_chunk_size,
        )

        model = None
        try:
            model = _load_da3(da3_ckpt, device, model_name=da3_name)
            chunk_size = resolve_da3_chunk_size(-1, device)
            # Cap DA3 processing resolution to its native 504px (upper_bound_resize):
            # avoids O(N^2) attention blowup (e.g. 966x560 taking 75s/chunk -> ~5-8s/chunk),
            # while DA3's _prediction_to_arrays cleanly bilinearly upsamples depth back to (H, W).
            da3_process_res = min(max(height, width), 504)
            if da3_name == "da3metric-large":
                depth = _run_da3_depth_prediction(model, frames_rgb, da3_process_res, chunk_size=chunk_size)
            else:
                depth, _, _, _ = _run_da3_prediction(
                    model, frames_rgb, da3_process_res, chunk_size=chunk_size, chunk_overlap=8
                )
            inv_depth = 1.0 / np.maximum(depth.astype(np.float32), 1e-6)
            return [inv_depth[i] for i in range(frame_count)]
        finally:
            if model is not None:
                model.to("cpu")
                del model
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    # Depth Anything V2 path (fast, already present in Wan2GP ckpts/depth/)
    variant = "vitl" if da2_vitl_path else "vitb"
    ckpt_path = da2_vitl_path or da2_vitb_path
    if not ckpt_path:
        raise FileNotFoundError(
            "No Depth Anything checkpoint found in ckpts/depth/ "
            "(expected depth_anything_v2_vitl.pth, depth_anything_v2_vitb.pth, or depth_anything_v3_*.safetensors)."
        )

    if callable(progress_callback):
        progress_callback(f"Estimating depth (Depth Anything V2 {variant.upper()})")

    from preprocessing.depth_anything_v2.depth import (
        DepthV2Annotator,
        depth_input,
        gpu_dtype,
        infer_frames,
    )

    annotator = None
    try:
        dtype = gpu_dtype(device)
        annotator = DepthV2Annotator(
            {"MODEL_VARIANT": variant, "PRETRAINED_MODEL": ckpt_path},
            device=device,
            dtype=dtype,
        )
        # DepthAnythingV2 natively predicts inverse depth (disparity): larger = nearer
        frames_list = [frames_rgb[i] for i in range(frame_count)]
        depths = infer_frames(
            annotator.model,
            frames_list,
            lambda frame: depth_input(frame.astype(np.float32) / 255.0, 518),
            height,
            width,
        )
        return [np.asarray(d, dtype=np.float32) for d in depths]
    finally:
        if annotator is not None:
            annotator.model.to("cpu")
            del annotator
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
