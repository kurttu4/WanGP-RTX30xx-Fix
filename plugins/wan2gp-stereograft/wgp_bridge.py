# Spatial postprocessor bridge registering StereoGraft in Wan2GP Postprocessing & Media Flow
from __future__ import annotations

import sys
from typing import Any, Callable

from postprocessing.spatial_upsamplers import (
    PARAMETER_UI_LATE_POSTPROCESSING,
    PARAMETER_UI_MEDIA_FLOW,
    PARAMETER_UI_POSTPROCESSING,
    POSTPROCESSING_CATEGORY_REFINER,
    SimpleScaleSuffixMixin,
    UPSAMPLER_PROFILE_VIDEO,
    UPSAMPLER_TYPE_POSTPROCESSING,
)

from .core import STEREO_LAYOUTS
from .depth import DEPTH_MODES, DEPTH_MODE_VALUES
from .runtime import (
    DEFAULT_WINDOW_FRAMES,
    MAX_WINDOW_FRAMES,
    MODEL_TYPES,
    RUNTIME_NAME,
    TEMPORAL_STRIDE,
    WINDOW_OVERLAP_FRAMES,
)

DEFAULT_PROMPT = "a natural video scene, sharp focus, realistic motion"
WARP_GRID_CHOICES = (
    ("1 px (Pixel-Accurate)", "1"),
    ("4 px (Fine Blocks)", "4"),
    ("8 px (Smooth Blocks)", "8"),
    ("16 px (Medium Blocks)", "16"),
    ("32 px (Classic LTX Latent)", "32"),
)


def _stereo_parameters() -> list[dict[str, Any]]:
    ui_targets = (PARAMETER_UI_POSTPROCESSING, PARAMETER_UI_LATE_POSTPROCESSING, PARAMETER_UI_MEDIA_FLOW)
    return [
        {
            "name": "stereo_layout",
            "setting": "stereo_layout",
            "type": "string",
            "component": "dropdown",
            "choices": list(STEREO_LAYOUTS),
            "default": "sbs_full",
            "label": "Stereo Output Format",
            "description": "Side-by-Side Full (2x width), Side-by-Side Half (VR/TV), Red-Cyan Anaglyph, or Right Eye Only.",
            "ui": ui_targets,
            "required": False,
        },
        {
            "name": "max_disparity",
            "setting": "max_disparity",
            "type": "number",
            "component": "slider",
            "minimum": 16,
            "maximum": 96,
            "step": 4,
            "default": 32,
            "label": "Stereo Strength (Max Disparity px)",
            "description": "Maximum horizontal shift in pixels for the nearest objects. 32 is the paper default; 48-64 for stronger 3D on wide shots.",
            "ui": ui_targets,
            "required": False,
        },
        {
            "name": "stereo_steps",
            "setting": "stereo_steps",
            "type": "integer",
            "component": "slider",
            "minimum": 8,
            "maximum": 100,
            "step": 2,
            "default": 16,
            "label": "Euler Steps",
            "description": "12-16 is fast for distilled models (8-11 right-eye steps); 50-100 matches full paper inversion.",
            "ui": ui_targets,
            "required": False,
        },
        {
            "name": "warp_grid_size",
            "setting": "warp_grid_size",
            "type": "string",
            "component": "dropdown",
            "choices": list(WARP_GRID_CHOICES),
            "default": "1",
            "label": "Warp Grid Size (px)",
            "description": "1 px = exact pixel-accurate warp; 4/8/16 px = smooth edge contours; 32 px = classic LTX latent blocks.",
            "ui": ui_targets,
            "required": False,
        },
        {
            "name": "extra_loras",
            "setting": "extra_loras",
            "type": "string",
            "component": "textbox",
            "default": "",
            "lines": 1,
            "label": "Extra LoRAs (optional, comma-separated)",
            "description": "Stack extra LoRAs on top of In-Outpainting (e.g. style.safetensors:0.8, detail.safetensors:0.5). Searches loras/ltx2/, ckpts/, or full paths.",
            "ui": ui_targets,
            "required": False,
        },
    ]


class StereoGraftBridge(SimpleScaleSuffixMixin):
    METHODS = (
        ("StereoGraft 3D - LTX 2.3 Distilled 1.1", "stereograft_ltx23"),
        ("StereoGraft 3D - LTX 2.5 Distilled", "stereograft_ltx25"),
    )
    MULTIPLIERS: dict[str, tuple[float, ...]] = {}
    MIN_WINDOW_FRAMES = TEMPORAL_STRIDE + 1
    WINDOW_SIZE_VALUES = tuple(range(MIN_WINDOW_FRAMES, MAX_WINDOW_FRAMES + 1, TEMPORAL_STRIDE))
    WINDOW_OVERLAP_VALUES = tuple(range(1, MAX_WINDOW_FRAMES, TEMPORAL_STRIDE))
    MEMORY_PROFILE_CHOICES = (
        ("Use WanGP Default Video Profile (Recommended)", -1),
        ("Profile 0 - AutoRAM_AutoVRAM", 0),
        ("Profile 1 - HighRAM_HighVRAM", 1),
        ("Profile 2 - HighRAM_LowVRAM", 2),
        ("Profile 3 - LowRAM_HighVRAM", 3),
        ("Profile 4 - LowRAM_LowVRAM (Pinned RAM)", 4),
        ("Profile 5 - VerylowRAM_LowVRAM", 5),
    )
    MEMORY_PROFILE_VALUES = {-1, 0, 1, 2, 3, 4, 5}

    def __init__(self, server_config: dict[str, Any], files_locator):
        self.server_config = server_config
        self.files_locator = files_locator

    @classmethod
    def default_config(cls) -> dict[str, Any]:
        return {
            "window_size": DEFAULT_WINDOW_FRAMES,
            "window_overlap": WINDOW_OVERLAP_FRAMES,
            "memory_profile": -1,
            "depth_mode": "auto",
            "use_inpaint_lora": True,
            "save_depth_video": False,
            "soft_seam_blend": True,
        }

    @classmethod
    def normalize_config_section(cls, config: dict[str, Any]) -> dict[str, Any]:
        normalized = cls.default_config()
        normalized.update(config or {})
        normalized.pop("version", None)
        try:
            ws = int(normalized["window_size"])
        except (TypeError, ValueError):
            ws = DEFAULT_WINDOW_FRAMES
        try:
            ov = int(normalized["window_overlap"])
        except (TypeError, ValueError):
            ov = WINDOW_OVERLAP_FRAMES
        try:
            mp = int(normalized.get("memory_profile", -1))
        except (TypeError, ValueError):
            mp = -1
        dm = str(normalized.get("depth_mode", "auto") or "auto").strip().lower()
        normalized["window_size"] = ws if ws in cls.WINDOW_SIZE_VALUES else DEFAULT_WINDOW_FRAMES
        normalized["window_overlap"] = ov if ov in cls.WINDOW_OVERLAP_VALUES else WINDOW_OVERLAP_FRAMES
        if normalized["window_overlap"] >= normalized["window_size"]:
            normalized["window_overlap"] = max(1, normalized["window_size"] - TEMPORAL_STRIDE)
        normalized["memory_profile"] = mp if mp in cls.MEMORY_PROFILE_VALUES else -1
        normalized["depth_mode"] = dm if dm in DEPTH_MODE_VALUES else "auto"
        normalized["use_inpaint_lora"] = bool(normalized.get("use_inpaint_lora", True))
        normalized["save_depth_video"] = bool(normalized.get("save_depth_video", False))
        normalized["soft_seam_blend"] = bool(normalized.get("soft_seam_blend", True))
        normalized.pop("pixel_accurate_warp", None)
        normalized.pop("warp_grid_size", None)
        return normalized

    def config(self) -> dict[str, Any]:
        from postprocessing import spatial_upsamplers as upsampler_api

        return upsampler_api.read_config_section(self.server_config, self)

    def create_config_ui(self, gr, config: dict[str, Any], *, lock_config: bool = False):
        with gr.Group():
            with gr.Row():
                window_size = gr.Slider(
                    self.MIN_WINDOW_FRAMES,
                    MAX_WINDOW_FRAMES,
                    value=config["window_size"],
                    step=TEMPORAL_STRIDE,
                    label="StereoGraft Window Size (Frames)",
                    info="Max chunk size in frames (49 recommended for 12 GB VRAM).",
                    interactive=not lock_config,
                )
                window_overlap = gr.Slider(
                    1,
                    max(1, config["window_size"] - TEMPORAL_STRIDE),
                    value=config["window_overlap"],
                    step=TEMPORAL_STRIDE,
                    label="StereoGraft Window Overlap (Frames)",
                    info="Frames crossfaded between consecutive windows.",
                    interactive=not lock_config,
                )
            with gr.Row():
                memory_profile = gr.Dropdown(
                    choices=list(self.MEMORY_PROFILE_CHOICES),
                    value=int(config.get("memory_profile", -1)),
                    label="StereoGraft MMGP Memory Profile",
                    info="Use WanGP Default Video Profile (e.g. Profile 4 with pinned RAM, avoids SSD streaming) or override with a specific profile 0..5.",
                    interactive=not lock_config,
                )
                depth_mode = gr.Dropdown(
                    choices=list(DEPTH_MODES),
                    value=str(config.get("depth_mode", "auto") or "auto"),
                    label="StereoGraft Depth Estimator",
                    info="Auto uses Depth Anything V3 Large if downloaded, otherwise built-in Depth Anything V2 ViT-L.",
                    interactive=not lock_config,
                )
            with gr.Row():
                use_inpaint_lora = gr.Checkbox(
                    value=bool(config.get("use_inpaint_lora", True)),
                    label="Context-Aware In-Outpainting IC-LoRA (Recommended)",
                    info="Uses LTX In-Outpainting IC-LoRA + 7-level Laplacian Pyramid Blend to invent missing backgrounds (doorframes, walls, frame edges) from scene context in 8 steps.",
                    interactive=not lock_config,
                )
            with gr.Row():
                save_depth_video = gr.Checkbox(
                    value=bool(config.get("save_depth_video", False)),
                    label="Save Processed Depth Video",
                    info="Saves the 2-panel debug video (Depth Map | Warped Input + Holes) alongside outputs.",
                    interactive=not lock_config,
                )
                soft_seam_blend = gr.Checkbox(
                    value=bool(config.get("soft_seam_blend", True)),
                    label="Soft Seam Blend (Feathering)",
                    info="Feathers hole boundaries smoothly (used when In-Outpainting IC-LoRA is disabled or in 32px mode).",
                    interactive=not lock_config,
                )

        def _update_ov(new_ws, cur_ov):
            maximum = max(1, int(new_ws) - TEMPORAL_STRIDE)
            return gr.update(maximum=maximum, value=min(int(cur_ov), maximum))

        window_size.change(_update_ov, inputs=[window_size, window_overlap], outputs=window_overlap)
        return [
            ("window_size", window_size),
            ("window_overlap", window_overlap),
            ("memory_profile", memory_profile),
            ("depth_mode", depth_mode),
            ("use_inpaint_lora", use_inpaint_lora),
            ("save_depth_video", save_depth_video),
            ("soft_seam_blend", soft_seam_blend),
        ]

    @classmethod
    def query_upsampler_def(cls) -> dict[str, Any]:
        params = _stereo_parameters()
        return {
            "name": RUNTIME_NAME,
            "upsampler_types": (UPSAMPLER_TYPE_POSTPROCESSING,),
            "media": ("video",),
            "profile": UPSAMPLER_PROFILE_VIDEO,
            "config_key": "stereograft",
            "pos": 48,
            "method_pos": {"stereograft_ltx23": 48, "stereograft_ltx25": 49},
            "methods": list(cls.METHODS),
            "vae_methods": [],
            "multipliers": cls.MULTIPLIERS,
            "default_spatial_upsampling": "stereograft_ltx23",
            "default_prompt": DEFAULT_PROMPT,
            "source_audio_conditioning": False,
            "postprocessing_category": POSTPROCESSING_CATEGORY_REFINER,
            "description": (
                "Training-free Video-to-Stereo (3D SBS / Anaglyph) via Stereo Branching "
                "using LTX-2.3 or LTX-2.5 with Wan2GP mmgp VRAM offloading."
            ),
            "method_descriptions": {
                "stereograft_ltx23": "Convert 2D video into 3D stereoscopic video using LTX-2.3 Distilled 1.1 + Depth Anything.",
                "stereograft_ltx25": "Convert 2D video into 3D stereoscopic video using LTX-2.5 Distilled + Depth Anything.",
            },
            "method_parameters": {
                "stereograft_ltx23": params,
                "stereograft_ltx25": params,
            },
        }

    def enabled(self) -> bool:
        return True

    def query_chunking(self, spatial_upsampling):
        from .process_handler import HANDLER

        return HANDLER

    def validate_upsampling(self, spatial_upsampling, image_mode: int) -> str:
        if image_mode:
            return "StereoGraft is available for videos only"
        split = self.split_value(spatial_upsampling)
        if split is None or split[0] not in MODEL_TYPES:
            return f"Unknown StereoGraft method: {spatial_upsampling}"
        return ""

    def download(
        self,
        process_files: Callable[..., Any],
        send_cmd=None,
        status_text: str | None = None,
        spatial_upsampling=None,
    ) -> bool:
        split = self.split_value(spatial_upsampling)
        if split is None or split[0] not in MODEL_TYPES:
            return False
        wgp = sys.modules.get("wgp")
        if wgp is None:
            return False
        from shared.utils.download import send_download_status

        send_download_status(send_cmd, status_text)
        model_type = MODEL_TYPES[split[0]]
        model_def = wgp.get_model_def(model_type)
        transformer = wgp.get_model_filename(
            model_type, wgp.transformer_quantization, wgp.transformer_dtype_policy, model_def=model_def
        )
        wgp.download_models(transformer, model_type, 0, -1, model_def=model_def)
        text_encoder_urls = wgp.get_model_recursive_prop(
            model_type, "text_encoder_URLs", return_list=True, model_def=model_def
        )
        text_encoder = wgp.get_model_filename(
            model_type, wgp.text_encoder_quantization, wgp.transformer_dtype_policy, URLs=text_encoder_urls
        )
        wgp.download_models(
            text_encoder, model_type, 2, -1, force_path=model_def["text_encoder_folder"], model_def=model_def
        )
        return True

    def load_upsampler(self, spatial_upsampling, *, process_files: Callable[..., Any], **kwargs):
        error = self.validate_upsampling(spatial_upsampling, 0)
        if error:
            raise ValueError(error)
        self.download(process_files, spatial_upsampling=spatial_upsampling)
        from .runtime import load_model

        cfg = self.config()
        load_model(self.split_value(spatial_upsampling)[0], memory_profile=int(cfg.get("memory_profile", -1)))

    def upscale(
        self,
        sample,
        spatial_upsampling,
        *,
        vae_config: int = 0,
        vae_tile_size=None,
        seed=0,
        fps=24.0,
        prompt="",
        stereo_layout="sbs_full",
        max_disparity=32,
        stereo_steps=16,
        invert_iters=2,
        warp_grid_size="1",
        extra_loras="",
        depth_mode=None,
        still_image=False,
        abort_callback=None,
        progress_callback=None,
        **kwargs,
    ):
        if still_image:
            raise ValueError("StereoGraft is available for videos only")
        split = self.split_value(spatial_upsampling)
        if split is None or split[0] not in MODEL_TYPES:
            raise ValueError(f"Unknown StereoGraft method: {spatial_upsampling}")

        from .runtime import RUNTIME, load_model

        cfg = self.config()
        load_model(split[0], memory_profile=int(cfg.get("memory_profile", -1)))
        steps_int = int(stereo_steps or 16)
        inv_iters = int(invert_iters) if invert_iters else (3 if steps_int >= 50 else 2)
        try:
            grid_px = int(str(warp_grid_size or "1").strip())
        except (TypeError, ValueError):
            grid_px = 1
        resolved_depth = str(depth_mode or cfg.get("depth_mode", "auto") or "auto")
        source_path = str(kwargs.get("source_audio_path") or "").strip()
        if not source_path:
            try:
                from .process_handler import HANDLER

                source_path = str(getattr(HANDLER, "last_source_path", "") or "").strip()
            except Exception:
                source_path = ""
        return RUNTIME.convert_to_stereo(
            sample,
            prompt=prompt,
            seed=int(seed or 0),
            fps=float(fps or 24.0),
            steps=steps_int,
            invert_iters=inv_iters,
            max_disparity=float(max_disparity or 32.0),
            padding=1,
            stereo_layout=str(stereo_layout or "sbs_full"),
            depth_mode=resolved_depth,
            window_size=int(cfg.get("window_size", DEFAULT_WINDOW_FRAMES)),
            window_overlap=int(cfg.get("window_overlap", WINDOW_OVERLAP_FRAMES)),
            save_depth_video=bool(cfg.get("save_depth_video", False)),
            soft_seam_blend=bool(cfg.get("soft_seam_blend", True)),
            warp_grid_size=grid_px,
            use_inpaint_lora=bool(cfg.get("use_inpaint_lora", True)),
            extra_loras=str(extra_loras or ""),
            source_path=source_path,
            frame_offset=int(kwargs.get("frame_offset", 0) or 0),
            vae_config=int(vae_config or 0),
            vae_tile_size=vae_tile_size,
            abort_callback=abort_callback,
            progress_callback=progress_callback,
        )

    def release_vram(self) -> None:
        from .runtime import release_model

        release_model()
