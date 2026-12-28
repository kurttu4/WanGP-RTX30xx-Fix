# -*- coding: utf-8 -*-
"""Zero-core-edit Wan2GP plugin that injects StereoGraft (2D -> 3D Stereo) into Media Flow and Postprocessing."""
from __future__ import annotations

import sys
from pathlib import Path

try:
    from shared.utils.plugins import WAN2GPPlugin
except ImportError:
    class WAN2GPPlugin:
        def __init__(self):
            self.name = ""
            self.version = "1.0.0"
            self.description = ""

        def request_global(self, name):
            pass


_HOOKED_UPSAMPLER = False
_HOOKED_MEDIA_FLOW = False

PRESET_SPECS = (
    (
        "StereoGraft 3D (2D to Stereo) - LTX 2.3 Distilled 1.1",
        {
            "model_type": "__system_flashvsr",
            "model_label": "WanGP System Video Postprocessing",
            "system_handler": "stereograft",
            "spatial_upsampling_method": "stereograft_ltx23",
            "target_ratio": "stereograft_ltx23",
            "chunk_size_seconds": 2.0,
            "prompt": "",
            "process": {
                "task": "stereo3d",
                "summary": (
                    "Training-free 2D-to-3D stereoscopic video conversion via StereoGraft "
                    "(LTX-2.3 Distilled 1.1 + Depth Anything). Supports SBS Full/Half and Red-Cyan Anaglyph."
                ),
            },
        },
    ),
    (
        "StereoGraft 3D (2D to Stereo) - LTX 2.5 Distilled",
        {
            "model_type": "__system_flashvsr",
            "model_label": "WanGP System Video Postprocessing",
            "system_handler": "stereograft",
            "spatial_upsampling_method": "stereograft_ltx25",
            "target_ratio": "stereograft_ltx25",
            "chunk_size_seconds": 2.0,
            "prompt": "",
            "process": {
                "task": "stereo3d",
                "summary": (
                    "Training-free 2D-to-3D stereoscopic video conversion via StereoGraft "
                    "(LTX-2.5 Distilled + Depth Anything). Supports SBS Full/Half and Red-Cyan Anaglyph."
                ),
            },
        },
    ),
)


def _register_spatial_processor() -> None:
    global _HOOKED_UPSAMPLER
    if _HOOKED_UPSAMPLER:
        return
    try:
        from postprocessing import spatial_upsamplers as upsampler_api
        from shared.utils import files_locator as fl
        from .wgp_bridge import StereoGraftBridge

        if any(isinstance(h, StereoGraftBridge) for h in getattr(upsampler_api, "_upsampler_handlers", [])):
            _HOOKED_UPSAMPLER = True
            return

        wgp = sys.modules.get("wgp")
        server_config = (
            getattr(upsampler_api, "_upsampler_server_config", None)
            or (getattr(wgp, "server_config", None) if wgp is not None else None)
            or {}
        )
        upsampler_api.register_upsampler(StereoGraftBridge(server_config, fl))
        _HOOKED_UPSAMPLER = True
        print("[StereoGraft] Registered spatial postprocessor (LTX-2.3 / LTX-2.5).")
    except Exception as exc:
        print(f"[StereoGraft] Failed to register spatial postprocessor: {exc}")


def _patch_media_flow_pair(catalog, system_handlers) -> bool:
    from .process_handler import HANDLER

    orig_get = system_handlers.get_system_handler
    if not getattr(orig_get, "_stereograft_wrapped", False):
        def _wrapped_get_system_handler(name: str | None):
            if str(name or "").strip().lower() == "stereograft":
                return HANDLER
            return orig_get(name)

        _wrapped_get_system_handler._stereograft_wrapped = True
        system_handlers.get_system_handler = _wrapped_get_system_handler

    plugin_dir = Path(__file__).resolve().parent
    for preset_name, raw_settings in PRESET_SPECS:
        if preset_name not in catalog.PROCESS_DEFINITIONS:
            catalog.PROCESS_DEFINITIONS[preset_name] = {
                "settings": dict(raw_settings),
                "path": str(plugin_dir / f"{preset_name}.json"),
                "media_kind": "video",
                "info": dict(raw_settings.get("process", {})),
            }
    return True


def _hook_media_flow() -> None:
    global _HOOKED_MEDIA_FLOW
    if _HOOKED_MEDIA_FLOW:
        return
    import importlib

    patched_any = False
    # Wan2GP imports plugins with plugins/ on sys.path (module name "media_flow"),
    # while external scripts may import "plugins.media_flow". Patch whichever is active.
    for prefix in ("media_flow", "plugins.media_flow"):
        try:
            if prefix == "plugins.media_flow" and "plugins.media_flow.process_catalog" not in sys.modules and patched_any:
                continue
            catalog = importlib.import_module(f"{prefix}.process_catalog")
            system_handlers = importlib.import_module(f"{prefix}.system_handlers")
            if _patch_media_flow_pair(catalog, system_handlers):
                patched_any = True
        except Exception:
            continue

    if patched_any:
        _HOOKED_MEDIA_FLOW = True
        print("[StereoGraft] Hooked into Media Flow (2 presets registered, 0 core files modified).")
    else:
        print("[StereoGraft] Media Flow not loaded yet; will retry in post_ui_setup.")


class StereoGraftPlugin(WAN2GPPlugin):
    def __init__(self):
        super().__init__()
        self.name = "StereoGraft (2D to 3D Stereo)"
        self.version = "1.0.0"
        self.description = (
            "Training-free Video-to-Stereo (3D SBS / Anaglyph) via Stereo Branching "
            "for LTX-2.3 & LTX-2.5 in Media Flow and Postprocessing."
        )

    def setup_ui(self):
        _register_spatial_processor()
        _hook_media_flow()

    def post_ui_setup(self, components: dict):
        # Ensure hooks are active even if Media Flow initialized after us
        _register_spatial_processor()
        _hook_media_flow()
