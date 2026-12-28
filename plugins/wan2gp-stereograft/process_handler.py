# Media Flow process handler for StereoGraft 2D-to-3D video conversion
from __future__ import annotations

from typing import Any

from shared.utils.virtual_media import build_virtual_media_path

from .runtime import DEFAULT_WINDOW_FRAMES, MODEL_TYPES, TEMPORAL_STRIDE, WINDOW_OVERLAP_FRAMES


class StereoGraftProcessHandler:
    system_handler = "stereograft"
    method = "stereograft_ltx23"
    model_type = "__system_flashvsr"
    model_label = "WanGP System Video Postprocessing"
    target_control_label = "Stereo Engine"
    default_target_control = "stereograft_ltx23"
    default_chunk_size_seconds = 2.0
    frame_step = TEMPORAL_STRIDE
    minimum_requested_frames = TEMPORAL_STRIDE + 1
    crossfade_overlap_outputs = True
    hide_chunk_size = False
    hide_sliding_window_overlap = True
    hide_output_resolution = True
    hide_prompt = False

    @staticmethod
    def config() -> dict[str, Any]:
        from postprocessing import spatial_upsamplers as upsampler_api

        try:
            cfg = upsampler_api.config_for_method("stereograft_ltx23")
            if isinstance(cfg, dict) and cfg:
                return cfg
        except Exception:
            pass
        return {"window_size": DEFAULT_WINDOW_FRAMES, "window_overlap": WINDOW_OVERLAP_FRAMES}

    @property
    def overlap_frames(self) -> int:
        return int(self.config().get("window_overlap", WINDOW_OVERLAP_FRAMES))

    def get_overlap_frames(self, chunk_frames: int) -> int:
        return max(0, min(self.overlap_frames, int(chunk_frames) - 1))

    def get_chunk_frames(self, selected_frame_count: int) -> int:
        win = int(self.config().get("window_size", DEFAULT_WINDOW_FRAMES))
        return max(self.minimum_requested_frames, min(win, int(selected_frame_count)))

    @staticmethod
    def normalize_target_control(value: str | None) -> str:
        raw = str(value or "").strip().lower().partition("*")[0]
        if raw in MODEL_TYPES:
            return raw
        return StereoGraftProcessHandler.default_target_control

    def target_control_choices_for_process(self, process_settings: dict) -> list[tuple[str, str]]:
        method = self.normalize_target_control(
            process_settings.get("target_ratio") or process_settings.get("spatial_upsampling_method")
        )
        label = "LTX 2.5 Distilled" if method == "stereograft_ltx25" else "LTX 2.3 Distilled 1.1"
        return [(label, method)]

    def target_control_default_for_process(self, process_settings: dict) -> str:
        return self.normalize_target_control(
            process_settings.get("target_ratio") or process_settings.get("spatial_upsampling_method")
        )

    def normalize_target_control_for_process(self, value: str | None, process_settings: dict) -> str:
        return self.normalize_target_control(
            value or process_settings.get("target_ratio") or process_settings.get("spatial_upsampling_method")
        )

    def output_resolution_token(self, value: str | None) -> str:
        method = self.normalize_target_control(value)
        return "stereo3d-ltx25" if method == "stereograft_ltx25" else "stereo3d-ltx23"

    def build_queue_settings(
        self,
        process_settings: dict,
        *,
        source_path: str,
        start_frame: int,
        frame_count: int,
        target_control: str,
        seed: int,
        continue_cache: Any,
        audio_track_no: int | None = None,
    ) -> dict:
        method = self.normalize_target_control_for_process(target_control, process_settings)
        video_path = build_virtual_media_path(
            source_path,
            start_frame=start_frame,
            end_frame=start_frame + frame_count - 1,
            audio_track_no=audio_track_no,
        )
        api_options = dict(process_settings.get("_api", {})) if isinstance(process_settings.get("_api"), dict) else {}
        api_options.update(
            {
                "return_media": True,
                "suppress_source_audio": False,
                "suppress_metadata_images": True,
                "upsampler_frame_offset": int(start_frame),
            }
        )
        settings = dict(process_settings)
        settings.update(
            {
                "mode": "edit_postprocessing",
                "model_type": self.model_type,
                "image_mode": 0,
                "video_source": video_path,
                "video_length": int(frame_count),
                "keep_frames_video_source": str(int(frame_count)),
                "temporal_upsampling": "",
                "spatial_upsampling": method,
                "film_grain_intensity": 0,
                "film_grain_saturation": 0.5,
                "postprocess_audio": "",
                "repeat_generation": 1,
                "batch_size": 1,
                "seed": int(settings.get("seed", seed or 0)),
                "_api": api_options,
            }
        )
        return settings

    @staticmethod
    def supports_continue_cache() -> bool:
        return False

    @staticmethod
    def supports_continue_cache_for_target(value: str | None) -> bool:
        return False


HANDLER = StereoGraftProcessHandler()
