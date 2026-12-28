# StereoGraft for Wan2GP (Media Flow & Postprocessing)

Training-free **2D-to-3D Stereoscopic Video** plugin for [Wan2GP](https://github.com/deepbeepmeep/Wan2GP), bringing [StereoGraft](https://github.com/IsraelBenDavid/StereoGraft) (*Ben David et al., 2026*) directly into **Media Flow** and **Postprocessing** — with **zero modifications to Wan2GP core files**.

## Features

- **Zero core edits:** Hooks into `Media Flow` and `postprocessing.spatial_upsamplers` dynamically at startup. Safe across Wan2GP updates.
- **Consumer GPU friendly (12 GB+ VRAM):** Runs on Wan2GP's quantized **LTX-2.3 Distilled 1.1 (22B)** and **LTX-2.5 Distilled (22B)** via `mmgp` VRAM offloading.
- **Long video support:** Inherits Media Flow's chunking, overlap crossfading, batch queue, audio muxing, and stop/resume.
- **Built-in depth estimation:** Uses Wan2GP's built-in **Depth Anything V3** (if downloaded) or **Depth Anything V2 ViT-L** automatically, freeing VRAM before running LTX-2.
- **Multiple 3D output formats:**
  - `Side-by-Side Full (2x Width)`
  - `Side-by-Side Half (Original Width)` — VR headsets & 3D TVs
  - `Red-Cyan Anaglyph`
  - `Right Eye Only`

## Installation

### Option 1: Wan2GP Plugin Manager (Recommended)
1. Open **Wan2GP → Plugin Manager**.
2. Paste this repository URL into **Install from URL** and install.
3. Enable **StereoGraft (2D to 3D Stereo)** and restart Wan2GP.

### Option 2: Manual
Clone into your Wan2GP `plugins` directory:
```bash
cd Wan2GP/plugins
git clone https://github.com/kurttu4/wan2gp-stereograft.git
```
Then enable `wan2gp-stereograft` in Wan2GP's Plugin Manager and restart.

## Usage (Media Flow)

1. Open the **Media Flow** tab and select **Video**.
2. Under **Model**, choose **`WanGP System Video Postprocessing`**.
3. Pick one of the presets:
   - **`StereoGraft 3D (2D to Stereo) - LTX 2.3 Distilled 1.1`**
   - **`StereoGraft 3D (2D to Stereo) - LTX 2.5 Distilled`**
4. Adjust parameters as needed:
   - **Stereo Output Format:** `sbs_full`, `sbs_half`, `anaglyph`, or `right_only`
   - **Stereo Strength (Max Disparity px):** `32–48` for comfortable 3D, `64` for stronger depth on distilled models
   - **Euler Steps:** `16–24` (fast distilled) up to `50–100` (paper quality)
   - **Inversion Iterations:** `2` (default) or `3`
   - **Depth Estimator:** `Auto`, `Depth Anything V2 ViT-L`, or `Depth Anything V3 Large`
5. Select your input video and click **Start Process**.

> **Tip:** For best depth consistency, avoid hard scene cuts inside a single chunk (Depth Anything normalizes depth per window).

## Credits & License

- Algorithm adapted from **StereoGraft: Training-Free Text-To-Stereo Video Generation Via Stereo Branching** — [Paper (arXiv:2612.29130)](https://arxiv.org/abs/2612.29130) · [Official Repo](https://github.com/IsraelBenDavid/StereoGraft) (MIT License).
- Plugin code released under the [MIT License](LICENSE). Model weights (LTX-2.3 / LTX-2.5, Gemma, Depth Anything) remain subject to their respective licenses.
