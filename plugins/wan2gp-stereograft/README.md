# StereoGraft for Wan2GP (Media Flow & Postprocessing)

Training-free **2D-to-3D Stereoscopic Video** plugin for [Wan2GP](https://github.com/deepbeepmeep/Wan2GP), bringing [StereoGraft](https://github.com/IsraelBenDavid/StereoGraft) (*Ben David et al., 2026*) and **1x1 Pixel-Accurate Depth Warp + Context-Aware LTX In-Outpainting** directly into **Media Flow** — with **zero modifications to Wan2GP core files**.

## Features

- **Zero core edits:** Hooks into `Media Flow` and `postprocessing.spatial_upsamplers` dynamically at startup. Safe across Wan2GP updates.
- **Cinema-grade 1x1 Pixel Warp + Context-Aware In-Outpainting (Default):**
  - Exact 1x1 pixel z-buffer depth warping with flying-pixel cleanup and horizontal surface-crack filtering — keeps doorframes, walls, and limb contours razor-sharp.
  - Uses LTX's native **`in-outpainting` IC-LoRA** (`ltx-2.3-22b-ic-lora-in-outpainting-0.9.safetensors`) + **7-level Laplacian Pyramid Blend** to invent missing backgrounds (behind elbows, hair, and frame edges) from scene context in **8 steps**.
  - Also supports classic `32 px` StereoGraft latent-branching mode.
- **Consumer GPU friendly (12 GB+ VRAM):** Runs on Wan2GP's quantized **LTX-2.3 Distilled 1.1 (22B)** and **LTX-2.5 Distilled (22B)** via `mmgp` VRAM offloading (tested on RTX 3060 12 GB).
- **Multi-LoRA stacking:** Stack one or more extra LoRAs directly from Media Flow (`file1.safetensors:0.8, file2.safetensors:0.5`).
- **Built-in Depth Anything V3 & V2:** Uses Wan2GP's built-in **Depth Anything V3 Large** (auto-downloaded if missing) or **Depth Anything V2 ViT-L**, freeing VRAM before running LTX-2.
- **Long video support:** Inherits Media Flow's chunking (`Chunk Size`), overlap crossfading, batch queue, audio muxing, and `Continue` resume.
- **Multiple 3D output formats:**
  - `Side-by-Side Full (2x Width)`
  - `Side-by-Side Half (Original Width)` — VR headsets & 3D TVs
  - `Red-Cyan Anaglyph`
  - `Right Eye Only`

## Installation

### Option 1: Wan2GP Plugin Manager (Recommended)
1. Open **Wan2GP → Plugin Manager**.
2. Paste `https://github.com/kurttu4/wan2gp-stereograft` into **Install from URL** and install.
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
   - **`StereoGraft 3D (2D to Stereo) - LTX 2.5 Distilled`** (Recommended)
   - **`StereoGraft 3D (2D to Stereo) - LTX 2.3 Distilled 1.1`**
4. Configure controls right on the Media Flow page (**3. Output**):
   - **Stereo Strength (Max Disparity px):** `32` (default) — comfortable 3D; `48–64` for stronger depth on wide shots.
   - **Euler Steps:** `8` (recommended with Context-Aware In-Outpainting IC-LoRA on distilled models).
   - **Stereo Output Format:** `Side-by-Side Full`, `Side-by-Side Half`, `Red-Cyan Anaglyph`, or `Right Eye Only`.
   - **Warp Grid Size (px):** `1 px` (recommended) / `4 px` / `8 px` / `16 px` (smooth contours) / `32 px` (classic StereoGraft latent cells).
   - **Extra LoRAs (optional):** comma-separated list with optional strength, e.g. `my_style.safetensors:0.8, detail.safetensors:0.5` (searches `loras/ltx2/`, `ckpts/`, or full paths).
5. Static settings live in **Configuration → Extensions → StereoGraft 3D (LTX-2)**:
   - **Window Size / Overlap (Frames):** max chunk ceiling (default `49` frames for 12 GB VRAM) and crossfade overlap.
   - **StereoGraft Depth Estimator:** `Auto` (DA3 Large if downloaded, else DA2 ViT-L), `DA2 ViT-L`, or `DA3 Large`.
   - **Context-Aware In-Outpainting IC-LoRA:** enabled by default.
   - **Save Processed Depth Video:** optional 2-panel debug video (`Depth Map | Warped Input + Holes`).

## Credits & License

- StereoGraft core geometry & donor-chain adapted from **StereoGraft: Training-Free Text-To-Stereo Video Generation Via Stereo Branching** — [Paper (arXiv:2612.29130)](https://arxiv.org/abs/2612.29130) · [Official Repo](https://github.com/IsraelBenDavid/StereoGraft) (MIT License).
- Plugin code released under the [MIT License](LICENSE). Model weights (LTX-2.3 / LTX-2.5, IC-LoRAs, Gemma, Depth Anything) remain subject to their respective licenses.
