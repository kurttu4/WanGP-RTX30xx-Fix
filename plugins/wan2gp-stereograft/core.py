# Adapted from StereoGraft (Ben David et al., 2026, MIT License)
# https://github.com/IsraelBenDavid/StereoGraft
"""Core StereoGraft geometry, donor-chain warping, schedule helpers, and stereo composition."""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

HOLE_SEED_OFFSET = 555001
PAD_SEED_OFFSET = 838001
REFRESH_SEED_STRIDE = 7919

STEREO_LAYOUTS = (
    ("Side-by-Side Full (2x Width)", "sbs_full"),
    ("Side-by-Side Half (Original Width)", "sbs_half"),
    ("Red-Cyan Anaglyph", "anaglyph"),
    ("Right Eye Only", "right_only"),
)
STEREO_LAYOUT_VALUES = {value for _, value in STEREO_LAYOUTS}


def clip_depth_range(depths) -> tuple[float, float]:
    """Robust (z_min, z_max) over every frame of a clip using 2nd..95th percentiles.

    Prevents a tiny bright floor/foreground corner from compressing the main subject down
    to the 0.5 cell-rounding cliff (which splits subjects into jagged 32x32 blocks).
    """
    samples = []
    for x in depths:
        arr = np.asarray(x, dtype=np.float32)
        if arr.ndim == 2 and arr.shape[0] >= 128 and arr.shape[1] >= 128:
            arr = arr[::4, ::4]
        samples.append(arr.ravel())
    d = np.concatenate(samples) if samples else np.empty(0, dtype=np.float32)
    d = d[np.isfinite(d)]
    if d.size == 0:
        return 0.0, 1.0
    lo, hi = np.percentile(d, [2.0, 95.0])
    if hi <= lo + 1e-6:
        lo, hi = float(d.min()), float(d.max())
    return float(lo), float(hi)


def normalize_depth(depth, lo: float, hi: float) -> np.ndarray:
    """Map inverse depth to [0, 1] with 0 = farthest and 1 = nearest."""
    d = np.asarray(depth, dtype=np.float32)
    n = (d - lo) / (hi - lo + 1e-8)
    return np.clip(n, 0.0, 1.0)


def _frame_for_latent(fl: int, f_lat: int, n_pix: int) -> int:
    p = 0 if f_lat <= 1 else int(round(fl / (f_lat - 1) * (n_pix - 1)))
    return max(0, min(n_pix - 1, p))


def disparity_cells(depths, latent_grid, image_width: int, max_disparity_px: float) -> torch.Tensor:
    """Per-cell disparity (F, H, W) in latent cells from per-frame inverse depth maps.

    Uses foreground-preserving max pooling across each 32x32 latent cell (and across the
    8-frame temporal bin) so border cells of foreground objects shift WITH the object
    instead of staying behind at w=0 and bleeding doubled edges into disocclusion holes.
    """
    with torch.device("cpu"):
        f_lat, h_lat, w_lat = (int(v) for v in latent_grid)
        lo, hi = clip_depth_range(depths)
        scale = float(image_width) / float(w_lat)
        n_pix = len(depths)
        out = torch.zeros(f_lat, h_lat, w_lat, dtype=torch.float32)
        for fl in range(f_lat):
            # Gather the pixel frames belonging to this latent temporal bin
            if f_lat <= 1 or n_pix <= 1:
                idx_range = [0]
            else:
                c = fl / (f_lat - 1) * (n_pix - 1)
                half_bin = max(0.5, 0.5 * (n_pix - 1) / (f_lat - 1))
                start_i = max(0, int(round(c - half_bin)))
                end_i = min(n_pix - 1, int(round(c + half_bin)))
                idx_range = list(range(start_i, end_i + 1))

            # Blend avg + max per 32x32 cell: shifts real foreground borders (>=23% coverage)
            # cleanly with the subject, without letting a tiny 2px elbow/fingertip graze
            # drag straight background geometry (doorframes, lamps) sideways.
            bin_grids = []
            for pi in idx_range:
                n = normalize_depth(depths[pi], lo, hi)
                disp_px = np.ascontiguousarray(n * float(max_disparity_px), dtype=np.float32)
                t = torch.from_numpy(disp_px)[None, None]
                grid_max = F.adaptive_max_pool2d(t, output_size=(h_lat, w_lat))[0, 0]
                grid_avg = F.adaptive_avg_pool2d(t, output_size=(h_lat, w_lat))[0, 0]
                bin_grids.append(0.65 * grid_avg + 0.35 * grid_max)
            stacked = torch.stack(bin_grids, dim=0)
            # Temporal max ensures fast-moving hands/limbs inside an 8-frame LTX latent block
            # are never sliced off even if they occupy a cell for only 1-2 frames.
            grid = stacked.max(dim=0).values if stacked.shape[0] > 1 else stacked[0]
            out[fl] = grid / scale
        return out


def shift_cells(disp: torch.Tensor) -> torch.Tensor:
    return torch.round(disp).to(torch.long)


def _destinations(w_hw: torch.Tensor):
    H, W = int(w_hw.shape[0]), int(w_hw.shape[1])
    n = H * W
    dx = -w_hw.reshape(n)
    idx = torch.arange(n, device=w_hw.device)
    py, px = idx // W, idx % W
    fdx = px + dx
    valid = (fdx >= 0) & (fdx < W)
    fdest = py * W + fdx.clamp(0, W - 1)
    return idx, dx, valid, fdest


def hole_mask(disp: torch.Tensor) -> torch.Tensor:
    w = shift_cells(disp)
    out = []
    for f in range(int(w.shape[0])):
        H, W = int(w.shape[1]), int(w.shape[2])
        _, _, valid, fdest = _destinations(w[f])
        covered = torch.zeros(H * W, dtype=torch.bool, device=w.device)
        covered[fdest[valid]] = True
        out.append((~covered).reshape(H, W))
    return torch.stack(out)


def _nearest_background_col(bg_valid_hw: torch.Tensor) -> torch.Tensor:
    """Column of the nearest valid background cell in the same row (preferring right, falling back to left, or W if none)."""
    H, W = bg_valid_hw.shape
    device = bg_valid_hw.device
    col = torch.arange(W, device=device).expand(H, W)
    # Nearest valid background at or to the right
    cand_r = torch.where(bg_valid_hw, col, torch.full_like(col, W))
    near_r = torch.flip(torch.cummin(torch.flip(cand_r, dims=[1]), dim=1).values, dims=[1])
    # Nearest valid background to the left (fallback when only foreground sits to the right)
    cand_l = torch.where(bg_valid_hw, col, torch.full_like(col, -1))
    near_l = torch.cummax(cand_l, dim=1).values
    has_r = near_r < W
    has_l = near_l >= 0
    return torch.where(has_r, near_r, torch.where(has_l, near_l, torch.full_like(col, W)))


@torch.no_grad()
def _shift_frame(latent: torch.Tensor, w_hw: torch.Tensor, background=None, sigma=None, generator=None):
    C, H, W = latent.shape
    n = H * W
    device = latent.device
    flat = latent.to(torch.float32).reshape(C, n)
    idx, dx, valid, fdest = _destinations(w_hw)
    e_src, e_dst = idx[valid], fdest[valid]

    covered = torch.zeros(n, dtype=torch.bool, device=device)
    covered[e_dst] = True
    key = dx[valid].abs() * n + e_src
    best = torch.full((n,), -1, dtype=key.dtype, device=device)
    best.scatter_reduce_(0, e_dst, key, reduce="amax", include_self=True)
    win = key == best[e_dst]
    src_of_dest = torch.zeros(n, dtype=torch.long, device=device)
    src_of_dest[e_dst[win]] = e_src[win]

    # Mark destination cells that received a shifted foreground cell (dx != 0)
    fg_dest = torch.zeros(n, dtype=torch.bool, device=device)
    fg_win = win & (dx[valid] != 0)
    fg_dest[e_dst[fg_win]] = True

    out = flat[:, src_of_dest]
    hole = ~covered
    if background is None or not bool(hole.any()):
        return out.reshape(C, H, W)

    # Fill holes ONLY from covered background cells (never copy another foreground hand/head into a hole!)
    bg_valid_hw = (covered & ~fg_dest).reshape(H, W)
    nb_col = _nearest_background_col(bg_valid_hw)
    rows = idx // W
    nb_flat = rows * W + nb_col.reshape(n).clamp(max=W - 1)
    has_nb = (nb_col.reshape(n) < W) & hole
    edge = hole & ~has_nb
    sg = float(sigma)
    a = 1.0 - sg
    bg = background.to(device=device, dtype=torch.float32).reshape(C, n)
    bg_shifted = bg[:, src_of_dest]
    for sel, guess in ((has_nb, lambda m: bg_shifted[:, nb_flat[m]]), (edge, lambda m: bg[:, m])):
        n_sel = int(sel.sum())
        if not n_sel:
            continue
        z = torch.randn(C, n_sel, device=device, dtype=torch.float32, generator=generator)
        out[:, sel] = a * guess(sel) + sg * z
    return out.reshape(C, H, W)


@torch.no_grad()
def shift_video(latent: torch.Tensor, disp: torch.Tensor, background=None, sigma=None, seed: int = 0):
    C, F_dim, H, W = latent.shape
    device = latent.device
    w = shift_cells(disp.to(device))
    out = torch.empty((C, F_dim, H, W), device=device, dtype=torch.float32)
    for f in range(F_dim):
        gen = torch.Generator(device=device).manual_seed(int(seed) + f)
        out[:, f] = _shift_frame(
            latent[:, f],
            w[f],
            None if background is None else background[:, f],
            sigma,
            gen,
        )
    return out


def foreground_dest_mask(disp: torch.Tensor) -> torch.Tensor:
    """Right-view cells covered by a shifted foreground cell (w > 0). (F, H, W) bool."""
    w = shift_cells(disp)
    out = []
    for f in range(int(w.shape[0])):
        H, W = int(w.shape[1]), int(w.shape[2])
        _, dx, valid, fdest = _destinations(w[f])
        fg = torch.zeros(H * W, dtype=torch.bool, device=w.device)
        fg_valid = valid & (dx != 0)
        fg[fdest[fg_valid]] = True
        out.append(fg.reshape(H, W))
    return torch.stack(out)


def pad_right(hole: torch.Tensor, cells: int, disp: torch.Tensor | None = None) -> torch.Tensor:
    h = hole.bool()
    ext = h.clone()
    for d in range(1, int(cells) + 1):
        ext[..., d:] |= h[..., :-d]
    pad = ext & ~h
    if disp is not None:
        pad = pad & ~foreground_dest_mask(disp.to(h.device))
    return pad


@torch.no_grad()
def branch(
    left_state: torch.Tensor,
    left_x0: torch.Tensor,
    disp: torch.Tensor,
    sigma: float,
    seed: int,
    out_dtype: torch.dtype,
) -> torch.Tensor:
    """Create the right view from the left at the branch step."""
    x = left_state[0].to(torch.float32)
    bg = left_x0.to(device=x.device, dtype=torch.float32)[0]
    return shift_video(x, disp, background=bg, sigma=float(sigma), seed=seed)[None].to(out_dtype)


@torch.no_grad()
def refresh(
    left_state: torch.Tensor,
    right_x0: torch.Tensor,
    disp: torch.Tensor,
    sigma: float,
    seed: int,
    k: int,
    padding: int,
    out_dtype: torch.dtype,
    soft_blend: bool = False,
):
    """One refresh of the donor chain."""
    x = shift_video(left_state[0].to(torch.float32), disp)[None].to(out_dtype)
    hole = hole_mask(disp.to(x.device)).to(x.device)
    n_hole = int(hole.sum())
    info = {"n_hole": n_hole, "n_pad": 0}
    if n_hole == 0:
        return x, info
    sg = float(sigma)
    c = x.shape[1]
    donor = right_x0.to(device=x.device, dtype=torch.float32)[0]

    x = x.to(torch.float32)
    gen = torch.Generator(device=x.device).manual_seed(int(seed) + HOLE_SEED_OFFSET + REFRESH_SEED_STRIDE * int(k))
    eps = torch.randn(c, n_hole, device=x.device, dtype=torch.float32, generator=gen)
    x[0][:, hole] = (1.0 - sg) * donor[:, hole].clone() + sg * eps
    x = x.to(out_dtype)

    if padding > 0:
        extra = pad_right(hole, padding, disp=disp)
        n_pad = int(extra.sum())
        info["n_pad"] = n_pad
        if n_pad:
            x = x.to(torch.float32)
            gen = torch.Generator(device=x.device).manual_seed(
                int(seed) + PAD_SEED_OFFSET + REFRESH_SEED_STRIDE * int(k)
            )
            eps = torch.randn(c, n_pad, device=x.device, dtype=torch.float32, generator=gen)
            donor_noisy = (1.0 - sg) * donor[:, extra] + sg * eps
            if soft_blend:
                x[0][:, extra] = 0.5 * x[0][:, extra] + 0.5 * donor_noisy
            else:
                x[0][:, extra] = donor_noisy
            x = x.to(out_dtype)
    return x, info


def build_v2s_schedule(steps: int) -> list[int]:
    """Compute proportional branch + refresh step indices for a given Euler step count.

    Paper default for 100 steps is [30, 40, 50, 60, 70, 80] (branch at 30%, refresh every 10% up to 80%).
    For distilled low-step runs (< 40 steps), stop refreshing earlier (~65%) so the model has
    enough clean final steps to remove noise and blend hole boundaries seamlessly.
    """
    steps = max(8, int(steps))
    if steps >= 40:
        r0 = int(round(steps * 0.30))
        rm = int(round(steps * 0.80))
        stride = max(1, int(round(steps * 0.10)))
    elif steps >= 14:
        r0 = int(round(steps * 0.25))
        rm = int(round(steps * 0.65))
        stride = max(1, int(round((rm - r0) / 3)))
    else:
        r0 = max(1, int(round(steps * 0.25)))
        rm = max(r0 + 1, int(round(steps * 0.55)))
        stride = max(1, rm - r0)
    sched = list(range(r0, min(rm + 1, steps - 2), stride))
    if not sched:
        sched = [max(1, min(steps - 3, r0))]
    return sched


@torch.no_grad()
def pixel_warp_video(
    video_cfhw: torch.Tensor,
    depths: list[np.ndarray],
    max_disparity_px: float,
    block_size: int = 1,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Pixel-space depth warp (forward z-buffer splat, near-wins) with optional block_size quantization (1, 4, 8, 16 px).

    Runs per-frame math on CUDA when available (~17x faster than CPU, ~100 MB peak VRAM) and
    stores outputs on CPU so VRAM stays completely free for LTX-2.

    Returns:
        warped_cfhw: (3, F, H, W) uint8 CPU tensor — warped right view with background-filled holes.
        holes_fhw: (F, H, W) bool CPU tensor — disocclusion mask (True = hole to inpaint).
    """
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    try:
        return _pixel_warp_video_on_device(video_cfhw, depths, max_disparity_px, block_size, dev)
    except RuntimeError as exc:
        if dev.type == "cuda" and "out of memory" in str(exc).lower():
            torch.cuda.empty_cache()
            return _pixel_warp_video_on_device(video_cfhw, depths, max_disparity_px, block_size, torch.device("cpu"))
        raise


@torch.no_grad()
def _pixel_warp_video_on_device(
    video_cfhw: torch.Tensor,
    depths: list[np.ndarray],
    max_disparity_px: float,
    block_size: int,
    dev: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    with torch.device("cpu"):
        _, F_dim, H, W = map(int, video_cfhw.shape)
        block_size = max(1, int(block_size))
        n_pix = H * W
        lo, hi = clip_depth_range(depths)
        inv_span = 1.0 / (float(hi) - float(lo) + 1e-8)

        warped_out = torch.empty((3, F_dim, H, W), dtype=torch.uint8)
        holes_out = torch.zeros((F_dim, H, W), dtype=torch.bool)

    idx = torch.arange(n_pix, dtype=torch.long, device=dev)
    py = idx // W
    px = idx % W
    col_grid = torch.arange(W, dtype=torch.long, device=dev).expand(H, W)
    neg_ones = torch.full_like(col_grid, -1)
    w_fill = torch.full_like(col_grid, W)
    min_gap = max(6, int(round(float(max_disparity_px) * 0.25)))
    cliff_thresh = max(3.0, float(min_gap) * 0.45)
    fg_thresh = max(2.0, float(max_disparity_px) * 0.45)
    k_block = max(3, int(block_size) | 1) if block_size > 1 else 0
    pad_k = k_block // 2

    try:
        for f in range(F_dim):
            d_map = np.asarray(depths[min(f, len(depths) - 1)], dtype=np.float32)
            n_t = ((torch.from_numpy(d_map).to(device=dev) - float(lo)) * inv_span).clamp_(0.0, 1.0)
            if n_t.shape != (H, W):
                n_t = F.interpolate(n_t[None, None], size=(H, W), mode="bilinear", align_corners=False)[0, 0]

            if block_size > 1:
                # Smooth noisy depth edges WITHOUT creating jagged square saw-tooth staircases on diagonal limbs:
                # morphological closing+opening (max/min pool) preserves crisp curved silhouettes cleanly.
                t4 = n_t[None, None]
                closed = -F.max_pool2d(
                    -F.max_pool2d(t4, kernel_size=k_block, stride=1, padding=pad_k),
                    kernel_size=k_block,
                    stride=1,
                    padding=pad_k,
                )
                n_t = (0.5 * t4 + 0.5 * closed)[0, 0]

            w_hw = torch.round(n_t * float(max_disparity_px)).to(torch.long)

            # Drop "flying" anti-aliased depth-cliff pixels (mixed half-skin / half-wall ramp pixels)
            # so they don't leave a dark/fuzzy fringe hanging off the right edge of arms/elbows.
            w_f = w_hw.float()
            diff_l = torch.zeros_like(w_f)
            diff_r = torch.zeros_like(w_f)
            diff_l[:, 1:] = (w_f[:, 1:] - w_f[:, :-1]).abs()
            diff_r[:, :-1] = (w_f[:, :-1] - w_f[:, 1:]).abs()
            max_diff = torch.maximum(diff_l, diff_r)
            local_max_w = F.max_pool2d(w_f[None, None], kernel_size=(1, 5), stride=1, padding=(0, 2))[0, 0]
            flying_hw = (max_diff >= cliff_thresh) & (w_f < local_max_w - 2.0)

            dx = -w_hw.reshape(n_pix)
            fdx = px + dx
            valid = (fdx >= 0) & (fdx < W) & (~flying_hw.reshape(n_pix))
            fdest = py * W + fdx.clamp(0, W - 1)
            e_src, e_dst = idx[valid], fdest[valid]

            covered = torch.zeros(n_pix, dtype=torch.bool, device=dev)
            covered[e_dst] = True
            key = dx[valid].abs() * n_pix + e_src
            best = torch.full((n_pix,), -1, dtype=key.dtype, device=dev)
            best.scatter_reduce_(0, e_dst, key, reduce="amax", include_self=True)
            win = key == best[e_dst]
            src_of_dest = torch.zeros(n_pix, dtype=torch.long, device=dev)
            src_of_dest[e_dst[win]] = e_src[win]

            # Record winning disparity at every destination pixel to detect background vs foreground
            disp_dest = torch.zeros(n_pix, dtype=torch.long, device=dev)
            disp_dest[e_dst[win]] = dx[valid][win].abs()

            frame_flat = video_cfhw[:, f].to(device=dev).reshape(3, n_pix)
            shifted_flat = frame_flat[:, src_of_dest].clone()
            hole_hw = (~covered).reshape(H, W)

            # Separate real disocclusion holes (depth jumps >= 25% of max_disparity, min 6px)
            # from small surface-stretch cracks on curved skin/hair/angled walls.
            # 1D horizontal morphological opening: only gaps >= min_gap consecutive pixels survive.
            hole_f = hole_hw[None, None].float()
            if W >= min_gap:
                eroded = F.avg_pool2d(
                    F.pad(hole_f, (0, min_gap - 1, 0, 0), value=0.0),
                    kernel_size=(1, min_gap),
                    stride=1,
                ) >= (1.0 - 1e-4)
                real_hole_hw = (
                    F.max_pool2d(
                        F.pad(eroded.float(), (min_gap - 1, 0, 0, 0), value=0.0),
                        kernel_size=(1, min_gap),
                        stride=1,
                    )[0, 0]
                    > 0.5
                )
            else:
                real_hole_hw = hole_hw

            # Step A: Smoothly fill 1-3px expansion cracks (on curved skin, face, angled walls/doors)
            # by linearly interpolating from their immediate left & right covered neighbors.
            crack_hw = hole_hw & ~real_hole_hw
            if bool(crack_hw.any()):
                cov_hw = covered.reshape(H, W)
                cand_l = torch.where(cov_hw, col_grid, neg_ones)
                near_l = torch.cummax(cand_l, dim=1).values
                cand_r = torch.where(cov_hw, col_grid, w_fill)
                near_r = torch.flip(torch.cummin(torch.flip(cand_r, dims=[1]), dim=1).values, dims=[1])

                c_mask = crack_hw.reshape(n_pix)
                nl = near_l.reshape(n_pix)[c_mask]
                nr = near_r.reshape(n_pix)[c_mask]
                rows_c = py[c_mask]
                has_l = nl >= 0
                has_r = nr < W
                nl_safe = nl.clamp(0, W - 1)
                nr_safe = nr.clamp(0, W - 1)
                px_l = shifted_flat[:, rows_c * W + nl_safe].float()
                px_r = shifted_flat[:, rows_c * W + nr_safe].float()
                both = has_l & has_r
                x_c = px[c_mask].float()
                span = (nr_safe - nl_safe).clamp(min=1).float()
                w_r = ((x_c - nl_safe.float()) / span).clamp(0.0, 1.0)[None, :]
                interp = torch.where(
                    both[None, :],
                    px_l * (1.0 - w_r) + px_r * w_r,
                    torch.where(has_l[None, :], px_l, px_r),
                )
                shifted_flat[:, c_mask] = interp.round().clamp(0, 255).to(torch.uint8)

            # Step B: Dilate ONLY real disocclusion holes by 2px on the background side
            # to clean anti-aliased depth boundary halos, without touching foreground objects.
            disp_hw = disp_dest.reshape(H, W).float()
            if bool(real_hole_hw.any()):
                dilated_real = F.max_pool2d(real_hole_hw[None, None].float(), kernel_size=5, stride=1, padding=2)[0, 0] > 0.5
                local_min_disp = -F.max_pool2d(-disp_hw[None, None], kernel_size=5, stride=1, padding=2)[0, 0]
                is_bg_side = (disp_hw <= local_min_disp + 1.5) | real_hole_hw
                clean_hole_hw = real_hole_hw | (dilated_real & is_bg_side)
            else:
                clean_hole_hw = real_hole_hw

            # Step C: Fill real disocclusion holes from nearest covered background pixel in the same row;
            # for right-edge border holes (nothing covered to the right), mirror horizontally instead of
            # repeating 1 pixel.
            if bool(clean_hole_hw.any()):
                bg_valid_hw = (~clean_hole_hw) & (disp_hw < fg_thresh)
                row_has_bg = bg_valid_hw.any(dim=1, keepdim=True)
                bg_valid_hw = torch.where(row_has_bg, bg_valid_hw, ~clean_hole_hw)

                cand_r = torch.where(bg_valid_hw, col_grid, w_fill)
                near_r = torch.flip(torch.cummin(torch.flip(cand_r, dims=[1]), dim=1).values, dims=[1])
                cand_l = torch.where(~clean_hole_hw, col_grid, neg_ones)
                near_l = torch.cummax(cand_l, dim=1).values

                hole_1d = clean_hole_hw.reshape(n_pix)
                nr_1d = near_r.reshape(n_pix)
                nl_1d = near_l.reshape(n_pix)
                has_r = (nr_1d < W) & hole_1d
                right_edge = (nr_1d >= W) & (nl_1d >= 0) & hole_1d

                if bool(has_r.any()):
                    nb_flat = py[has_r] * W + nr_1d[has_r]
                    shifted_flat[:, has_r] = shifted_flat[:, nb_flat]
                if bool(right_edge.any()):
                    last_x = nl_1d[right_edge]
                    mirror_x = (2 * last_x - px[right_edge]).clamp(0, W - 1)
                    nb_flat = py[right_edge] * W + mirror_x
                    shifted_flat[:, right_edge] = shifted_flat[:, nb_flat]

            warped_out[:, f].copy_(shifted_flat.reshape(3, H, W), non_blocking=False)
            holes_out[f].copy_(clean_hole_hw, non_blocking=False)
    finally:
        if dev.type == "cuda":
            del idx, py, px, col_grid, neg_ones, w_fill
            torch.cuda.empty_cache()

    return warped_out, holes_out


@torch.no_grad()
def pixel_holes_to_latent(holes_fhw: torch.Tensor, latent_grid: tuple[int, int, int]) -> torch.Tensor:
    """Downsample 1x1 pixel hole mask (F, H, W) bool to LTX latent grid (F_lat, H_lat, W_lat) bool."""
    with torch.device("cpu"):
        f_lat, h_lat, w_lat = (int(v) for v in latent_grid)
        n_pix = int(holes_fhw.shape[0])
        out = torch.zeros((f_lat, h_lat, w_lat), dtype=torch.bool)
        for fl in range(f_lat):
            if f_lat <= 1 or n_pix <= 1:
                idx_range = [0]
            else:
                c = fl / (f_lat - 1) * (n_pix - 1)
                half_bin = max(0.5, 0.5 * (n_pix - 1) / (f_lat - 1))
                start_i = max(0, int(round(c - half_bin)))
                end_i = min(n_pix - 1, int(round(c + half_bin)))
                idx_range = list(range(start_i, end_i + 1))
            bin_mask = holes_fhw[idx_range].any(dim=0)[None, None].float()
            # Trigger latent inpaint cell if >= 4% of pixels in that 32x32 cell are holes
            cell_frac = F.adaptive_avg_pool2d(bin_mask, output_size=(h_lat, w_lat))[0, 0]
            out[fl] = cell_frac >= 0.04
        return out


@torch.no_grad()
def composite_inpainted_holes(
    warped_cfhw: torch.Tensor,
    inpainted_cfhw: torch.Tensor,
    holes_fhw: torch.Tensor,
    feather_px: int = 5,
) -> torch.Tensor:
    """Blend LTX-inpainted pixels ONLY inside the feathered 1x1 pixel hole mask,
    preserving razor-sharp 1x1 pixel-warped foreground & background everywhere else."""
    with torch.device("cpu"):
        w_f = warped_cfhw.float()
        inp_f = inpainted_cfhw.float()
        if inp_f.shape != w_f.shape:
            inp_f = F.interpolate(
                inp_f.permute(1, 0, 2, 3),
                size=(w_f.shape[2], w_f.shape[3]),
                mode="bilinear",
                align_corners=False,
            ).permute(1, 0, 2, 3)
        # Dilate hole mask by 2px then apply two box blurs for a smooth feathered alpha
        m = holes_fhw.float().unsqueeze(1)  # (F, 1, H, W)
        m = F.max_pool2d(m, kernel_size=5, stride=1, padding=2)
        k = max(3, int(feather_px) | 1)
        pad = k // 2
        m = F.avg_pool2d(m, kernel_size=k, stride=1, padding=pad)
        m = F.avg_pool2d(m, kernel_size=k, stride=1, padding=pad)
        alpha = m.clamp(0.0, 1.0).permute(1, 0, 2, 3)  # (1, F, H, W)
        blended = w_f * (1.0 - alpha) + inp_f * alpha
        return blended.round().clamp(0, 255).to(torch.uint8).contiguous()


def compose_stereo(left: torch.Tensor, right: torch.Tensor, layout: str) -> torch.Tensor:
    """Combine left and right RGB tensors of shape (3, F, H, W) uint8 into the requested stereo layout."""
    layout = str(layout or "sbs_full").strip().lower()
    if right.shape != left.shape:
        right = F.interpolate(
            right.permute(1, 0, 2, 3).float(),
            size=(left.shape[2], left.shape[3]),
            mode="bilinear",
            align_corners=False,
        ).round().clamp(0, 255).to(torch.uint8).permute(1, 0, 2, 3).contiguous()
    if layout == "right_only":
        return right.contiguous()
    if layout == "anaglyph":
        out = torch.empty_like(left)
        out[0] = left[0]
        out[1] = right[1]
        out[2] = right[2]
        return out
    if layout == "sbs_half":
        half_w = max(2, (left.shape[3] // 2) * 2 // 2)
        l_half = F.interpolate(
            left.permute(1, 0, 2, 3).float(),
            size=(left.shape[2], half_w),
            mode="bilinear",
            align_corners=False,
            antialias=True,
        ).round().clamp(0, 255).to(torch.uint8).permute(1, 0, 2, 3)
        r_half = F.interpolate(
            right.permute(1, 0, 2, 3).float(),
            size=(right.shape[2], half_w),
            mode="bilinear",
            align_corners=False,
            antialias=True,
        ).round().clamp(0, 255).to(torch.uint8).permute(1, 0, 2, 3)
        return torch.cat((l_half, r_half), dim=3).contiguous()
    # Default: sbs_full
    return torch.cat((left, right), dim=3).contiguous()
