"""The four depth steps. The node calls them in this order on every processed frame:

    d_stereo   = stereo_depth(left_gray, right_gray, fx, baseline_m)
    rel        = mono_relative_depth(left_rgb)
    d_mono     = align_scale(rel, d_stereo)
    d_fused    = fuse(d_stereo, d_mono)

Conventions (all functions):
    depth maps are float32 numpy arrays, shape (H, W) = (480, 640), in METRES along the camera's
    optical axis (z), and 0.0 means "no valid depth here".

Returning None skips that output (and everything depending on it), so each step can be switched off
while experimenting. Each output appears in RViz as /fusion/depth_<name> and is scored against the
MuJoCo ground truth in the node's log (AbsRel, RMSE, delta1, coverage).

Requirements for step 2 (once, in the ROS conda env):  pip install torch transformers pillow
The first call downloads the model (~100 MB) from Hugging Face; later runs use the local cache.
"""

import time

import cv2
import numpy as np

# Shared between steps: stereo_depth stores fx*b so fuse() can model stereo noise.
_FX_B = 51.2            # fx [px] * baseline [m]; updated on every stereo_depth call
_MIN_Z, _MAX_Z = 0.3, 10.0


# ======================================================================================= step 1
_matcher = None


def stereo_depth(left_gray: np.ndarray, right_gray: np.ndarray, fx: float, baseline_m: float):
    """Classic geometric stereo: disparity from semi-global matching, then Z = fx * b / d."""
    global _matcher, _FX_B
    if _matcher is None:                      # building the matcher is slow: once, then reuse
        block = 5
        _matcher = cv2.StereoSGBM_create(
            minDisparity=0,
            numDisparities=96,                # search range [px], multiple of 16 -> closest ~0.53 m
            blockSize=block,                  # patch compared per pixel
            P1=8 * block * block,             # penalty for +-1 px disparity changes between neighbours
            P2=32 * block * block,            # penalty for larger jumps (bigger = smoother surfaces)
            uniquenessRatio=10,               # reject matches whose 2nd-best is almost as good
            speckleWindowSize=100,            # remove small isolated disparity blobs...
            speckleRange=2,                   # ...that differ by more than 2 px from their surroundings
            disp12MaxDiff=1,                  # left-right consistency check (occlusions)
            mode=cv2.STEREO_SGBM_MODE_SGBM_3WAY,
        )
    _FX_B = fx * baseline_m
    disp = _matcher.compute(left_gray, right_gray).astype(np.float32) / 16.0   # SGBM gives 1/16 px
    depth = np.where(disp > 0.5, _FX_B / np.maximum(disp, 1e-3), 0.0).astype(np.float32)
    depth[(depth < _MIN_Z) | (depth > _MAX_Z)] = 0.0
    return depth


# ======================================================================================= step 2
_model = None


def _load_model():
    """Depth Anything V2 Small from Hugging Face, on the Mac GPU (mps) if available."""
    global _model
    if _model is None:
        import torch
        from transformers import AutoImageProcessor, AutoModelForDepthEstimation
        name = "depth-anything/Depth-Anything-V2-Small-hf"
        device = "mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu")
        t0 = time.time()
        processor = AutoImageProcessor.from_pretrained(name)
        model = AutoModelForDepthEstimation.from_pretrained(name).to(device).eval()
        _model = (processor, model, device)
        print(f"[depth_steps] loaded {name} on {device} in {time.time() - t0:.1f} s", flush=True)
    return _model


def mono_relative_depth(left_rgb: np.ndarray):
    """Learned monocular depth. Output: RELATIVE INVERSE depth (bigger = closer), arbitrary scale/shift."""
    import torch
    from PIL import Image as PILImage
    processor, model, device = _load_model()
    inputs = processor(images=PILImage.fromarray(left_rgb), return_tensors="pt").to(device)
    with torch.no_grad():
        pred = model(**inputs).predicted_depth                 # (1, h, w) at the network's resolution
        pred = torch.nn.functional.interpolate(pred.unsqueeze(1), size=left_rgb.shape[:2],
                                               mode="bicubic", align_corners=False)
    return pred.squeeze().float().cpu().numpy()


# ======================================================================================= step 3
_last_scale_shift = None   # reused when a frame has too few reliable stereo pixels (e.g. blank wall)


def align_scale(rel: np.ndarray, d_stereo: np.ndarray):
    """Metric depth from the network: inv_depth = s * rel + t, fitted on reliable stereo pixels.

    Why inverse depth: the network is (close to) affine in inverse depth, and inverse depth also
    weights near points more, where stereo is most accurate.
    """
    global _last_scale_shift
    reliable = (d_stereo > _MIN_Z) & (d_stereo < 4.0) & np.isfinite(rel)   # stereo error grows ~Z^2
    idx = np.flatnonzero(reliable)
    a = None
    if idx.size >= 500:
        rng = np.random.default_rng(0)
        idx = rng.choice(idx, size=min(idx.size, 20000), replace=False)     # plenty for 2 parameters
        x = rel.ravel()[idx].astype(np.float64)
        y = 1.0 / d_stereo.ravel()[idx].astype(np.float64)
        # Scale AND shift need a spread of distances. Facing one wall, every reliable pixel has about
        # the same depth: any line through that single point fits, and s, t become garbage.
        # Then fit only the scale and keep the previous shift (or 0 if there is none yet).
        spread = np.percentile(y, 95) - np.percentile(y, 5)
        fit_shift = spread > 0.15                            # inverse depth span [1/m], ~0.6 m at 2 m
        # Regress the NETWORK value on the STEREO value (rel = a * inv + b), then invert to
        # inv = (rel - b) / a. The network output is the noisy one; putting the noisy quantity on the
        # x-axis of a least-squares fit biases the slope towards zero ("regression dilution").
        keep = np.ones(idx.size, bool)
        b_fixed = None if _last_scale_shift is None else -_last_scale_shift[1] / _last_scale_shift[0]
        for _ in range(3):                                   # robust: drop the worst residuals, refit
            if fit_shift or b_fixed is None:
                A = np.column_stack([y[keep], np.ones(keep.sum())])
                a, b = np.linalg.lstsq(A, x[keep], rcond=None)[0]
            else:                                            # one wall: scale only, keep the old offset
                ys, xs = y[keep], x[keep] - b_fixed
                a, b = float(ys @ xs / max(ys @ ys, 1e-12)), b_fixed
            r = np.abs(a * y + b - x)
            mad = np.median(r[keep]) + 1e-9
            keep = r < 3.0 * 1.4826 * mad
            if keep.sum() < 200:
                break
        s, t = (1.0 / a, -b / a) if a > 0 else (-1.0, 0.0)    # inv = s * rel + t
        if s > 0:
            _last_scale_shift = (s, t)
    if _last_scale_shift is None:
        # Say WHY there is no fit yet, so the node log is not just "TODO: align".
        valid = d_stereo > 0
        print(f"[depth_steps] align: no fit yet | stereo valid {100 * valid.mean():.0f}% "
              f"(median {np.median(d_stereo[valid]) if valid.any() else 0:.2f} m) | reliable px {idx.size} (need 500) | "
              f"rel range {np.nanmin(rel):.3g}..{np.nanmax(rel):.3g} | slope a {a}", flush=True)
        return None
    s, t = _last_scale_shift
    inv = s * rel + t
    depth = np.where(inv > 1.0 / _MAX_Z, 1.0 / np.maximum(inv, 1e-6), 0.0).astype(np.float32)
    depth[depth < _MIN_Z] = 0.0
    return depth


# ======================================================================================= step 4
def fuse(d_stereo: np.ndarray, d_mono: np.ndarray):
    """Inverse-variance weighting with simple noise models for both sources.

    stereo: sigma_Z = Z^2 / (fx * b) * sigma_d   (1 px disparity error -> grows with Z^2)
    mono  : sigma_Z = 5 % of Z                   (relative error, roughly constant)
    Only one valid -> take it (fills stereo holes on blank walls). Both valid but clearly disagreeing
    -> trust the one with the smaller sigma instead of averaging two incompatible values.
    """
    s_ok, m_ok = d_stereo > 0, d_mono > 0
    zs, zm = d_stereo, d_mono
    sig_s = np.where(s_ok, zs ** 2 / _FX_B * 1.0, np.inf)
    sig_m = np.where(m_ok, 0.05 * zm, np.inf)
    ws = np.where(s_ok, 1.0 / np.maximum(sig_s, 1e-6) ** 2, 0.0)
    wm = np.where(m_ok, 1.0 / np.maximum(sig_m, 1e-6) ** 2, 0.0)
    wsum = ws + wm
    fused = np.where(wsum > 0, (ws * zs + wm * zm) / np.maximum(wsum, 1e-12), 0.0)
    both = s_ok & m_ok
    disagree = both & (np.abs(zs - zm) > 3.0 * np.sqrt(np.minimum(sig_s, 1e6) ** 2 + sig_m ** 2))
    fused = np.where(disagree, np.where(sig_s < sig_m, zs, zm), fused)
    return fused.astype(np.float32)
