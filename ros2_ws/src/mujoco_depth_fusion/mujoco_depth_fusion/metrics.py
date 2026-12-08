"""Depth error metrics against ground truth (the standard ones from depth-estimation papers)."""

import numpy as np


def depth_metrics(pred: np.ndarray, gt: np.ndarray, max_depth: float) -> dict:
    """AbsRel, RMSE, delta<1.25 accuracy and coverage, on pixels where the ground truth is valid.

    AbsRel   mean |pred - gt| / gt      (relative error, scale-independent; 0.05 = 5 %)
    RMSE     sqrt(mean (pred - gt)^2)   (metres, dominated by far pixels)
    delta1   share of pixels with max(pred/gt, gt/pred) < 1.25   (higher is better)
    coverage share of ground-truth pixels where pred is valid    (stereo holes show up here)
    """
    gt_ok = (gt > 0) & (gt < max_depth)
    ok = gt_ok & (pred > 0)
    n = int(ok.sum())
    if n == 0:
        return {"absrel": float("nan"), "rmse": float("nan"), "delta1": 0.0, "coverage": 0.0}
    p, g = pred[ok], gt[ok]
    ratio = np.maximum(p / g, g / p)
    return {
        "absrel": float(np.mean(np.abs(p - g) / g)),
        "rmse": float(np.sqrt(np.mean((p - g) ** 2))),
        "delta1": float(np.mean(ratio < 1.25)),
        "coverage": n / max(1, int(gt_ok.sum())),
    }
