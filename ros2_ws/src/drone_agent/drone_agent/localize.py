"""Where is an object in the house? From a vision-model bounding box + the depth image + the drone pose.

    bbox (pixels) -> median depth inside its centre -> 3D point in the camera -> body -> house frame
    approach point: `standoff` metres in front of the object, on the line towards the drone, facing it.

Pure numpy, no ROS: tested in test/test_agent.py.
"""

import json
import math
import re

import numpy as np

# Left stereo camera in the drone body frame (same as body_T_left_camera in rigvis_mujoco.yaml):
# optical frame x right, y down, z forward  ->  body x forward, y left, z up.
BODY_FROM_CAM_R = np.array([[0.0, 0.0, 1.0], [-1.0, 0.0, 0.0], [0.0, -1.0, 0.0]])
BODY_FROM_CAM_T = np.array([0.11, 0.08, 0.04])


def parse_bbox(text, width, height):
    """First "bbox_2d": [x1, y1, x2, y2] (Qwen2.5-VL style) or bare [x1, y1, x2, y2] in the text.
    Clamped to the image. None if missing, or if the reply says the object is not there."""
    if not text:
        return None
    t = text.lower()
    if re.search(r'"found"\s*:\s*false', t):
        return None
    m = re.search(r'bbox(?:_2d)?"?\s*:\s*\[([^\]]+)\]', t) or re.search(
        r'\[\s*(-?\d+(?:\.\d+)?\s*,\s*-?\d+(?:\.\d+)?\s*,\s*-?\d+(?:\.\d+)?\s*,\s*-?\d+(?:\.\d+)?)\s*\]', t)
    if not m:
        return None
    try:
        x1, y1, x2, y2 = (float(v) for v in m.group(1).split(",")[:4])
    except ValueError:
        return None
    x1, x2 = sorted((min(max(x1, 0), width - 1), min(max(x2, 0), width - 1)))
    y1, y2 = sorted((min(max(y1, 0), height - 1), min(max(y2, 0), height - 1)))
    if x2 - x1 < 4 or y2 - y1 < 4:
        return None
    return x1, y1, x2, y2


def object_in_camera(depth, bbox, fx, fy, cx, cy, image_size=None, max_depth=8.0):
    """3D point (camera optical frame) of the bbox centre region, or None if no valid depth there.
    depth: HxW metres (0 = no depth). bbox in IMAGE pixels; image_size=(w, h) if the depth image
    has another resolution (fx..cy are for the image)."""
    h, w = depth.shape
    iw, ih = image_size or (w, h)
    sx, sy = w / iw, h / ih
    x1, y1, x2, y2 = bbox
    # centre half of the box: the object itself, not the background around it
    u0, u1 = x1 + 0.25 * (x2 - x1), x2 - 0.25 * (x2 - x1)
    v0, v1 = y1 + 0.25 * (y2 - y1), y2 - 0.25 * (y2 - y1)
    patch = depth[int(v0 * sy):max(int(v1 * sy), int(v0 * sy) + 1), int(u0 * sx):max(int(u1 * sx), int(u0 * sx) + 1)]
    vals = patch[np.isfinite(patch) & (patch > 0.1) & (patch < max_depth)]
    if vals.size < 10:
        return None
    z = float(np.median(vals))
    u, v = 0.5 * (x1 + x2), 0.5 * (y1 + y2)
    return np.array([(u - cx) * z / fx, (v - cy) * z / fy, z])


def camera_to_house(p_cam, x, y, z, yaw):
    """Camera point -> house frame, for a level drone at (x, y, z) with heading yaw."""
    p_body = BODY_FROM_CAM_R @ p_cam + BODY_FROM_CAM_T
    c, s = math.cos(yaw), math.sin(yaw)
    return np.array([x + c * p_body[0] - s * p_body[1], y + s * p_body[0] + c * p_body[1], z + p_body[2]])


def approach_point(obj, drone_x, drone_y, standoff=1.0):
    """(x, y, yaw): `standoff` m from the object towards the drone, facing the object."""
    dx, dy = drone_x - obj[0], drone_y - obj[1]
    d = math.hypot(dx, dy)
    if d < 1e-6:
        return float(drone_x), float(drone_y), 0.0
    k = min(standoff, d) / d
    ax, ay = obj[0] + k * dx, obj[1] + k * dy
    return float(ax), float(ay), math.atan2(obj[1] - ay, obj[0] - ax)


LOCATE_PROMPT = ('Locate the {t} in the image. If there is no {t}, answer exactly {{"found": false}}. '
                 'Otherwise answer only JSON: {{"found": true, "bbox_2d": [x1, y1, x2, y2]}} '
                 'with pixel coordinates of the {t}.')
VERIFY_PROMPT = "Is this a {t}? Answer only yes or no."


def find_in_view(target, image, depth, K, pose, ask, standoff=1.0):
    """Look for `target` in one view. ask(image, question) -> str (the vision model).
    K = (fx, fy, cx, cy) of the image; pose = (x, y, z, yaw) of the drone.
    Returns a dict with object position, approach point and distance, or (None, reason)."""
    h, w = image.shape[:2]
    bbox = parse_bbox(ask(image, LOCATE_PROMPT.format(t=target)), w, h)
    if bbox is None:
        return None, "not in view"
    x1, y1, x2, y2 = (int(round(v)) for v in bbox)
    crop = image[y1:y2 + 1, x1:x2 + 1]
    if not ask(crop, VERIFY_PROMPT.format(t=target)).strip().lower().startswith("yes"):
        return None, "box did not verify (vision model unsure)"
    if depth is None:
        return None, "no depth image"
    p_cam = object_in_camera(depth, bbox, *K, image_size=(w, h))
    if p_cam is None:
        return None, "no depth on the object"
    obj = camera_to_house(p_cam, *pose)
    ax, ay, ayaw = approach_point(obj, pose[0], pose[1], standoff)
    return {"object": [round(float(v), 2) for v in obj], "approach": (round(ax, 2), round(ay, 2), ayaw),
            "distance": round(float(np.linalg.norm(obj[:2] - np.array(pose[:2]))), 2),
            "bbox": [x1, y1, x2, y2]}, "ok"


def describe_found(target, f):
    o, (ax, ay, ayaw) = f["object"], f["approach"]
    return (f"{target} at x={o[0]} y={o[1]} z={o[2]} ({f['distance']} m from the drone). "
            f"Saved as place '{target}': goto_place('{target}') flies to x={ax} y={ay}, "
            f"{math.hypot(o[0] - ax, o[1] - ay):.1f} m in front of it, facing it.")
