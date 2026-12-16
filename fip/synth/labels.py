"""Labels of a synthetic view, in the format the training tools read.

A view's manifest line (tools/nn_export.py's, which tools/nn_train.py and
tools/corner_train.py load) plus the synthetic extras:

    {"file", "take", "i", "cam", "src": "synth", "corners": [[u, v] x 4] | null,
     "outline": [[u, v] x 4], "display_corners": [[u, v] x 4], "island": [u, v],
     "front": bool, "pose": 4x4 head_from_phone, "label_pose": 4x4 head_from_label,
     "mask": "mask/....png", "scenario", "content", "back", ...}

- ``corners``: the label rectangle (fip.synth.phone.LABEL_SIZE, what the real labels mark)
  when the display faces the camera and the whole rectangle is in the image, else null
  (the back of the phone is a negative for the screen networks). Order: fip.pose's model
  corners, so corners 1 and 2 are at the island's end.
- ``outline``: the same four points whatever the facing (for orientation training).
- ``display_corners``: the physical display's (158.4 x 72.9 mm) tangent rectangle.
- ``island``: the Dynamic Island's centre.
- ``mask``: an 8-bit PNG of MASK_CLASSES per pixel (majority of the 2 x 2 samples).

All pixel coordinates: fip.camera's (pixel centres at integers), exact projections of the
3D model through the camera's KB4 model, so sub-pixel.
"""
from __future__ import annotations

import numpy as np

from ..camera import Camera
from . import phone as ph

MASK_CLASSES = {
    0: 'background',
    1: 'display (visible screen)',
    2: 'dynamic island',
    3: 'front glass / bezel',
    4: 'frame (metal band)',
    5: 'back glass',
    6: 'camera plateau',
    7: 'skin (hand, forearm)',
    8: 'sleeve / pen (other occluder)',
}
VISIBLE_SCREEN = (1, 2)          # classes that are the screen seen through no finger
HAND = (7, 8)


def to_head(T: np.ndarray, p: np.ndarray) -> np.ndarray:
    return np.asarray(p, float) @ T[:3, :3].T + T[:3, 3]


def project(cam: Camera, T: np.ndarray, p_phone: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Phone-frame points -> pixels and depth (camera z)."""
    return cam.project(to_head(T, p_phone))


def facing(cam: Camera, T: np.ndarray) -> bool:
    """The display faces the camera (its normal points to the camera's side of its plane)."""
    return float(np.dot(T[:3, 2], cam.origin - T[:3, 3])) > 0


def in_image(cam: Camera, uv: np.ndarray, depth: np.ndarray, margin: float = 2.0, max_deg: float = 80.0) -> bool:
    """All points in front of the camera, inside the image by margin px, and within
    max_deg of the optical axis (the fisheye's dark rim)."""
    if (depth <= 0.02).any():
        return False
    if (uv[:, 0] < margin).any() or (uv[:, 1] < margin).any():
        return False
    if (uv[:, 0] > cam.width - 1 - margin).any() or (uv[:, 1] > cam.height - 1 - margin).any():
        return False
    ang = np.degrees(np.arccos(np.clip(cam.unproject(uv)[:, 2], -1, 1)))
    return bool((ang <= max_deg).all())


def off_image(cam: Camera, uv: np.ndarray, depth: np.ndarray) -> bool:
    """Wholly outside the image (or behind the camera)."""
    if (depth <= 0.02).all():
        return True
    return bool((uv[:, 0] < 0).all() or (uv[:, 1] < 0).all() or (uv[:, 0] > cam.width - 1).all()
                or (uv[:, 1] > cam.height - 1).all())


def view_labels(cam: Camera, T: np.ndarray) -> dict:
    """The geometric labels of one view (no mask). 'status': 'positive' (front, whole label
    rectangle in the image), 'back' (the back faces the camera, phone in the image),
    'negative' (wholly off the image) or 'partial' (cut by the image's edge: not used for
    training, as tools/nn_export.py skips such views)."""
    out_uv, out_d = project(cam, T, ph.label_corners())
    disp_uv, _ = project(cam, T, ph.display_corners())
    isl_uv, _ = project(cam, T, ph.island_center()[None])
    front = facing(cam, T)
    body = ph.rect_corners(ph.BODY_SIZE, z=-ph.THICK / 2)
    b_uv, b_d = project(cam, T, body)
    if off_image(cam, b_uv, b_d):
        status = 'negative'
    elif in_image(cam, out_uv, out_d) and in_image(cam, b_uv, b_d, margin=0.0, max_deg=88.0):
        status = 'positive' if front else 'back'
    else:
        status = 'partial'
    r = lambda a: [[round(float(u), 3), round(float(v), 3)] for u, v in a]  # noqa: E731
    return {
        'status': status,
        'corners': r(out_uv) if status == 'positive' else None,
        'outline': r(out_uv),
        'display_corners': r(disp_uv),
        'island': r(isl_uv)[0],
        'front': bool(front),
    }


def manifest_line(file: str, take: str, i: int, cam: str, labels: dict, T: np.ndarray, extra: dict) -> dict:
    d = {'file': file, 'take': take, 'i': int(i), 'cam': cam, 'src': 'synth', 'corners': labels['corners']}
    for k in ('outline', 'display_corners', 'island', 'front', 'status'):
        d[k] = labels[k]
    d['pose'] = [[round(float(v), 6) for v in row] for row in T]
    d['label_pose'] = [[round(float(v), 6) for v in row] for row in ph.label_pose(T)]
    d.update(extra)
    return d
