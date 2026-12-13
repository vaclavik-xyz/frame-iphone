"""Time-continuous ground truth from labels and corner error against a drawn pose.

Training labels (tools/nn_labels.py) give the phone's world pose and per-camera visibility
at discrete labelled sets. ``Truth`` interpolates between nearby labels so any render tick
can be scored; ``corner_error_mm`` measures how far the four outline corners lie from truth,
ignoring the 180-degree top/bottom flip (flash labels do not reliably fix which end is up).
"""
from __future__ import annotations

import json
from typing import Iterable

import numpy as np

from .geom import interp_pose
from .pose import DEFAULT_SIZE, model_corners

_FLIP_Z = np.diag([-1.0, -1.0, 1.0])


class Truth:
    """World poses and visibility interpolated from a take's labels.jsonl."""

    def __init__(self, labels: Iterable[dict], truth_gap: float = 0.15):
        ordered = sorted(labels, key=lambda d: int(d['t_ns']))
        self.truth_gap = float(truth_gap)
        self._gap_ns = int(round(self.truth_gap * 1e9))
        self.t = np.array([int(d['t_ns']) for d in ordered], dtype=np.int64)
        self.world = [np.asarray(d['world'], dtype=float) for d in ordered]
        self.vis = [dict(d.get('vis') or {}) for d in ordered]
        scales = [float(d['scale']) for d in ordered if d.get('scale') is not None]
        self.scale: float = float(np.median(scales)) if scales else 1.0
        self.size: tuple[float, float] = (DEFAULT_SIZE[0] * self.scale, DEFAULT_SIZE[1] * self.scale)

    @classmethod
    def from_jsonl(cls, path: str, truth_gap: float = 0.15) -> Truth:
        labels: list[dict] = []
        with open(path) as f:
            for line in f:
                s = line.strip()
                if s:
                    labels.append(json.loads(s))
        return cls(labels, truth_gap=truth_gap)

    def pose(self, t_ns: int) -> np.ndarray | None:
        """4x4 world pose at t_ns, interpolated when the bracketing labels are within truth_gap."""
        n = len(self.t)
        if n == 0:
            return None
        i = int(np.searchsorted(self.t, t_ns))
        if i < n and int(self.t[i]) == t_ns:
            return self.world[i].copy()
        if i == 0 or i == n:
            return None
        t0, t1 = int(self.t[i - 1]), int(self.t[i])
        dt = t1 - t0
        if dt <= 0 or dt > self._gap_ns:
            return None
        return interp_pose(self.world[i - 1], self.world[i], (t_ns - t0) / dt)

    def _nearest_vis(self, t_ns: int) -> dict[str, str] | None:
        n = len(self.t)
        if n == 0:
            return None
        i = int(np.searchsorted(self.t, t_ns))
        if i == 0:
            idx = 0
        elif i == n:
            idx = n - 1
        else:
            idx = i - 1 if (t_ns - int(self.t[i - 1])) <= (int(self.t[i]) - t_ns) else i
        dist = abs(int(self.t[idx]) - t_ns)
        if dist == 0 or dist < self._gap_ns:
            return self.vis[idx]
        return None

    def in_view(self, t_ns: int) -> bool | None:
        """True if the nearest label within truth_gap has 'in' for any camera; None if none."""
        v = self._nearest_vis(t_ns)
        if v is None:
            return None
        return any(state == 'in' for state in v.values())

    def known_out(self, t_ns: int) -> bool:
        """True if the nearest label within truth_gap has 'out' for every camera."""
        v = self._nearest_vis(t_ns)
        if not v:
            return False
        return all(state == 'out' for state in v.values())

    def speed(self, t_ns: int) -> float | None:
        """Linear speed in m/s from the labels around t_ns, using the same truth_gap rule."""
        n = len(self.t)
        if n < 2:
            return None
        i = int(np.searchsorted(self.t, t_ns))
        if i < n and int(self.t[i]) == t_ns:
            left_ok = i > 0 and 0 < int(self.t[i] - self.t[i - 1]) <= self._gap_ns
            right_ok = i + 1 < n and 0 < int(self.t[i + 1] - self.t[i]) <= self._gap_ns
            if left_ok and right_ok:
                dt = int(self.t[i + 1] - self.t[i - 1])
                dp = self.world[i + 1][:3, 3] - self.world[i - 1][:3, 3]
            elif left_ok:
                dt = int(self.t[i] - self.t[i - 1])
                dp = self.world[i][:3, 3] - self.world[i - 1][:3, 3]
            elif right_ok:
                dt = int(self.t[i + 1] - self.t[i])
                dp = self.world[i + 1][:3, 3] - self.world[i][:3, 3]
            else:
                return None
            return float(np.linalg.norm(dp) / (dt / 1e9))
        if i == 0 or i == n:
            return None
        dt = int(self.t[i] - self.t[i - 1])
        if dt <= 0 or dt > self._gap_ns:
            return None
        dp = self.world[i][:3, 3] - self.world[i - 1][:3, 3]
        return float(np.linalg.norm(dp) / (dt / 1e9))


def corner_error_mm(D: np.ndarray, T: np.ndarray, size: tuple[float, float] = DEFAULT_SIZE) -> float:
    """Mean distance (mm) of the four outline corners under D and T, allowing a 180 deg z-flip."""
    pts = model_corners(size)
    pt = pts @ T[:3, :3].T + T[:3, 3]
    pd = pts @ D[:3, :3].T + D[:3, 3]
    pd_flip = pts @ (D[:3, :3] @ _FLIP_Z).T + D[:3, 3]
    e1 = float(np.mean(np.linalg.norm(pd - pt, axis=1)) * 1000.0)
    e2 = float(np.mean(np.linalg.norm(pd_flip - pt, axis=1)) * 1000.0)
    return min(e1, e2)


def top_correct(D: np.ndarray, T: np.ndarray) -> bool:
    """True when D's +x axis (top end) lies within 90 degrees of T's."""
    return bool(np.dot(D[:3, 0], T[:3, 0]) > 0.0)
