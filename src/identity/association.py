"""Track ↔ detection association for ``FaceBodyTracker``: where a person can be comes
first, how alike they look second.

Measured on the 10/09 recording (15 fps, every frame tracked): between two consecutive
frames a person's box moves a median 0.006 and at most ~0.3 of its height. The old
association (score = 0.45·IoU + 0.55·appearance > 0.22, tracks in creation order) also
linked boxes a full body height or more apart, ~1 per second over three cameras: a
track taking over someone else, student id included. Here a track may only take a
detection near where it is predicted to be:

1. Tracks seen last frame are matched first, then tracks lost for a few frames, each
   stage as one optimal assignment (not track by track).
2. A pair is allowed only within a gate around the predicted position (constant
   velocity), in body heights: ``base`` for a track seen last frame, ``+ per_frame`` for
   each frame it was missed, at most ``max``. The box height may change by at most
   ``size`` (more after a gap). With timestamps, frames are counted in time
   (``frame_ms``), so a live process that falls behind and skips frames gets a wider gate.
3. Cost = distance / base + ``app_weight`` · (1 − appearance similarity). Appearance is
   left out for a detection that another box covers (``occluded``): its crop shows two
   people.
4. A lost track is re-linked only when the appearance does not contradict it
   (similarity ≥ ``relink_min_app``); otherwise the detection starts a new track.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

# fastest plausible motion, body heights per frame at 15 fps (sprint ≈ 4 heights/s)
MAX_SPEED = 0.35
# velocity is extrapolated over at most this many missed frames
PREDICT_FRAMES = 8


@dataclass(frozen=True)
class GateParams:
    base: float = 0.5
    per_frame: float = 0.25
    max: float = 1.5
    size: float = 1.5
    app_weight: float = 0.3
    relink_min_app: float = 0.30
    occluded: float = 0.3
    frame_ms: float = 1000.0 / 15  # one "frame" of the gate, when updates carry timestamps

    @classmethod
    def from_cfg(cls, cfg: dict) -> "GateParams":
        g = cfg.get("track_gate") or {}
        d = cls()
        return cls(**{k: float(g.get(k, getattr(d, k))) for k in d.__dataclass_fields__})

    def gate(self, gap: int) -> float:
        """Allowed distance (body heights) from the predicted position after ``gap`` frames."""
        return min(self.max, self.base + self.per_frame * max(0, gap - 1))

    def size_gate(self, gap: int) -> float:
        return self.size * (1.0 + 0.05 * max(0, gap - 1))


def center_h(box) -> tuple[float, float, float]:
    x1, y1, x2, y2 = map(float, box)
    return (x1 + x2) / 2.0, (y1 + y2) / 2.0, max(1.0, y2 - y1)


def covered_share(boxes: list) -> list[float]:
    """For each box, the largest share of it that one other box covers."""
    out = []
    for i, a in enumerate(boxes):
        ax1, ay1, ax2, ay2 = map(float, a)
        area = max(1e-6, (ax2 - ax1) * (ay2 - ay1))
        best = 0.0
        for j, b in enumerate(boxes):
            if i == j:
                continue
            iw = min(ax2, float(b[2])) - max(ax1, float(b[0]))
            ih = min(ay2, float(b[3])) - max(ay1, float(b[1]))
            if iw > 0 and ih > 0:
                best = max(best, iw * ih / area)
        out.append(best)
    return out


def predict(box, vel: tuple[float, float], gap: int) -> tuple[float, float, float]:
    """Predicted (cx, cy, h) ``gap`` frames after ``box`` was seen."""
    cx, cy, h = center_h(box)
    k = min(max(gap, 0), PREDICT_FRAMES)
    return cx + vel[0] * k, cy + vel[1] * k, h


def new_velocity(old_box, new_box, vel: tuple[float, float], gap: int, first: bool) -> tuple[float, float]:
    """Smoothed centre velocity (pixels per frame), capped at MAX_SPEED body heights."""
    ox, oy, oh = center_h(old_box)
    nx, ny, nh = center_h(new_box)
    g = max(1, gap)
    vx, vy = (nx - ox) / g, (ny - oy) / g
    if not first:
        vx, vy = 0.5 * vel[0] + 0.5 * vx, 0.5 * vel[1] + 0.5 * vy
    cap = MAX_SPEED * max(oh, nh)
    s = math.hypot(vx, vy)
    if s > cap:
        vx, vy = vx * cap / s, vy * cap / s
    return vx, vy


def assign(cost: np.ndarray) -> list[tuple[int, int]]:
    """Minimum-cost one-to-one pairs among the finite entries of ``cost``."""
    if cost.size == 0 or not np.isfinite(cost).any():
        return []
    try:
        from scipy.optimize import linear_sum_assignment
    except ImportError:  # greedy on the cheapest pairs
        out, used_r, used_c = [], set(), set()
        for flat in np.argsort(cost, axis=None, kind="stable"):
            r, c = divmod(int(flat), cost.shape[1])
            if not np.isfinite(cost[r, c]):
                break
            if r not in used_r and c not in used_c:
                out.append((r, c))
                used_r.add(r)
                used_c.add(c)
        return out
    big = float(np.nanmax(np.where(np.isfinite(cost), cost, np.nan))) + 1e6
    rows, cols = linear_sum_assignment(np.where(np.isfinite(cost), cost, big))
    return [(int(r), int(c)) for r, c in zip(rows, cols) if np.isfinite(cost[r, c])]


def stage_costs(preds: list[tuple[float, float, float]], gaps: list[int], det_boxes: list,
                app, p: GateParams, *, relink: bool) -> np.ndarray:
    """(tracks × detections) cost; inf where the pair is not allowed.

    ``app(i, j)`` → appearance similarity of track i and detection j, or None when it
    is not available (no embedding, or an occluded detection)."""
    C = np.full((len(preds), len(det_boxes)), np.inf)
    dets = [center_h(b) for b in det_boxes]
    for i, ((px, py, ph), gap) in enumerate(zip(preds, gaps)):
        g, sg = p.gate(gap), p.size_gate(gap)
        for j, (dx, dy, dh) in enumerate(dets):
            if max(dh / ph, ph / dh) > sg:
                continue
            d = math.hypot(dx - px, dy - py) / max(ph, dh)
            if d > g:
                continue
            s = app(i, j)
            if relink and s is not None and s < p.relink_min_app:
                continue
            C[i, j] = d / p.base + p.app_weight * (1.0 - (0.5 if s is None else float(s)))
    return C
