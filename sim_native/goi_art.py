"""
parametric vector silhouettes of the pot and hammer for the viewer, sharp at any zoom

  pot     centre (0, 0), radius ~1, up is +y; drawn at the pot body's position and angle
  hammer  butt (0, 0), tip (1, 0), head on the +y side; mapped onto the handle to tip axis
the viewer may override the colours
"""
import json
import math
import os

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))


# pot: right half-profile as (half-width, height) from base (y ~-0.9) to rim (~0.85), mirrored to close it
_POT_PROFILE = [
    (0.00, -0.90),   # base centre
    (0.34, -0.86),  # base edge, a narrow flat foot
    (0.60, -0.66),
    (0.82, -0.36),
    (0.95, -0.02),   # widest belly
    (0.90,  0.30),
    (0.72,  0.52),   # shoulder curving in to the neck
    (0.58,  0.62),  # neck, narrowest above the belly
    (0.62,  0.72),
    (0.74,  0.80),   # flared rim lip
    (0.70,  0.86),   # top of rim
    (0.00,  0.86),  # rim centre, the mouth
]


def pot_outline():
    """closed pot polygon in local units, centred on the origin"""
    right = _POT_PROFILE
    left = [(-x, y) for (x, y) in reversed(right[1:-1])]
    return np.array(right + left, dtype=np.float64)


def pot_rim_ellipse():
    """(cx, cy, rx, ry) of the rim opening for the mouth highlight"""
    return (0.0, 0.83, 0.70, 0.10)


# hammer, in the butt (0, 0) to tip (1, 0) frame: a thin shaft and an angled head at x ~0.86..1.0 on the +y side
_SHAFT_HALF_W = 0.018     # half-thickness of the wooden shaft
_GRIP_END = 0.22  # the grip covers x in [0, _GRIP_END]
_HEAD_START = 0.82  # the steel head starts here along the shaft


def hammer_traced_outline(path=None):
    """the hammer outline traced from assets/hammer.png by trace_hammer.py, as (outline[K, 2], head_split), or None if the trace is missing"""
    path = path or os.path.join(_HERE, "hammer_outline.json")
    if not os.path.exists(path):
        return None
    d = json.load(open(path))
    return np.array(d["outline"], dtype=np.float64), float(d["head_split"])


def hammer_shaft_quad():
    """the shaft as a quad from the butt to just under the head"""
    w = _SHAFT_HALF_W
    x1 = 1.0
    return np.array([(0.0, -w), (x1, -w), (x1, w), (0.0, w)], dtype=np.float64)


def hammer_grip_quad():
    """lighter wrapped grip at the butt"""
    w = _SHAFT_HALF_W * 1.15
    return np.array([(0.0, -w), (_GRIP_END, -w),
                     (_GRIP_END, w), (0.0, w)], dtype=np.float64)


def hammer_head_outline():
    """angled head near the tip, wider on the +y side, placed by hand to match the silhouette"""
    return np.array([
        (0.83, -0.045),   # underside, shaft side
        (1.00, -0.075),  # bottom striking corner, jutting down and forward
        (1.02,  0.010),
        (0.99,  0.075),   # top-forward corner
        (0.86,  0.100),  # top back, the raised heel with the eye
        (0.80,  0.060),
        (0.81, -0.010),
    ], dtype=np.float64)


def hammer_eye():
    """(cx, cy, r) of the eye hole in the head's heel"""
    return (0.855, 0.058, 0.016)


# transforms
def place_pot(outline, cx, cy, angle, radius):
    """rotate, scale and translate a local pot polygon to world; angle in radians, radius in world units"""
    ca, sa = math.cos(angle), math.sin(angle)
    x = outline[:, 0] * radius
    y = outline[:, 1] * radius
    wx = cx + x * ca - y * sa
    wy = cy + x * sa + y * ca
    return np.stack([wx, wy], axis=1)


def place_hammer(local, hx, hy, tx, ty):
    """map a local hammer polygon onto the world segment from the handle (hx, hy) to the tip (tx, ty) with a similarity transform"""
    ax = tx - hx
    ay = ty - hy
    # (ax, ay) is the world +x basis and (-ay, ax) the +y one
    wx = hx + local[:, 0] * ax - local[:, 1] * ay
    wy = hy + local[:, 0] * ay + local[:, 1] * ax
    return np.stack([wx, wy], axis=1)
