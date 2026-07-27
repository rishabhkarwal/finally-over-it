#!/usr/bin/env python3
"""
dense TAS reference path for the path-following reward

arc-length progress s(px, py) in [0, 1] is a potential, so rewarding its increase can't be farmed by parking
pace s_ref(t) is how far along the expert was at time t, for the capped ahead-of-pace bonus
the reference must be the same map; load_reference_path checks the spawn and refuses anything else
"""
import os
from pathlib import Path

import numpy as np

# base GOI spawn in game world space; a reference with another frame 0 is a different map
BASE_SPAWN = (-44.28, -2.42)
SPAWN_TOL = 3.0

_REPO = Path(__file__).resolve().parent
DEFAULT_REFERENCE = _REPO / "tas" / "demos_raw" / "mainmap52.log"


def _read_log_pxpy(path):
    """read the px and py columns of a demos_raw .log capture"""
    path = Path(path)
    with open(path, "r") as fh:
        header = fh.readline().strip().split(",")
    try:
        ix = header.index("px")
        iy = header.index("py")
    except ValueError as e:
        raise ValueError(f"{path}: no px/py columns in header") from e
    rows = np.genfromtxt(path, delimiter=",", skip_header=1, usecols=(ix, iy))
    if rows.ndim != 2 or rows.shape[0] < 2:
        raise ValueError(f"{path}: too few rows ({rows.shape})")
    return rows[:, 0].astype(np.float64), rows[:, 1].astype(np.float64)


class ReferencePath:
    """dense expert polyline with arc-length projection and a pace clock; potential_scale=len(LANDMARKS) keeps the reward's calibrated range"""

    def __init__(self, px, py, potential_scale=1.0, frame_dt=0.02):
        px = np.asarray(px, np.float64)
        py = np.asarray(py, np.float64)
        # drop consecutive duplicates, which make projection divide by zero
        keep = np.ones(len(px), dtype=bool)
        keep[1:] = (np.abs(np.diff(px)) > 1e-9) | (np.abs(np.diff(py)) > 1e-9)
        self.px = px[keep]
        self.py = py[keep]
        # frame index per kept vertex, so the pace clock uses real elapsed frames
        self.frame_idx = np.nonzero(keep)[0]
        self.n = len(self.px)

        seg = np.hypot(np.diff(self.px), np.diff(self.py))
        self.cum = np.concatenate([[0.0], np.cumsum(seg)])  # arc length at each vertex
        self.total = float(self.cum[-1])
        self.potential_scale = float(potential_scale)

        # per-segment geometry computed once; rebuilding it per call took ~47% of vec env step time
        self._ax = self.px[:-1]; self._ay = self.py[:-1]
        ex = self.px[1:] - self._ax; ey = self.py[1:] - self._ay
        self._ex = ex; self._ey = ey
        seg2 = ex * ex + ey * ey
        self._seg2 = np.where(seg2 < 1e-12, 1e-12, seg2)
        self._dcum = self.cum[1:] - self.cum[:-1]
        self.frame_dt = float(frame_dt)
        # pace clock: the expert's arc fraction as a function of elapsed time
        self._ref_t = self.frame_idx.astype(np.float64) * self.frame_dt
        self._ref_frac = self.cum / self.total if self.total > 0 else np.zeros(self.n)

    def arc_fraction(self, px, py):
        """route fraction in [0, 1] of the nearest point on the polyline"""
        if self.total <= 0.0:
            return 0.0
        ax, ay, ex, ey = self._ax, self._ay, self._ex, self._ey
        t = ((px - ax) * ex + (py - ay) * ey) / self._seg2
        t = np.clip(t, 0.0, 1.0)
        projx = ax + t * ex
        projy = ay + t * ey
        d2 = (projx - px) ** 2 + (projy - py) ** 2
        k = int(np.argmin(d2))
        along = self.cum[k] + t[k] * self._dcum[k]
        return float(np.clip(along / self.total, 0.0, 1.0))

    def arc_fraction_near(self, px, py, hint, window=64):
        """
        arc_fraction searching only `window` segments either side of `hint`, returning (fraction, segment) to feed back

        a global rescan of ~6.5k segments took ~34% of training time, and locality keeps switchbacks on the right branch
        """
        if self.total <= 0.0:
            return 0.0, 0
        nseg = len(self._ax)
        if hint is None:
            lo, hi = 0, nseg
        else:
            lo = max(0, int(hint) - window)
            hi = min(nseg, int(hint) + window + 1)
        ax, ay = self._ax[lo:hi], self._ay[lo:hi]
        ex, ey = self._ex[lo:hi], self._ey[lo:hi]
        t = ((px - ax) * ex + (py - ay) * ey) / self._seg2[lo:hi]
        t = np.clip(t, 0.0, 1.0)
        d2 = (ax + t * ex - px) ** 2 + (ay + t * ey - py) ** 2
        k = int(np.argmin(d2))
        # a best on the window edge may hide a nearer point outside, so rescan globally
        if hint is not None and (k == 0 and lo > 0 or k == hi - lo - 1 and hi < nseg):
            return self.arc_fraction_near(px, py, None)
        kg = lo + k
        along = self.cum[kg] + t[k] * self._dcum[kg]
        return float(np.clip(along / self.total, 0.0, 1.0)), kg

    def arc_fraction_near_batch(self, px, py, hint, window=64):
        """
        arc_fraction_near over N rows at once, matching N sequential calls row for row (hint -1 means a full scan)

        out-of-window entries are masked to +inf rather than clipped, so argmin ties break to the same index as a slice
        """
        px = np.asarray(px, np.float64)
        py = np.asarray(py, np.float64)
        hint = np.asarray(hint)
        n = px.shape[0]
        nseg = len(self._ax)
        if self.total <= 0.0:
            return np.zeros(n), np.zeros(n, np.int64)

        has_hint = hint >= 0
        # hinted rows get a window of candidates with an in-range mask; unhinted rows take the global path
        offs = np.arange(-window, window + 1)                 # (W,)
        cand = hint[:, None] + offs[None, :]                  # (N, W)
        inrange = (cand >= 0) & (cand < nseg)
        cand_c = np.clip(cand, 0, nseg - 1)                   # safe gather indices

        ax = self._ax[cand_c]; ay = self._ay[cand_c]
        ex = self._ex[cand_c]; ey = self._ey[cand_c]
        seg2 = self._seg2[cand_c]
        t = ((px[:, None] - ax) * ex + (py[:, None] - ay) * ey) / seg2
        t = np.clip(t, 0.0, 1.0)
        d2 = (ax + t * ex - px[:, None]) ** 2 + (ay + t * ey - py[:, None]) ** 2
        d2 = np.where(inrange, d2, np.inf)  # out of window, so +inf
        jbest = np.argmin(d2, axis=1)  # (N,) column within the window
        kg = cand[np.arange(n), jbest]  # global segment index

        # rows whose best sits on a window edge, plus unhinted rows, get a full global scan
        lo = hint - window
        hi = hint + window + 1
        on_left_edge = (jbest == 0) & (lo > 0)
        on_right_edge = (jbest == 2 * window) & (hi < nseg)
        need_global = (~has_hint) | (has_hint & (on_left_edge | on_right_edge))

        if need_global.any():
            gi = np.nonzero(need_global)[0]
            gpx = px[gi][:, None]; gpy = py[gi][:, None]
            tg = ((gpx - self._ax) * self._ex + (gpy - self._ay) * self._ey) / self._seg2
            tg = np.clip(tg, 0.0, 1.0)
            dg = (self._ax + tg * self._ex - gpx) ** 2 + (self._ay + tg * self._ey - gpy) ** 2
            kgg = np.argmin(dg, axis=1)
            kg = kg.copy()
            kg[gi] = kgg
            # recompute t at the chosen segment
            tsel = tg[np.arange(len(gi)), kgg]
        # arc length at the chosen segment for every row
        tk = t[np.arange(n), jbest]
        if need_global.any():
            tk = tk.copy()
            tk[gi] = tsel
        along = self.cum[kg] + tk * self._dcum[kg]
        frac = np.clip(along / self.total, 0.0, 1.0)
        return frac, kg.astype(np.int64)

    def potential(self, px, py):
        """arc-length progress in the reward's numeric range"""
        return self.arc_fraction(px, py) * self.potential_scale

    def pace_fraction(self, elapsed_s):
        """arc fraction the expert had reached elapsed_s after its start"""
        if self.total <= 0.0:
            return 0.0
        return float(np.interp(elapsed_s, self._ref_t, self._ref_frac,
                               left=0.0, right=1.0))

    def time_at_fraction(self, frac):
        """elapsed time when the expert first reached `frac`, to offset the pace clock for mid-route spawns"""
        frac = float(np.clip(frac, 0.0, 1.0))
        return float(np.interp(frac, self._ref_frac, self._ref_t,
                               left=0.0, right=self._ref_t[-1]))


def load_reference_path(path=None, potential_scale=1.0, frame_dt=0.02,
                        require_base_spawn=True):
    """load and check a reference path, from $GOI_REFERENCE_PATH or the bundled mainmap52 climb; None if missing or another map"""
    if path is None:
        path = os.environ.get("GOI_REFERENCE_PATH", str(DEFAULT_REFERENCE))
    p = Path(path)
    if not p.exists():
        return None
    px, py = _read_log_pxpy(p)
    if require_base_spawn:
        if abs(px[0] - BASE_SPAWN[0]) > SPAWN_TOL or abs(py[0] - BASE_SPAWN[1]) > SPAWN_TOL:
            raise ValueError(
                f"{p}: frame-0 spawn ({px[0]:.2f},{py[0]:.2f}) is not base-GOI "
                f"{BASE_SPAWN} — refusing a wrong-map reference path")
    return ReferencePath(px, py, potential_scale=potential_scale, frame_dt=frame_dt)


if __name__ == "__main__":
    # self-check: replaying the reference through itself should raise the potential almost monotonically to scale
    import sys
    ref_file = sys.argv[1] if len(sys.argv) > 1 else str(DEFAULT_REFERENCE)
    ref = load_reference_path(ref_file, potential_scale=11.0)
    if ref is None:
        print(f"reference not loadable: {ref_file}")
        sys.exit(1)
    px, py = _read_log_pxpy(ref_file)
    pots = np.array([ref.potential(x, y) for x, y in zip(px, py)])
    dips = int(np.sum(np.diff(pots) < -0.05))
    print(f"reference: {ref_file}")
    print(f"  vertices={ref.n} total_arclen={ref.total:.1f} scale={ref.potential_scale}")
    print(f"  potential start={pots[0]:.3f} end={pots[-1]:.3f} "
          f"min={pots.min():.3f} max={pots.max():.3f}")
    print(f"  backward dips (>0.05): {dips} / {len(pots)-1} steps")
    # the running max, which route_gain integrates, should reach ~scale
    rmax = np.maximum.accumulate(pots)
    print(f"  running-max end={rmax[-1]:.3f} (want ~{ref.potential_scale})")
    print("  VERDICT:", "CLEAN" if dips < len(pots) * 0.02 else "*** PROJECTION DIPS — investigate ***")
