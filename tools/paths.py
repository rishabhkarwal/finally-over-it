#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy>=2", "scipy>=1.14"]
# ///
"""join human climbs into a map: the way up from every place, and the human seconds left from there

usage: tools/paths.py [--pace <climb>] [--out <map.bin>] <climb.moves | trace.npz>...
a climb needs its .pot beside it; one climb alone makes a map too
the seconds left are those of the best parts of all the climbs, or with --pace those of that climb alone
"""

import argparse
import pathlib
import sys
from concurrent.futures import ProcessPoolExecutor
from itertools import repeat

import numpy as np
from level import RECS, outlines
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra
from scipy.spatial import cKDTree
from scipy.spatial.distance import cdist

STEPS = 120  # physics steps a second
TOP = 467.0  # metres up, where the climb is won
SPACING = 0.3  # metres between two points of a path
JOIN = 1.0  # metres between two paths that meet
JOIN_SPEED = 4.0  # metres a second between the speeds of two paths that meet
TURN = 20.0  # metres a second squared, what a change of speed at a join costs
SLOWEST = 2.0  # metres a second, for crossing to the other path
REACH = 12.0  # metres from a path that still belong to the map
CELL = 0.5  # metres
LOOKS = np.array([(0.5, 0.5), (0.2, 0.2), (0.8, 0.2), (0.2, 0.8), (0.8, 0.8)])  # in a cell; the first in no rock sees
KEPT = 12  # segments a cell may hold, the nearest of each second of the climb

SOLIDS = outlines()
CORNERS = np.array([(s.min(0), s.max(0)) for s in SOLIDS])
EDGES = np.concatenate([np.c_[p, np.roll(p, -1, 0)] for p in SOLIDS])
LOW, HIGH = np.minimum(EDGES[:, :2], EDGES[:, 2:]), np.maximum(EDGES[:, :2], EDGES[:, 2:])


def load(name: str) -> tuple[np.ndarray, np.ndarray]:
    """return the times and places of the pot, up to the win"""
    file = pathlib.Path(name)
    if file.suffix == ".npz":
        with np.load(file) as trace:
            t, pot = trace["t"], trace["pot"]
    else:
        pot = np.fromfile(file.with_suffix(".pot"), "<f4").reshape(-1, 2).astype(float)
        t = np.arange(1, len(pot) + 1) * (file.stat().st_size / 8 / len(pot) / STEPS)
    won = np.flatnonzero(pot[:, 1] > TOP)
    end = won[0] + 1 if len(won) else len(pot)
    return t[:end], pot[:end]


def thin(t: np.ndarray, pot: np.ndarray) -> np.ndarray:
    """return the rows (t, x, y) where the pot had moved on by SPACING, so that waiting is not a place of its own"""
    keep = [0]
    for k in range(1, len(pot)):
        if np.hypot(*(pot[k] - pot[keep[-1]])) >= SPACING:
            keep.append(k)
    if keep[-1] != len(pot) - 1:
        keep.append(len(pot) - 1)
    return np.c_[t, pot][keep]


def clear(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """return which of the lines from the point `a` to each of `b` meet no rock"""
    low, high = np.minimum(a, b.min(0)), np.maximum(a, b.max(0))
    e = EDGES[((LOW <= high) & (HIGH >= low)).all(1)]
    p, along, way = e[:, :2] - a, e[:, 2:] - e[:, :2], (b - a)[:, None]
    cross = way[..., 0] * along[:, 1] - way[..., 1] * along[:, 0]
    with np.errstate(divide="ignore", invalid="ignore"):
        u = (p[:, 0] * along[:, 1] - p[:, 1] * along[:, 0]) / cross
        v = (p[:, 0] * way[..., 1] - p[:, 1] * way[..., 0]) / cross
    return ~((u > 0) & (u < 1) & (v >= 0) & (v <= 1)).any(1)


def inside(p: np.ndarray) -> bool:
    """return whether a point is in rock"""
    for k in np.flatnonzero(((CORNERS[:, 0] <= p) & (CORNERS[:, 1] >= p)).all(1)):
        s = SOLIDS[k]
        q = np.roll(s, -1, 0)
        over = (s[:, 1] > p[1]) != (q[:, 1] > p[1])
        if (p[0] < s[over, 0] + (p[1] - s[over, 1]) * (q - s)[over, 0] / (q - s)[over, 1]).sum() % 2:
            return True
    return False


def join(paths: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """return every point of the paths, its speed and the human seconds left from it"""
    points = np.concatenate([p[:, 1:] for p in paths])
    speed = np.concatenate([np.gradient(p[:, 1:], p[:, 0], axis=0) for p in paths])
    ends = np.cumsum([len(p) for p in paths]) - 1
    won = points[ends, 1] > TOP
    if not won.any():
        sys.exit("no climb reaches the top")
    path = np.repeat(range(len(paths)), [len(p) for p in paths])
    links = []
    for p, end in zip(paths, ends, strict=True):
        k = np.arange(end - len(p) + 1, end)
        links.append(np.c_[k, k + 1, np.diff(p[:, 0])])
    tree = cKDTree(points)
    near = tree.query_ball_point(points, JOIN)
    # a path that stops short of the top goes on along the nearest one that does not
    finishing = np.flatnonzero(won[path])
    for end in ends[~won]:
        by = finishing[np.argsort(np.hypot(*(points[finishing] - points[end]).T))[:50]]
        by = by[clear(points[end], points[by])]
        near[end] += list(by[:1])
    for k, others in enumerate(near):
        to = np.array([o for o in others if o not in (k, k + 1)], int)
        apart, turn = np.hypot(*(points[to] - points[k]).T), np.hypot(*(speed[to] - speed[k]).T)
        good = (turn < JOIN_SPEED) | (apart > JOIN)
        to, apart, turn = to[good], apart[good], turn[good]
        if len(to):
            seen = clear(points[k], points[to])
            cost = apart / max(np.hypot(*speed[k]), SLOWEST) + turn / TURN
            links.append(np.c_[np.full(seen.sum(), k), to[seen], cost[seen]])
    a, b, cost = np.concatenate(links).T
    graph = csr_matrix((np.maximum(cost, 1e-6), (b.astype(int), a.astype(int))), shape=(len(points),) * 2)
    return points, speed, dijkstra(graph, indices=ends[won], min_only=True)


def retime(path: np.ndarray, pace: np.ndarray) -> np.ndarray:
    """return the seconds the climb `pace` has left at each point of a path, spread by time where the two part"""
    close = cdist(path[:, 1:], pace[:, 1:])
    for k in np.flatnonzero((close < JOIN).any(1)):
        by = np.flatnonzero(close[k] < JOIN)
        close[k, by[~clear(path[k, 1:], pace[by, 1:])]] = JOIN
    # the longest line of meetings in the same order on both, since a climb passes some places twice
    good = np.maximum(JOIN - close, 0)
    total = np.zeros((len(path) + 1, len(pace) + 1))
    for k, worth in enumerate(good):
        total[k + 1, 1:] = np.maximum.accumulate(np.maximum(total[k, 1:], total[k, :-1] + worth))
    k, by, met = len(path), len(pace), []
    while k and by:
        if total[k, by] == total[k - 1, by]:
            k -= 1
        elif total[k, by] == total[k, by - 1]:
            by -= 1
        else:
            k, by = k - 1, by - 1
            met.append((k, by))
    met = [(0, 0), *met[::-1]] if met[-1][0] else met[::-1]
    if met[-1][0] < len(path) - 1 and path[-1, 2] > TOP:
        met.append((len(path) - 1, len(pace) - 1))
    at, by = np.array(met).T
    return pace[-1, 0] - np.interp(path[:, 0], path[at, 0], pace[by, 0])


def row(corner: np.ndarray, wide: int, y: int, starts: np.ndarray, left: np.ndarray) -> list[np.ndarray]:
    """return the segments in clear sight of each cell of a row, the nearest first"""
    tree, cells = cKDTree(starts), []
    for x in range(wide):
        spots = corner + (np.array([x, y]) + LOOKS) * CELL
        near = np.array(tree.query_ball_point(spots[0], REACH), int)
        at = next((p for p in spots if not inside(p)), None) if len(near) else None
        if at is not None:
            near = near[np.argsort(np.hypot(*(starts[near] - at).T))]
            near = near[clear(at, starts[near])]
            _, one = np.unique(left[near].astype(int), return_index=True)
            near = near[np.sort(one)[:KEPT]]
        else:
            near = near[:0]
        cells.append(near)
    return cells


def main() -> None:
    ask = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ask.add_argument("climbs", nargs="+")
    ask.add_argument("--pace")
    ask.add_argument("--out", type=pathlib.Path, default=RECS / "paths.bin")
    a = ask.parse_args()
    paths = [thin(*load(name)) for name in a.climbs]
    points, speed, left = join(paths)
    if a.pace:
        pace = thin(*load(a.pace))
        if pace[-1, 2] <= TOP:
            sys.exit(f"{a.pace} does not reach the top")
        left = np.concatenate([retime(p, pace) for p in paths])
    ends = np.cumsum([len(p) for p in paths]) - 1
    first = np.setdiff1d(np.flatnonzero(np.isfinite(left)), ends)
    first = first[np.isfinite(left[first + 1])]
    corner = np.floor(points.min(0) - REACH)
    wide, high = np.ceil((points.max(0) + REACH - corner) / CELL).astype(int)
    with ProcessPoolExecutor() as pool:
        same = (repeat(points[first]), repeat(left[first]))
        rows = pool.map(row, repeat(corner), repeat(wide), range(high), *same, chunksize=8)
        cells = [cell for one in rows for cell in one]
    segments = np.c_[points[first], left[first], points[first + 1], left[first + 1], speed[first]].astype("<f4")
    begins = np.cumsum([0] + [len(c) for c in cells])
    with open(a.out, "wb") as f:
        f.write(np.array([len(first), wide, high, begins[-1]], "<i4").tobytes())
        f.write(np.array([*corner, CELL, REACH], "<f4").tobytes())
        f.write(segments.tobytes() + begins.astype("<i4").tobytes() + np.concatenate(cells).astype("<i4").tobytes())
    for name, p, end in zip(a.climbs, paths, ends, strict=True):
        begin = end - len(p) + 1
        print(f"{name}: {p[-1, 0] - p[0, 0]:.2f} s, {left[begin] - left[end]:.2f} s on the map")


if __name__ == "__main__":
    main()
