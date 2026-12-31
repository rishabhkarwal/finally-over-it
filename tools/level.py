"""the fixed solid shapes of the level, from tools/extract's recs/scene.bin"""

import pathlib
import struct

import numpy as np

RECS = pathlib.Path(__file__).resolve().parent.parent / "recs"


def outlines() -> list[np.ndarray]:
    """return the corners of every solid shape that stays in its place"""
    data, at = (RECS / "scene.bin").read_bytes(), 0

    def take(fields: str) -> tuple:
        nonlocal at
        at += struct.calcsize("<" + fields)
        return struct.unpack_from("<" + fields, data, at - struct.calcsize("<" + fields))

    take("4f32Ii")
    take("7i")
    take("i")
    local = [(p, np.array(v[:3]), v[3:7], np.array(v[7:])) for p, *v in (take("i10f") for _ in range(*take("i")))]
    # the climber, and things it can knock away
    loose = [body for body in range(*take("i")) if take("3i4f3i")[2] == 0]

    def world(points: np.ndarray, t: int) -> np.ndarray:
        while t >= 0:
            t, place, (x, y, z, w), size = local[t]
            axis, p = np.array([x, y, z]), points * size
            points = p + 2 * np.cross(axis, np.cross(axis, p) + w * p) + place
        return points

    solids = []
    for _ in range(*take("i")):
        _, transform, body, _, _, _, _, x, y, trigger, kind, count = take("4i5f3i")
        points = np.array(take(f"{2 * count}f")).reshape(-1, 2)
        if trigger or body in loose:
            continue
        if kind == 1:
            points = points[0] / 2 * [(-1, -1), (1, -1), (1, 1), (-1, 1)]
        elif kind == 2:
            turn = np.arange(18) * np.pi / 9
            points = points[0, 0] * np.c_[np.cos(turn), np.sin(turn)]
        solids.append(world(np.c_[points + [x, y], np.zeros(len(points))], transform)[:, :2])
    return solids
