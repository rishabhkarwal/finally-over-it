"""write the camera's path for a film of a replay against a ghost: x, y and half height of the view, per physics step

usage: film.py <climb.ghost> <other.ghost> <out.bin>
both runs are known in advance, so the camera looks ahead, and frames both climbers while they are close enough
"""

import math
import pathlib
import struct
import sys

RATE, EVERY = 120, 4  # physics steps a second, and steps a pose
END = 52.9  # seconds from the first move, when the record ends
TOP = 467.0  # height of the pot when the credits start
ASPECT = 16 / 9
CLOSE, WIDE, FAR = 6.0, 8.5, 14.0  # half heights in metres: the first shot, following one climber, and the widest
REACH = 4.5  # the climber and the hammer reach this far from the pot
HOLD = 1.5  # seconds a shot of both must last to be worth it
# seconds after the top: the view starts to widen, shows both climbers, starts to close in, and reaches the ghost
LAST = (0.3, 2.5, 4.0, 6.2)


def pots(path: str) -> list[tuple[float, float]]:
    """return the pot's place in every pose of a recording, whose first field is a string of 7-bit length"""
    data = pathlib.Path(path).read_bytes()
    size = shift = at = 0
    while True:
        byte = data[at]
        size |= (byte & 127) << shift
        shift, at = shift + 7, at + 1
        if byte < 128:
            break
    names = data[at : at + size].decode().split("\n")
    pose = 28 * len(names)
    first = at + size + 28 * names.index("Mesh")
    return [struct.unpack_from("<2f", data, i) for i in range(first, len(data) - pose, pose)]


def smooth(values: list[float], seconds: float) -> list[float]:
    """return the values under a Gaussian of this width, holding the ends"""
    width = seconds * RATE / EVERY
    reach = math.ceil(3 * width)
    weights = [math.exp(-0.5 * (k / width) ** 2) for k in range(-reach, reach + 1)]
    total, last = sum(weights), len(values) - 1
    return [
        sum(w * values[min(max(i + k - reach, 0), last)] for k, w in enumerate(weights)) / total
        for i in range(last + 1)
    ]


def ease(t: float) -> float:
    """return 0 before 0 and 1 after 1, starting and stopping gently"""
    t = min(max(t, 0.0), 1.0)
    return t * t * t * (t * (6 * t - 15) + 10)


def zoom(a: tuple[float, ...], b: tuple[float, ...], part: float) -> tuple[float, ...]:
    """return the shot this far from a to b, changing size at an even ratio about one fixed point"""
    size = a[2] * (b[2] / a[2]) ** part
    move = (size - a[2]) / (b[2] - a[2]) if a[2] != b[2] else part
    return a[0] + move * (b[0] - a[0]), a[1] + move * (b[1] - a[1]), size


def main() -> None:
    you, ghost = pots(sys.argv[1]), pots(sys.argv[2])
    n = int(END * RATE / EVERY) + 1
    # its recording stops a few poses short
    ghost += [ghost[-1]] * 3
    if len(ghost) < n or you[-1][1] < TOP:
        raise SystemExit(f"the ghost must last {END} s, and the climb must reach the top")
    you += [you[-1]] * (n - len(you))
    fit = [max(abs(a[1] - b[1]), abs(a[0] - b[0]) / ASPECT) / 2 + REACH for a, b in zip(you[:n], ghost)]
    both = [f < FAR for f in fit]
    start = 0
    for i in range(1, n + 1):
        if i == n or both[i] != both[start]:
            if both[start] and i - start < HOLD * RATE / EVERY:
                both[start:i] = [False] * (i - start)
            start = i
    share = smooth([0.5 * b for b in both], 0.5)
    xs, ys = ([a[k] + s * (b[k] - a[k]) for a, b, s in zip(you, ghost, share)] for k in (0, 1))
    size = [max(WIDE, f) if b else WIDE for f, b in zip(fit, both)]
    for i in range(n):
        t = i * EVERY / RATE
        if t < 1.0:
            size[i] = CLOSE
    xs, ys = smooth(xs, 0.3), smooth(ys, 0.3)
    size = [math.exp(v) for v in smooth([math.log(v) for v in size], 0.6)]
    top = next(i for i, a in enumerate(you) if a[1] > TOP)
    gx, gy = (smooth([b[k] for b in ghost], 0.3) for k in (0, 1))
    for i in range(top, n):
        out, wide, closer, there = (after + top * EVERY / RATE for after in LAST)
        t = i * EVERY / RATE
        a, b = you[i], ghost[i]
        both_shot = (a[0] + b[0]) / 2, (a[1] + b[1]) / 2, 1.3 * max(abs(a[1] - b[1]), abs(a[0] - b[0]) / ASPECT) / 2
        shot = zoom((xs[i], ys[i], size[i]), both_shot, ease((t - out) / (wide - out)))
        xs[i], ys[i], size[i] = zoom(shot, (gx[i], gy[i], WIDE), ease((t - closer) / (there - closer)))
    worst = max(max(abs(a[1] - y), abs(a[0] - x) / ASPECT) / h for a, x, y, h in zip(you[:top], xs, ys, size))
    print(
        f"{END} s, widest {2 * max(size):.0f} m, both in view {sum(both) / n:.0%}, pot at most {worst:.0%} to the edge"
    )
    with open(sys.argv[3], "wb") as out:
        for i in range((n - 1) * EVERY):
            a, part = i // EVERY, i % EVERY / EVERY
            out.write(struct.pack("<3f", *(v[a] + part * (v[a + 1] - v[a]) for v in (xs, ys, size))))


main()
