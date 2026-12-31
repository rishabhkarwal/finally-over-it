#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.12,<3.15"
# dependencies = ["numpy>=2"]
# ///
"""gate: a win written as a .rec and turned back into a ghost without its own poses matches itself; skipped without wins"""

import pathlib
import sys
import tempfile
from importlib.machinery import SourceFileLoader
from importlib.util import module_from_spec, spec_from_loader

import numpy as np

FILE = pathlib.Path(__file__).resolve().parent.parent / "tools/ghost"
LOADER = SourceFileLoader("ghost", str(FILE))
tool = module_from_spec(spec_from_loader("ghost", LOADER))
LOADER.exec_module(tool)

LIMITS = {"Mesh": 0.1, "RetopoGroup1": 0.25, "mixamorig:Head": 0.25, "mixamorig:LeftHand": 0.35}  # metres, nine in ten


def as_rec(poses: np.ndarray, names: list[str]) -> np.ndarray:
    """return the lines the speedrun plugin would write for a ghost, as far as tools/ghost reads them"""
    lines, pot = np.zeros((len(poses), tool.NUMBERS)), poses[:, names.index("Mesh")]
    lean = 2 * np.arctan2(pot[:, 5], pot[:, 6])
    lines[:, 7:9] = pot[:, :2] - tool.turned(np.tile(tool.MESH, (len(poses), 1)), lean)
    lines[:, :2], lines[:, 37] = lines[:, 7:9], np.degrees(lean)
    for body, name in enumerate(tool.HAMMER, 3):
        x, y, z, w = poses[:, names.index(name), 3:].T
        angle = np.arctan2(2 * (y * z - w * x), 2 * (x * z + w * y)) + np.pi - (tool.HEAD_TURN if body == 5 else 0)
        off = tool.turned(np.tile(tool.HEAD_OFF, (len(poses), 1)), angle) if body == 5 else 0
        lines[:, 7 + 2 * body : 9 + 2 * body] = poses[:, names.index(name), :2] - off
        lines[:, 37 + body] = np.degrees(np.unwrap(angle))
    steps = np.arange((len(poses) - 1) * tool.EVERY + 1) / tool.EVERY
    lines = np.stack([np.interp(steps, range(len(poses)), column) for column in lines.T], 1)
    lines[1:, 19:21] = np.diff(lines[:, :2], axis=0) * 120
    return lines


def main() -> None:
    wins = sorted(tool.WINS.glob("*.ghost"))
    if len(wins) < 2:
        print(f"needs two ghosts in {tool.WINS}")
        sys.exit(77)
    header, real = tool.read_ghost(wins[0])
    names = header[header.index(b"Handle") :].decode().split("\n")
    with tempfile.TemporaryDirectory() as folder:
        for win in wins[1:]:
            (pathlib.Path(folder) / win.name).symlink_to(win)
        tool.WINS, file = pathlib.Path(folder), f"{folder}/win.rec"
        np.savetxt(file, as_rec(real, names), "%.7g", ",")
        made = tool.ghost(tool.read_rec(file), file, names, tool.library()[1])
    count = min(len(made), len(real))
    failed = abs(len(made) - len(real)) > 3
    for name, limit in LIMITS.items():
        i = names.index(name)
        off = np.percentile(np.linalg.norm(made[:count, i, :3] - real[:count, i, :3], axis=1), 90)
        print(f"{name}: within {off:.3f} m in nine poses of ten, {limit} allowed")
        failed |= off > limit
    sys.exit(int(failed))


if __name__ == "__main__":
    main()
