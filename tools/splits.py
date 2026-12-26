"""write run_logs/splits.tsv, the table the in-game HUD compares a run with

each line is a name, x min, x max, y min, y max, then one time per reference
"-" starts the name of a part of the split below it
usage: splits.py
times are on the game's own timer, from the level load to the credits, as on speedrun.com; -1 is unknown
the last live climb becomes the best one, run_logs/show/best_pot.bin, if it won in less time
"""

import pathlib
import re
import shutil
import struct

ANY = 1000.0
SUMMIT = 467.0  # a climb counts as won from this height; saved ones end soon after it
CREDITS = 470.0  # the credits start when the pot gets here; 50.702 s from this against 50.704 s in the game
PARTS = 3  # the way between two boxes is timed in this many equal parts
SCRIPT = "https://raw.githubusercontent.com/Tairoon92/LiveSplit.ASLScripts/master/GettingOverIt/GettingOverIt.asl"
Box = tuple[float, float, float, float]  # x min, x max, y min, y max
RATE = 30  # pot points a second in live_pot.bin
OPENING = 656 / 120  # the game's timer at the first point
# a split's name here and in the community's LiveSplit script; the last one is the credits, which have no box
SPLITS = {
    "Tutorial": "Tutorial",
    "Devil's Chimney": "Chimney",
    "Slide Skip": "Slide",
    "Furniture": "Furniture",
    "Orange Hell": "Orange",
    "Anvil Jump": "Anvil",
    "Bucket Jump": "Bucket",
    "Ice Mountain": "IceMountain",
    "Tower": "Tower",
    "Space": None,
}
# official timer at each split
# WR: Oyama, 58.326 s, youtube SHqur9qMCLM; TAS: orzy and L, 39.893 s, normal cursor range, youtube Xm9UHI2hAaE
OFFICIAL = {
    "WR": [8.474, 16.092, 21.721, 26.807, 32.293, 38.020, 43.741, 47.811, 51.483, 58.326],
    "TAS": [7.892, 12.925, 17.200, 19.717, 23.333, 26.792, 30.667, 32.783, 35.400, 39.893],
}


def boxes(script: str) -> list[Box]:
    """return each split's box, which the pot must be strictly inside; the credits' is only a height"""
    out = []
    for name in SPLITS.values():
        if name is None:
            out.append((-ANY, ANY, SUMMIT, ANY))
            continue
        test = re.search(rf"if\(!old\.{name} &&(.*)\)", script)
        if test is None:
            raise SystemExit(f"{SCRIPT} has no split {name}")
        ends = {axis + side: float(v) for axis, side, v in re.findall(r"current\.([xy]) ([<>]) (-?[\d.]+)", test[1])}
        out.append((ends.get("x>", -ANY), ends.get("x<", ANY), ends.get("y>", -ANY), ends.get("y<", ANY)))
    return out


def with_parts(official: list[Box]) -> list[tuple[str, Box]]:
    """return every row's name and box: the official splits, and before each but the first its parts"""
    rows = []
    for k, (name, box) in enumerate(zip(SPLITS, official)):
        old = official[k - 1]
        # along the axis the climb moves further on; a box without both sides has no x, and the first one no height
        x0, x1 = (old[0] + old[1]) / 2, (box[0] + box[1]) / 2
        y0, y1 = max(old[2], 0), box[2]
        across = max(*map(abs, old[:2] + box[:2])) < ANY and abs(x1 - x0) > y1 - y0
        for part in range(1, PARTS if k else 1):
            at = part / PARTS
            if across:
                x = round(x0 + (x1 - x0) * at)
                rows.append((f"-x {x}", (-ANY, x, -ANY, ANY) if x1 < x0 else (x, ANY, -ANY, ANY)))
            else:
                y = round(y0 + (y1 - y0) * at)
                rows.append((f"-y {y}", (-ANY, ANY, y, ANY)))
        rows.append((name, box))
    return rows


def times(pots: list[tuple[float, float]]) -> list[float]:
    """return when a climb passes each row; -1 for those it never reaches or skips"""
    out = [-1.0] * len(ROWS)
    after = 0
    for k, (x, y) in enumerate(pots):
        whole = False
        for i in range(after, len(ROWS)):
            name, (left, right, low, high) = ROWS[i]
            # a part can't pass while an official split before it is still open, or it would hide that split
            if left < x < right and low < y < high and not (whole and name[0] == "-"):
                out[i] = OPENING + (k + 1) / RATE
                if i == len(ROWS) - 1:
                    out[i] += (CREDITS - y) / ((y - pots[k - 1][1]) * RATE)
                after = i + 1
                break
            whole |= name[0] != "-"
    return out


def load(path: pathlib.Path) -> list[float]:
    return times(list(struct.iter_unpack("<2f", path.read_bytes()))) if path.exists() else [-1.0] * len(ROWS)


root = pathlib.Path(__file__).parents[1]
runs, script = root / "run_logs", root / "recs/autosplitter.asl"
if not script.exists():
    raise SystemExit(f"{script} is missing; get it from {SCRIPT}")
ROWS = with_parts(boxes(script.read_text()))
best, last = runs / "show/best_pot.bin", runs / "show/live_pot.bin"
if load(last)[-1] > 0 and not 0 < load(best)[-1] <= load(last)[-1]:
    shutil.copy(last, best)
table = {"Best": load(best)}
for name, official in OFFICIAL.items():
    left = iter(official)
    table[name] = [-1.0 if row[0] == "-" else next(left) for row, _ in ROWS]
lines = ["\t".join(["split", "x min", "x max", "y min", "y max", *table])]
lines += ["\t".join([name, *map(str, box), *(f"{t[k]:.3f}" for t in table.values())]) for k, (name, box) in enumerate(ROWS)]
(runs / "splits.tsv").write_text("\n".join(lines) + "\n")
print("\n".join(lines))
