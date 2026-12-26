"""write run_logs/splits.tsv, the table the in-game HUD compares a run with

each line is a name, x min, x max, y min, then one time per reference
usage: splits.py   times are on the game's own timer, from the level load to the credits, as on speedrun.com; -1 is unknown
the last live climb becomes the best one, run_logs/show/best_pot.bin, if it won in less time
"""

import pathlib
import shutil
import struct

ANY = 1000.0
RATE = 30  # pot points a second in live_pot.bin
OPENING = 656 / 120  # the game's timer at the first point
CREDITS = 0.3  # the credits start this long after the pot passes the last split's height, measured on the best climb
# where the pot was as each official split fired, read off the record video against the colliders, to about 1 unit
SPLITS = [
    ("Tutorial", -10.3, ANY, -ANY),
    ("Devil's Chimney", -ANY, ANY, 82.5),
    ("Slide Skip", -ANY, ANY, 123.4),
    ("Furniture", -ANY, 5.2, 160.0),
    ("Orange Hell", -ANY, ANY, 216.7),
    ("Anvil Jump", -ANY, ANY, 250.3),
    ("Bucket Jump", -ANY, ANY, 282.7),
    ("Ice Mountain", -ANY, ANY, 317.3),
    ("Tower", -ANY, ANY, 360.0),
    ("Space", -ANY, ANY, 467.0),
]
# official timer at each split
# WR: Oyama, 58.326 s, youtube SHqur9qMCLM; TAS: orzy and L, 39.893 s, normal cursor range, youtube Xm9UHI2hAaE
OFFICIAL = {
    "WR": [8.474, 16.092, 21.721, 26.807, 32.293, 38.020, 43.741, 47.811, 51.483, 58.326],
    "TAS": [7.892, 12.925, 17.200, 19.717, 23.333, 26.792, 30.667, 32.783, 35.400, 39.893],
}


def times(pots: list[tuple[float, float]]) -> list[float]:
    """return when a climb passes each split, in order; -1 for those it never reaches"""
    out = []
    for k, (x, y) in enumerate(pots):
        while len(out) < len(SPLITS):
            _, left, right, up = SPLITS[len(out)]
            if not (left <= x <= right and y >= up):
                break
            out.append(OPENING + (k + 1) / RATE + (CREDITS if len(out) == len(SPLITS) - 1 else 0))
    return out + [-1.0] * (len(SPLITS) - len(out))


def load(path: pathlib.Path) -> list[float]:
    return times(list(struct.iter_unpack("<2f", path.read_bytes()))) if path.exists() else [-1.0] * len(SPLITS)


runs = pathlib.Path(__file__).parents[1] / "run_logs"
best, last = runs / "show/best_pot.bin", runs / "show/live_pot.bin"
if load(last)[-1] > 0 and not 0 < load(best)[-1] <= load(last)[-1]:
    shutil.copy(last, best)
table = {"Best": load(best)} | OFFICIAL
lines = ["\t".join(["split", "x min", "x max", "y min", *table])]
lines += ["\t".join([s[0], *map(str, s[1:]), *(f"{t[k]:.3f}" for t in table.values())]) for k, s in enumerate(SPLITS)]
(runs / "splits.tsv").write_text("\n".join(lines) + "\n")
print("\n".join(lines))
