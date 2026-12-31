"""play a mouse file in the game at real speed and compare the pot with the simulator's

usage: show.py <moves.bin> <pot.bin> <port>; 656 opening moves come first; pot.bin has a point per action after it
"""

import importlib.machinery
import importlib.util
import pathlib
import struct
import sys
import time

loader = importlib.machinery.SourceFileLoader("goi", str(pathlib.Path(__file__).parents[1] / "tools/goi"))
goi = importlib.util.module_from_spec(importlib.util.spec_from_loader("goi", loader))
loader.exec_module(goi)

OPENING, RATE, AFTER = 656, 120, 10 * 120

moves = list(struct.iter_unpack("<ff", pathlib.Path(sys.argv[1]).read_bytes()))
pots = list(struct.iter_unpack("<2f", pathlib.Path(sys.argv[2]).read_bytes()))
# moves an action: 4 for 30 actions a second, 2 for 60
HOLD = (len(moves) - OPENING) // len(pots)
game = goi.Game(int(sys.argv[3]))
print(game.bodies)
seen, begun = [], time.monotonic()
# ten more seconds with a still mouse, to watch the ending
for k, (dx, dy) in enumerate(moves + [(0.0, 0.0)] * AFTER):
    if k == OPENING:
        table = (pathlib.Path(__file__).parents[1] / "run_logs/splits.tsv").read_bytes()
        game.sock.sendall(b"B" + struct.pack("<i", len(table)) + table)
    seen.append(goi.BODY.iter_unpack(game.step(dx, dy)[1]))
    if k == len(moves) - 1:
        took = time.monotonic() - begun
    time.sleep(max(0.0, begun + (k + 1) / RATE - time.monotonic()))
seen = [[b[:2] for b in s] for s in seen]
ends = [seen[OPENING + HOLD * (k + 1) - 1] for k in range(len(pots))]
# the pot is the body that starts nearest the simulator's
pot = min(range(len(game.bodies)), key=lambda b: abs(ends[0][b][0] - pots[0][0]) + abs(ends[0][b][1] - pots[0][1]))
bad = [k for k, (e, p) in enumerate(zip(ends, pots)) if e[pot] != p]
print(f"{len(moves)} steps in {took:.1f} s of wall time; pot is {game.bodies[pot]}")
print(f"{len(pots) - len(bad)} of {len(pots)} points match the simulator bit for bit")
if bad:
    k = bad[0]
    print(f"first difference at action {k}, {k * HOLD / RATE:.2f} s: game {ends[k][pot]}, simulator {pots[k]}")
print(f"at the simulator's win: game {ends[-1][pot]}, simulator {pots[-1]}; ten seconds later {seen[-1][pot]}")
