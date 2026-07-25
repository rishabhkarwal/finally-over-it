#!/usr/bin/env python3
"""
diff two capture logs aligned at frame 0; both replay the same GOI.rec from spawn, so a clean automated capture tracks the manual one within a few world units
usage: diff_capture.py <automated.log> <manual_baseline.log>
"""
import sys
import numpy as np
from rec_to_demos import _read_columns, _col, _spawn_index


def main():
    a_path, b_path = sys.argv[1], sys.argv[2]
    for tag, p in (("A(auto)", a_path), ("B(manual)", b_path)):
        cols, n = _read_columns(__import__("pathlib").Path(p))
        px, py = _col(cols, "px", 0.0), _col(cols, "py", 0.0)
        _, jumps = _spawn_index(cols)
        print(f"{tag}: {n} rows  start=({px[0]:.2f},{py[0]:.2f})  "
              f"end=({px[-1]:.2f},{py[-1]:.2f})  teleports={jumps}")

    ca, _ = _read_columns(__import__("pathlib").Path(a_path))
    cb, _ = _read_columns(__import__("pathlib").Path(b_path))
    axp, ayp = _col(ca, "px", 0.0), _col(ca, "py", 0.0)
    bxp, byp = _col(cb, "px", 0.0), _col(cb, "py", 0.0)
    m = min(len(axp), len(bxp))
    dpx = np.abs(axp[:m] - bxp[:m])
    dpy = np.abs(ayp[:m] - byp[:m])
    print(f"\naligned frames: {m}")
    print(f"px: max|Δ|={dpx.max():.3f}  mean|Δ|={dpx.mean():.3f}")
    print(f"py: max|Δ|={dpy.max():.3f}  mean|Δ|={dpy.mean():.3f}")
    worst = int(np.argmax(dpx + dpy))
    print(f"worst frame {worst}: A=({axp[worst]:.2f},{ayp[worst]:.2f}) "
          f"B=({bxp[worst]:.2f},{byp[worst]:.2f})")
    ok = dpx.max() < 5.0 and dpy.max() < 5.0
    print("\nVERDICT:", "MATCH (clean)" if ok else "DIVERGE (capture start is corrupt)")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
