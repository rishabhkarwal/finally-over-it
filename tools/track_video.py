#!/usr/bin/env python3
"""
extract hammer technique from gameplay video
video shows no mouse, but pretrain.py already recovers actions from state:
    dx = hammer_angvel  * 0.5     # mouse_dx drives hammer rotation
    dy = hammer_ext_vel * 30.0    # mouse_dy drives hammer extension
so only the hammer's angle and extension per frame are needed, and both follow from the vector between pot and hammer head
world position is not recovered: the camera scrolls over one tall map, so it would need landmark registration; the demos teach technique without claiming where on the route it happened
usage:
    python3 tools/track_video.py run.mp4 --out demos/run1.csv
    python3 tools/track_video.py run.mp4 --preview      # tune the masks first
"""
import argparse
import csv
import os
import sys

import cv2
import numpy as np

# the pot is a large dark blob and the hammer warm tan wood; HSV ranges, tune them with --preview on your own footage first
POT_HSV_LO = (0, 0, 0)
POT_HSV_HI = (180, 255, 60)
HAMMER_HSV_LO = (5, 60, 60)
HAMMER_HSV_HI = (30, 255, 255)

MIN_POT_AREA = 150       # px, at 1080p; scaled below for other heights
MIN_HAMMER_AREA = 40


def largest_blob(mask, min_area):
    n, _lbl, stats, cent = cv2.connectedComponentsWithStats(mask, connectivity=8)
    best, best_area = None, min_area
    for i in range(1, n):
        area = stats[i, cv2.CC_STAT_AREA]
        if area > best_area:
            best_area, best = area, (float(cent[i][0]), float(cent[i][1]))
    return best


def track(path, preview=False, stride=1, roi=None):
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        raise SystemExit(f"cannot open {path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 60.0
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) or 1080
    scale = (h / 1080.0) ** 2
    min_pot = max(30, int(MIN_POT_AREA * scale))
    min_ham = max(12, int(MIN_HAMMER_AREA * scale))

    rows, idx, kept = [], 0, 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        idx += 1
        if stride > 1 and idx % stride:
            continue
        if roi:
            x0, y0, x1, y1 = roi
            frame = frame[y0:y1, x0:x1]

        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        pot_mask = cv2.inRange(hsv, np.array(POT_HSV_LO), np.array(POT_HSV_HI))
        ham_mask = cv2.inRange(hsv, np.array(HAMMER_HSV_LO), np.array(HAMMER_HSV_HI))
        # sky and distant hills are also warm, so keep only compact shapes
        ham_mask = cv2.morphologyEx(ham_mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        pot_mask = cv2.morphologyEx(pot_mask, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))

        pot = largest_blob(pot_mask, min_pot)
        ham = largest_blob(ham_mask, min_ham)

        if preview:
            vis = frame.copy()
            if pot:
                cv2.circle(vis, (int(pot[0]), int(pot[1])), 10, (255, 0, 255), 2)
            if ham:
                cv2.circle(vis, (int(ham[0]), int(ham[1])), 8, (0, 255, 255), 2)
            if pot and ham:
                cv2.line(vis, (int(pot[0]), int(pot[1])),
                         (int(ham[0]), int(ham[1])), (0, 255, 0), 2)
            cv2.imshow("track (q to quit)", vis)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
            continue

        if not (pot and ham):
            continue
        dx, dy = ham[0] - pot[0], pot[1] - ham[1]  # image y points down
        angle = float(np.degrees(np.arctan2(dx, dy)))  # 0 is straight up, as in hj
        ext = float(np.hypot(dx, dy))
        rows.append((idx / fps, angle, ext, pot[0], pot[1]))
        kept += 1

    cap.release()
    if preview:
        cv2.destroyAllWindows()
    return rows, fps, idx, kept


def to_demo(rows, fps, ext_ref=None):
    """convert tracked angle and extension into the velocities pretrain.py uses; extension is in pixels and the game's scale (about [-0.36, 0.70]) is unknowable without registration, so it is normalised over the clip"""
    if len(rows) < 3:
        return []
    t = np.array([r[0] for r in rows])
    ang = np.unwrap(np.radians([r[1] for r in rows]))
    ang = np.degrees(ang)
    ext_px = np.array([r[2] for r in rows])

    lo, hi = np.percentile(ext_px, 5), np.percentile(ext_px, 95)
    span = max(hi - lo, 1e-6)
    ext = -0.36 + (np.clip(ext_px, lo, hi) - lo) / span * (0.70 + 0.36)

    dt = np.diff(t, prepend=t[0] - 1.0 / fps)
    dt[dt <= 0] = 1.0 / fps
    angvel = np.gradient(ang) / dt
    extvel = np.gradient(ext) / dt

    out = []
    for i in range(len(rows)):
        out.append(dict(
            t=float(t[i]),
            hammer_angle=float(ang[i]),
            hammer_angvel=float(angvel[i]),
            hammer_ext=float(ext[i]),
            hammer_ext_vel=float(extvel[i]),
            pot_screen_x=float(rows[i][3]),
            pot_screen_y=float(rows[i][4]),
        ))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("video")
    ap.add_argument("--out", default=None, help="CSV of tracked hammer state")
    ap.add_argument("--preview", action="store_true",
                    help="Show the tracking overlay instead of writing a file. Use "
                         "this first to check the masks find the pot and hammer.")
    ap.add_argument("--stride", type=int, default=1,
                    help="Process every Nth frame.")
    ap.add_argument("--roi", default=None,
                    help="x0,y0,x1,y1 crop, to exclude a facecam or overlay.")
    args = ap.parse_args()

    roi = tuple(int(v) for v in args.roi.split(",")) if args.roi else None
    rows, fps, total, kept = track(args.video, args.preview, args.stride, roi)
    if args.preview:
        return

    demo = to_demo(rows, fps)
    print(f"{os.path.basename(args.video)}: {total} frames, "
          f"{kept} tracked ({100.0 * kept / max(total, 1):.0f}%), "
          f"{len(demo)} usable")
    if kept / max(total, 1) < 0.5:
        print("[warn] under half the frames tracked — retune the HSV ranges with "
              "--preview before trusting this", file=sys.stderr)
    if not args.out:
        return

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(demo[0].keys()))
        w.writeheader()
        w.writerows(demo)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
