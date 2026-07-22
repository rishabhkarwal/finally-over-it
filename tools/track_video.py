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

# HSV ranges in OpenCV convention (hue 0-180)
# the pot is olive, not black; a near-black range locked onto bin bags, shadows and rock, which made the pot jump hundreds of pixels; real footage puts it at H 25-45, S 90-180, V 100-220
# the pot turns more golden each time the player finishes the game, so override with --pot-hsv per player; saturation separates it from lookalikes (pot S=134, yellow crate S=70, hammer head S=88)
POT_HSV_LO = (18, 110, 80)
POT_HSV_HI = (48, 255, 255)
# the wooden shaft is too close to the pot in hue, so they are separated by shape: the pot is a large round blob and the hammer the thin limb leaving it (see find_pot_and_hammer)
HAMMER_HSV_LO = (10, 60, 60)
HAMMER_HSV_HI = (45, 255, 255)

# pot-like means big and about as tall as wide; the small head and long thin shaft both fail
POT_MIN_FILL = 0.45      # area / bounding-box area
POT_ASPECT_MAX = 2.0     # longer side / shorter side

MIN_POT_AREA = 150       # px, at 1080p; scaled below for other heights
MIN_HAMMER_AREA = 40

# largest move per processed frame at 1080p for pot and hammer; anything further is the tracker jumping to another object
# the hammer is attached to the pot, so its head is never further than the whole assembly, roughly this many pixels at 1080p
HAMMER_REACH = 260.0
MAX_POT_JUMP = 90.0
MAX_HAM_JUMP = 160.0
REACQUIRE_AFTER = 8      # blank frames before the continuity lock is released


def largest_blob(mask, min_area, near=None, max_jump=None):
    """biggest qualifying blob, preferring one near last frame's position; picking by area alone hops between the largest dark rocks and shadows, which shows as teleports and impossible angular velocities"""
    n, _lbl, stats, cent = cv2.connectedComponentsWithStats(mask, connectivity=8)
    cands = []
    for i in range(1, n):
        area = stats[i, cv2.CC_STAT_AREA]
        if area < min_area:
            continue
        c = (float(cent[i][0]), float(cent[i][1]))
        if near is not None and max_jump is not None:
            d = np.hypot(c[0] - near[0], c[1] - near[1])
            if d > max_jump:
                continue
            # prefer close and large: distance dominates, area breaks ties
            cands.append((d - 0.02 * area, c))
        else:
            cands.append((-area, c))
    if not cands:
        return None
    cands.sort(key=lambda t: t[0])
    return cands[0][1]


def find_pot_and_hammer(pot_mask, reach_mask, min_pot, near=None, max_jump=None,
                        max_reach=1e9):
    """separate the pot from the hammer by shape, since shaft and pot overlap in hue: the pot is a large round blob, and the hammer head the point of the same region furthest from the pot centre"""
    n, lbl, stats, cent = cv2.connectedComponentsWithStats(pot_mask, connectivity=8)
    best, best_score, best_i = None, None, -1
    for i in range(1, n):
        area = stats[i, cv2.CC_STAT_AREA]
        if area < min_pot:
            continue
        w, h = stats[i, cv2.CC_STAT_WIDTH], stats[i, cv2.CC_STAT_HEIGHT]
        if w == 0 or h == 0:
            continue
        aspect = max(w, h) / float(min(w, h))
        fill = area / float(w * h)
        if aspect > POT_ASPECT_MAX or fill < POT_MIN_FILL:
            continue  # long and thin, so the shaft, not the pot
        c = (float(cent[i][0]), float(cent[i][1]))
        if near is not None and max_jump is not None:
            d = np.hypot(c[0] - near[0], c[1] - near[1])
            if d > max_jump:
                continue
            score = d - 0.02 * area
        else:
            score = -area
        if best_score is None or score < best_score:
            best, best_score, best_i = c, score, i
    if best is None:
        return None, None

    # hammer head is the furthest pixel still within reach of the pot; without the limit it picked a facecam, since skin tones share the shaft's hue
    ys, xs = np.nonzero(reach_mask)
    if len(xs) == 0:
        return best, None
    d = np.hypot(xs - best[0], ys - best[1])
    within = d <= max_reach
    if not within.any():
        return best, None
    d_in = d[within]
    reach = d_in.max()
    if reach < 1e-6:
        return best, None
    sel = within & (d >= reach * 0.85)
    if not sel.any():
        return best, None
    return best, (float(xs[sel].mean()), float(ys[sel].mean()))


def track(path, preview=False, stride=1, roi=None, save_dir=None, save_every=500,
          mask_boxes=None, pot_lo=POT_HSV_LO, pot_hi=POT_HSV_HI):
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        raise SystemExit(f"cannot open {path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 60.0
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) or 1080
    scale = (h / 1080.0) ** 2
    min_pot = max(30, int(MIN_POT_AREA * scale))
    min_ham = max(12, int(MIN_HAMMER_AREA * scale))

    # continuity limits in pixels per processed frame, scaled to the video height
    sc = h / 1080.0
    max_pot_jump = MAX_POT_JUMP * sc * max(1, stride)
    max_ham_jump = MAX_HAM_JUMP * sc * max(1, stride)
    last_pot = last_ham = None
    lost = 0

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
        if mask_boxes:
            for (bx0, by0, bx1, by1) in mask_boxes:
                frame[by0:by1, bx0:bx1] = 0

        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        pot_mask = cv2.inRange(hsv, np.array(pot_lo), np.array(pot_hi))
        ham_mask = cv2.inRange(hsv, np.array(HAMMER_HSV_LO), np.array(HAMMER_HSV_HI))
        # sky and distant hills are also warm, so keep only compact shapes
        ham_mask = cv2.morphologyEx(ham_mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        pot_mask = cv2.morphologyEx(pot_mask, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))

        # one combined mask, since pot and shaft share a hue range and shape tells them apart
        both = cv2.bitwise_or(pot_mask, ham_mask)
        both = cv2.morphologyEx(both, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
        # find the pot on the tight high-saturation mask so a washed-out crate cannot merge with it, then take the hammer head as the far end of the broad mask
        pot, ham = find_pot_and_hammer(pot_mask, both, min_pot, last_pot,
                                       max_pot_jump, max_reach=HAMMER_REACH * sc)
        # after a few blank frames the constraint is stale, so drop it and re-acquire
        if pot is None and last_pot is not None:
            lost += 1
            if lost > REACQUIRE_AFTER:
                last_pot = last_ham = None
                lost = 0
                pot = largest_blob(pot_mask, min_pot)
        if pot is not None:
            lost = 0
            last_pot = pot
        if ham is not None:
            last_ham = ham

        if save_dir and (idx % save_every == 0):
            vis = frame.copy()
            if pot:
                cv2.circle(vis, (int(pot[0]), int(pot[1])), 10, (255, 0, 255), 2)
            if ham:
                cv2.circle(vis, (int(ham[0]), int(ham[1])), 8, (0, 255, 255), 2)
            if pot and ham:
                cv2.line(vis, (int(pot[0]), int(pot[1])),
                         (int(ham[0]), int(ham[1])), (0, 255, 0), 2)
            os.makedirs(save_dir, exist_ok=True)
            cv2.imwrite(os.path.join(save_dir, f"f{idx:06d}.png"),
                        cv2.resize(vis, None, fx=2, fy=2,
                                   interpolation=cv2.INTER_NEAREST))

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
    ap.add_argument("--preview-save", default=None, metavar="DIR",
                    help="Write annotated frames to DIR instead of opening a window, "
                         "so the masks can be checked without an interactive display.")
    ap.add_argument("--preview-every", type=int, default=500,
                    help="With --preview-save, save one frame every N.")
    ap.add_argument("--stride", type=int, default=1,
                    help="Process every Nth frame.")
    ap.add_argument("--pot-hsv", default=None, metavar="h0,s0,v0,h1,s1,v1",
                    help="Override the pot colour range. The pot turns more golden "
                         "the more completions that player has, so this varies per "
                         "video. Check it with --preview-save.")
    ap.add_argument("--mask", action="append", metavar="x0,y0,x1,y1",
                    help="Blank out a region before tracking, for a facecam or "
                         "overlay. Repeatable. A streamer's skin tones sit in the "
                         "same hue range as the wooden shaft and will be tracked as "
                         "the hammer otherwise.")
    ap.add_argument("--roi", default=None,
                    help="x0,y0,x1,y1 crop, to exclude a facecam or overlay.")
    args = ap.parse_args()

    roi = tuple(int(v) for v in args.roi.split(",")) if args.roi else None
    boxes = []
    for spec in (args.mask or []):
        boxes.append(tuple(int(v) for v in spec.split(",")))
    plo, phi = POT_HSV_LO, POT_HSV_HI
    if args.pot_hsv:
        v = [int(x) for x in args.pot_hsv.split(",")]
        plo, phi = tuple(v[:3]), tuple(v[3:])
    rows, fps, total, kept = track(args.video, args.preview, args.stride, roi,
                                   args.preview_save, args.preview_every, boxes,
                                   plo, phi)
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
