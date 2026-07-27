"""
trace the hammer PNG into a polygon in the viewer's local frame

the butt is (0, 0), the tip (1, 0) and +y the head side; the viewer maps them onto the handle and tip bodies, so the outline follows the shaft
writes sim_native/hammer_outline.json as {"outline": [[x, y], ...], "head_split": t}, where t is where the wood ends along the shaft

    python sim_native/trace_hammer.py path/to/hammer.png
"""
import argparse
import json
import os
import sys

import numpy as np
import cv2


def load_mask(path):
    """foreground mask from alpha if there is one, else from non-white pixels"""
    img = cv2.imread(path, cv2.IMREAD_UNCHANGED)
    if img is None:
        sys.exit(f"could not read {path}")
    if img.ndim == 3 and img.shape[2] == 4:
        alpha = img[:, :, 3]
        mask = alpha > 32
    else:
        gray = cv2.cvtColor(img[:, :, :3], cv2.COLOR_BGR2GRAY)
        # near-white background, so foreground is anything darker
        mask = gray < 244
    # remove specks and holes so the outer contour is one loop
    mask = mask.astype(np.uint8) * 255
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, k)
    return mask


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("image")
    ap.add_argument("--out", default=os.path.join(os.path.dirname(__file__),
                                                   "hammer_outline.json"))
    ap.add_argument("--epsilon", type=float, default=0.004,
                    help="Douglas-Peucker simplification, fraction of perimeter")
    args = ap.parse_args()

    mask = load_mask(args.image)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL,
                                   cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        sys.exit("no contour found")
    cnt = max(contours, key=cv2.contourArea)
    peri = cv2.arcLength(cnt, True)
    approx = cv2.approxPolyDP(cnt, args.epsilon * peri, True)
    pts = approx.reshape(-1, 2).astype(np.float64)
    print(f"[trace] contour points: {len(cnt)} -> simplified {len(pts)}")

    # the shaft is the principal axis, so find it with PCA and point +x at the wider head end
    c = pts.mean(axis=0)
    d = pts - c
    u, s, vt = np.linalg.svd(d, full_matrices=False)
    axis = vt[0]  # principal direction, unit length
    perp = np.array([-axis[1], axis[0]])
    tproj = d @ axis  # along the axis
    wproj = d @ perp  # across the axis

    # the head is the half with the larger perpendicular spread
    tmin, tmax = tproj.min(), tproj.max()
    mid = 0.5 * (tmin + tmax)
    lo = np.abs(wproj[tproj < mid]).max()
    hi = np.abs(wproj[tproj >= mid]).max()
    head_at_high = hi >= lo
    if not head_at_high:  # flip so +x points at the head
        axis = -axis; perp = -perp; tproj = -tproj; wproj = -wproj
        tmin, tmax = -tmax, -tmin

    # normalise so the butt is x=0 and the tip x=1
    length = tmax - tmin
    x = (tproj - tmin) / length
    y = wproj / length  # keep the aspect ratio
    outline = np.stack([x, y], axis=1)

    # head_split: the along-axis fraction where the width first jumps toward the head's
    order = np.argsort(x)
    xs = x[order]
    ws = np.abs(y[order])
    head_w = ws[xs > 0.5].max() if (xs > 0.5).any() else ws.max()
    thresh = 0.5 * head_w
    wide = xs[ws > thresh]
    head_split = float(wide.min()) if len(wide) else 0.8

    data = {"outline": outline.tolist(), "head_split": head_split,
            "n_points": len(outline)}
    with open(args.out, "w") as f:
        json.dump(data, f)
    print(f"[trace] wrote {args.out}: {len(outline)} pts, "
          f"head_split={head_split:.3f}")
    # ASCII preview
    W, H = 60, 18
    grid = [[" "] * W for _ in range(H)]
    for px, py in outline:
        gx = int(px * (W - 1))
        gy = int((py + 0.5) * (H - 1))
        if 0 <= gx < W and 0 <= gy < H:
            grid[gy][gx] = "#"
    print("[trace] preview (handle left -> head right):")
    for row in grid:
        print("   " + "".join(row))


if __name__ == "__main__":
    main()
