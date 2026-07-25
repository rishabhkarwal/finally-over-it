"""
headless matplotlib renderer for the Box2D world, saving PNG snapshots

draws terrain chain loops, dynamic fixtures coloured by body and joints, with the camera on the pot
"""
from __future__ import annotations

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon as MplPolygon, Circle as MplCircle
from matplotlib.collections import LineCollection

from Box2D import b2PolygonShape, b2CircleShape, b2ChainShape, b2LoopShape


def _fixture_world_points(fixture, body):
    shape = fixture.shape
    xf = body.transform
    if isinstance(shape, (b2ChainShape, b2LoopShape)):
        return [tuple(xf * v) for v in shape.vertices]
    if isinstance(shape, b2PolygonShape):
        return [tuple(xf * v) for v in shape.vertices]
    return None


def render_world(world, out_path: str, view_radius: float = 8.0, title: str = None):
    """render a GOIWorld to a PNG at out_path, centred on the pot"""
    fig, ax = plt.subplots(figsize=(9, 9), dpi=130)
    ax.set_aspect("equal")

    body_colors = {
        "Player": "#3b7dd8",
        "Hub": "#e07b39",
        "Slider": "#3fa34d",
        "Handle": "#c94040",
        "PoleMiddle": "#8859b3",
        "Tip": "#d6b32e",
        "Cursor": "#2fb0b0",
    }

    terrain_segments = []
    prop_patches = []
    rig_patches = []

    # walk every Box2D body: terrain colliders aren't in world.bodies, and drawing only that dict dropped all 281 chains
    iid_by_body = {id(body): iid for iid, body in world.bodies.items()}
    for body in world.b2world.bodies:
        rbd = world.body_defs.get(iid_by_body.get(id(body)))
        for fixture in body.fixtures:
            shape = fixture.shape
            if isinstance(shape, (b2ChainShape, b2LoopShape)):
                pts = _fixture_world_points(fixture, body)
                if pts:
                    loop = pts + [pts[0]]
                    for i in range(len(loop) - 1):
                        terrain_segments.append([loop[i], loop[i + 1]])
            elif isinstance(shape, b2PolygonShape):
                pts = _fixture_world_points(fixture, body)
                if not pts:
                    continue
                name = rbd.name if rbd else None
                color = body_colors.get(name, "#999999")
                is_rig = name in body_colors
                patch = MplPolygon(pts, closed=True,
                                    facecolor=color if is_rig else "#bbbbbb",
                                    edgecolor="black", linewidth=0.5,
                                    alpha=0.85 if is_rig else 0.5, zorder=3 if is_rig else 2)
                (rig_patches if is_rig else prop_patches).append(patch)
            elif isinstance(shape, b2CircleShape):
                center = body.transform * shape.pos
                name = rbd.name if rbd else None
                color = body_colors.get(name, "#999999")
                is_rig = name in body_colors
                patch = MplCircle(tuple(center), shape.radius,
                                   facecolor=color if is_rig else "#bbbbbb",
                                   edgecolor="black", linewidth=0.5,
                                   alpha=0.85 if is_rig else 0.5, zorder=3 if is_rig else 2)
                (rig_patches if is_rig else prop_patches).append(patch)

    if terrain_segments:
        lc = LineCollection(terrain_segments, colors="#555555", linewidths=1.0, zorder=1)
        ax.add_collection(lc)
    for p in prop_patches:
        ax.add_patch(p)
    for p in rig_patches:
        ax.add_patch(p)

    # joints: a line between the two world anchors
    for name, joint in world.joints.items():
        try:
            a = joint.anchorA
            b = joint.anchorB
            ax.plot([a[0], b[0]], [a[1], b[1]], color="black", linewidth=1.2,
                    marker="o", markersize=2, zorder=4)
        except Exception:
            pass

    pot = world.pot_body()
    cx, cy = pot.position.x, pot.position.y
    ax.set_xlim(cx - view_radius, cx + view_radius)
    ax.set_ylim(cy - view_radius, cy + view_radius)
    ax.set_title(title or "GOI Box2D sim — rig + terrain (camera follows pot)")
    ax.set_xlabel("x")
    ax.set_ylabel("y")

    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


if __name__ == "__main__":
    import sys, os
    sys.path.insert(0, os.path.dirname(__file__))
    from world import build_world

    w = build_world()
    w.set_all_motors_off()
    for _ in range(600):
        w.step()
    out = os.path.join(os.path.dirname(__file__), "rest_pose.png")
    render_world(w, out)
    print("saved", out)
