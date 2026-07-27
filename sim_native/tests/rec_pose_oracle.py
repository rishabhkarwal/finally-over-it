#!/usr/bin/env python3
"""
oracle side of the rec-gate check: replay each placed pose through SpecWorld and control for `steps` frames and dump the 7 rig bodies

SpecWorld matches native bit for bit in the settle and driven diffs, so any divergence is the engine or the port
the settle presses press_dir * press_mag when tip-seeded, else (0, 0)
"""
import json
import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", ".."))
import Box2D as b2  # noqa: E402
from sim.control import HammerControl  # noqa: E402

# reuse SpecWorld from driven_oracle, guarding argv since it parses sys.argv on import
sys.path.insert(0, HERE)
_saved_argv = sys.argv
sys.argv = [sys.argv[0]]
from driven_oracle import SpecWorld, vec  # noqa: E402
sys.argv = _saved_argv

SPEC = os.path.join(HERE, "..", "world_spec.json")
POSES = os.path.join(HERE, "..", "rec_poses.json")
DUMP = os.path.join(HERE, "..", "..", "sim", "world_dump.json")
STEPS = int(sys.argv[1]) if len(sys.argv) > 1 else 60  # 30 in-reset plus 30 outer
POSE_I = int(sys.argv[2]) if len(sys.argv) > 2 else -1  # -1 means all
OUT = sys.argv[3] if len(sys.argv) > 3 else os.path.join(HERE, "..", "rec_oracle.json")

RIG = ("Player", "Hub", "Slider", "Handle", "PoleMiddle", "Tip", "Cursor")


def apply_pose(w, rig):
    for name, s in rig.items():
        b = w.rig_bodies[name]
        b.position = vec(s["pos"])
        b.angle = float(s["angle"])
        b.linearVelocity = vec(s["vel"])
        b.angularVelocity = float(s["av"])


def main():
    spec = json.load(open(SPEC))
    doc = json.load(open(POSES))
    press_mag = float(doc.get("press_mag", 3.0))
    poses = doc["poses"]
    sel = range(len(poses)) if POSE_I < 0 else [POSE_I]

    results = []
    for pi in sel:
        pose = poses[pi]
        w = SpecWorld(spec)
        apply_pose(w, pose["rig"])
        ctl = HammerControl(w, trackpad=bool(spec["control"].get("trackpad", True)),
                            deadzone=float(spec["control"].get("deadzone", 0.02)),
                            mouse_sensitivity=float(spec["control"].get("mouseSensitivity", 2.4)),
                            dump_path=DUMP)
        ctl.snap_cursor_to_hammer(reset_state=True)
        pd = pose["press_dir"]
        for _ in range(STEPS):
            if pd is not None:
                ctl.tick(pd[0] * press_mag, pd[1] * press_mag)
            else:
                ctl.tick(0.0, 0.0)
            w.b2world.Step(w.dt, w.vel_it, w.pos_it)
            ctl.after_step()
        rig = {}
        for name in RIG:
            b = w.rig_bodies[name]
            p, v = b.position, b.linearVelocity
            rig[name] = {"pos": [p.x, p.y], "angle": b.angle,
                         "vel": [v.x, v.y], "av": b.angularVelocity}
        results.append({"frame": pose["frame"], "py": pose["py"], "rig": rig})
    json.dump(results, open(OUT, "w"))
    print(f"rec_oracle: {len(results)} poses x {STEPS} steps -> {OUT}")


if __name__ == "__main__":
    main()
