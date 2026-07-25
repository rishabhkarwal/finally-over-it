"""
gate: step response of the control layer against game traces

runs the input battery from tools/capture_step_response.py through HammerControl, saves sim/sim_traces.json and plots against sim/game_traces.json
pass over the first 60 steps: hinge RMSE under 5 deg and slider RMSE under 0.05 on every non-null case, and the null case at rest on both sides
game and sim joint readings have different zeros, so one offset per side is fitted at t=0 and never refit, so a real transient can't be masked

    venv/bin/python sim/test_step_response.py
"""
import json
import math
import os
import sys

sys.path.insert(0, os.path.dirname(__file__))

import world
from world import RAD2DEG
import control

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

GAME_TRACES_PATH = os.path.join(os.path.dirname(__file__), "game_traces.json")
SIM_TRACES_PATH = os.path.join(os.path.dirname(__file__), "sim_traces.json")
PNG_PATH = os.path.join(os.path.dirname(__file__), "step_response.png")

N_STEPS = 180
RMSE_WINDOW = 60  # first 0.5 s
HINGE_RMSE_TOL_DEG = 5.0
SLIDER_RMSE_TOL = 0.05
NULL_REST_ANGLE_TOL_DEG = 1.0
NULL_REST_EXT_TOL = 0.01

# null-settle the sim with the control law live before recording t0, like the game capture does
#
# set_spawn_state() isn't a Box2D equilibrium (the slider drifts ~0.15 units in 4-5 steps), so a cold t0 would leak that transient into the fixed offset; redo the cursor snap and bearing calibration after settling
MAX_SETTLE_STEPS = 200
SETTLE_ANGVEL_TOL_DEG = 1.0  # deg/s, as SETTLE_ANGVEL_TOL in the capture script
SETTLE_EXTVEL_TOL = 0.01  # units/s, as SETTLE_EXTVEL_TOL in the capture script
SETTLE_SUSTAIN = 5


MVA_FIXED_POINT = 0.101   # zero-input fixed point of the mva recurrence:
                           # mva = Lerp(mva, max(0.1*0, 0.001), 0.05) + 0.005
                           # solves 0.05*(m*-0.001) = 0.005, so m* ~= 0.101
MVA_SETTLE_TOL = 0.0005    # convergence tolerance around MVA_FIXED_POINT


def null_settle(hc: control.HammerControl, w: "world.GOIWorld"):
    """
    run zero ticks through the live control law until both joint velocities stay under tolerance for SETTLE_SUSTAIN steps and mva reaches ~0.101, or MAX_SETTLE_STEPS

    velocities settle almost at once but mva takes ~60-90 ticks, and an early exit gave the first input tick a slow start against the game
    """
    hj = w.joints_by_role["hj"]
    sj = w.joints_by_role["sj"]
    quiet_run = 0
    for i in range(MAX_SETTLE_STEPS):
        hc.tick(0.0, 0.0)
        w.step()
        hc.after_step()
        angvel_deg = abs(hj.bodyB.angularVelocity) * RAD2DEG
        extvel = abs(sj.speed)
        mva_ok = abs(hc.state.mouse_velocity_average - MVA_FIXED_POINT) < MVA_SETTLE_TOL
        if angvel_deg < SETTLE_ANGVEL_TOL_DEG and extvel < SETTLE_EXTVEL_TOL and mva_ok:
            quiet_run += 1
            if quiet_run >= SETTLE_SUSTAIN:
                return i
        else:
            quiet_run = 0
    return MAX_SETTLE_STEPS


def make_world():
    return world.build_world(os.path.join(os.path.dirname(__file__), "world_dump.json"))


def run_case(hc: control.HammerControl, w: "world.GOIWorld", dx_fn, dy_fn, n_steps=N_STEPS):
    hj = w.joints_by_role["hj"]
    sj = w.joints_by_role["sj"]
    steps = []
    steps.append(dict(angle=hj.angle * RAD2DEG, ext=sj.translation,
                       px=w.pot_body().position.x, py=w.pot_body().position.y))
    for i in range(n_steps - 1):
        hc.tick(dx_fn(i), dy_fn(i))
        w.step()
        hc.after_step()
        steps.append(dict(angle=hj.angle * RAD2DEG, ext=sj.translation,
                           px=w.pot_body().position.x, py=w.pot_body().position.y))
    return steps


def build_battery():
    battery = [
        ("null", 0.0, 0.0),
        ("dx_p05", 0.5, 0.0),
        ("dx_m05", -0.5, 0.0),
        ("dy_p05", 0.0, 0.5),
        ("dy_m05", 0.0, -0.5),
        ("dx_p15", 1.5, 0.0),
        ("dy_p15", 0.0, 1.5),
        ("diag_035", 0.35, 0.35),
    ]
    return battery


def sin_dx(i):
    t = i / 120.0
    return math.sin(2 * math.pi * t * 1.0) * 0.8


def capture_sim_traces():
    traces = {}

    battery = build_battery()
    for name, dx, dy in battery:
        w = make_world()
        w.set_spawn_state()
        hc = control.HammerControl(w, trackpad=True)
        hc.snap_cursor_to_hammer()
        n_settle = null_settle(hc, w)
        # re-snap the cursor and recalibrate the bearing at the settled pose, but keep the control state: zeroing the converged mva brings back the slow start
        hc.snap_cursor_to_hammer(reset_state=False)
        steps = run_case(hc, w, (lambda i, dx=dx: dx), (lambda i, dy=dy: dy))
        traces[name] = dict(mouse_dx=dx, mouse_dy=dy, kind="constant", steps=steps)
        print(f"[sim] {name:12s} settle={n_settle:3d} "
              f"t0 angle={steps[0]['angle']:9.3f} ext={steps[0]['ext']:7.4f} -> "
              f"final angle={steps[-1]['angle']:9.3f} ext={steps[-1]['ext']:7.4f}")

    w = make_world()
    w.set_spawn_state()
    hc = control.HammerControl(w, trackpad=True)
    hc.snap_cursor_to_hammer()
    n_settle = null_settle(hc, w)
    hc.snap_cursor_to_hammer(reset_state=False)
    steps = run_case(hc, w, sin_dx, (lambda i: 0.0))
    traces["sinusoid"] = dict(mouse_dx=None, mouse_dy=0.0, kind="sinusoid",
                               freq_hz=1.0, amp=0.8, steps=steps)
    print(f"[sim] {'sinusoid':12s} t0 angle={steps[0]['angle']:9.3f} ext={steps[0]['ext']:7.4f} -> "
          f"final angle={steps[-1]['angle']:9.3f} ext={steps[-1]['ext']:7.4f}")

    with open(SIM_TRACES_PATH, "w") as fh:
        json.dump(traces, fh, indent=1)
    print(f"[sim] wrote {SIM_TRACES_PATH} ({len(traces)} cases)")
    return traces


def rmse(a, b):
    n = len(a)
    return math.sqrt(sum((a[i] - b[i]) ** 2 for i in range(n)) / n)


def score(game_traces, sim_traces):
    results = {}
    for name in sim_traces:
        g = game_traces[name]["steps"]
        s = sim_traces[name]["steps"]
        n = min(len(g), len(s), N_STEPS)

        # one offset from t=0 only
        angle_off = g[0]["angle"] - s[0]["angle"]
        ext_off = g[0]["ext"] - s[0]["ext"]

        g_angle = [g[i]["angle"] for i in range(n)]
        s_angle = [s[i]["angle"] + angle_off for i in range(n)]
        g_ext = [g[i]["ext"] for i in range(n)]
        s_ext = [s[i]["ext"] + ext_off for i in range(n)]

        w = min(RMSE_WINDOW, n)
        angle_rmse_60 = rmse(g_angle[:w], s_angle[:w])
        ext_rmse_60 = rmse(g_ext[:w], s_ext[:w])
        angle_rmse_all = rmse(g_angle, s_angle)
        ext_rmse_all = rmse(g_ext, s_ext)

        if name == "null":
            passed = (angle_rmse_60 < NULL_REST_ANGLE_TOL_DEG * 5 and
                      ext_rmse_60 < NULL_REST_EXT_TOL * 5)
            # also check that neither game nor sim drifts from t0 at rest
            g_drift = max(abs(x - g_angle[0]) for x in g_angle[:w])
            s_drift = max(abs(x - s_angle[0]) for x in s_angle[:w])
            passed = passed and g_drift < NULL_REST_ANGLE_TOL_DEG and s_drift < NULL_REST_ANGLE_TOL_DEG
        else:
            passed = angle_rmse_60 < HINGE_RMSE_TOL_DEG and ext_rmse_60 < SLIDER_RMSE_TOL

        results[name] = dict(
            angle_rmse_60=angle_rmse_60, ext_rmse_60=ext_rmse_60,
            angle_rmse_all=angle_rmse_all, ext_rmse_all=ext_rmse_all,
            angle_offset=angle_off, ext_offset=ext_off,
            passed=passed,
            g_angle=g_angle, s_angle=s_angle, g_ext=g_ext, s_ext=s_ext,
        )
    return results


def plot(results):
    names = list(results.keys())
    n = len(names)
    fig, axes = plt.subplots(n, 2, figsize=(11, 3.0 * n))
    if n == 1:
        axes = [axes]
    for row, name in enumerate(names):
        r = results[name]
        t = [i / 120.0 for i in range(len(r["g_angle"]))]
        ax0, ax1 = axes[row]
        ax0.plot(t, r["g_angle"], "-", color="tab:blue", label="game")
        ax0.plot(t, r["s_angle"], "--", color="tab:orange", label="sim")
        ax0.set_title(f"{name}: hinge angle (deg)  RMSE60={r['angle_rmse_60']:.2f}")
        ax0.legend(fontsize=7)
        ax1.plot(t, r["g_ext"], "-", color="tab:blue", label="game")
        ax1.plot(t, r["s_ext"], "--", color="tab:orange", label="sim")
        ax1.set_title(f"{name}: slider translation  RMSE60={r['ext_rmse_60']:.4f}")
        ax1.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(PNG_PATH, dpi=110)
    print(f"[gate] wrote {PNG_PATH}")


def main():
    if not os.path.exists(GAME_TRACES_PATH):
        print(f"ERROR: {GAME_TRACES_PATH} not found -- run tools/capture_step_response.py first.")
        sys.exit(1)
    with open(GAME_TRACES_PATH) as f:
        game_traces = json.load(f)

    sim_traces = capture_sim_traces()
    results = score(game_traces, sim_traces)
    plot(results)

    print("\n" + "=" * 78)
    print(f"{'case':12s} {'angleRMSE60':>12s} {'extRMSE60':>10s} {'angleRMSEall':>13s} {'extRMSEall':>11s}  PASS")
    print("=" * 78)
    all_pass = True
    for name, r in results.items():
        status = "PASS" if r["passed"] else "FAIL"
        all_pass = all_pass and r["passed"]
        print(f"{name:12s} {r['angle_rmse_60']:12.3f} {r['ext_rmse_60']:10.4f} "
              f"{r['angle_rmse_all']:13.3f} {r['ext_rmse_all']:11.4f}  {status}")
    print("=" * 78)
    print("OVERALL:", "PASS" if all_pass else "FAIL")

    with open(os.path.join(os.path.dirname(__file__), "step_response_results.json"), "w") as f:
        json.dump({k: {kk: vv for kk, vv in v.items() if kk not in
                        ("g_angle", "s_angle", "g_ext", "s_ext")}
                   for k, v in results.items()}, f, indent=1)

    sys.exit(0 if all_pass else 1)


if __name__ == "__main__":
    main()
