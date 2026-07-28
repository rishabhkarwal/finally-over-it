"""time each landmark reset with the deployed training .so and print any over 20 ms, worst first"""
import os, sys, time
sys.path.insert(0, os.path.expanduser("~") + "/Projects/goi/sim_native")
sys.path.insert(0, os.path.expanduser("~") + "/Projects/goi")
os.environ.setdefault("GOI_MAX_CURRICULUM_STAGE", "0")
import numpy as np
import goi_native as g
assert "cpython-312" in g.__file__, g.__file__
import native_vec_env as NVE

SPEC = os.path.expanduser("~") + "/Projects/goi/sim_native/world_spec.json"
N = 8
pool = g.WorldPool(SPEC, N, 1)
pool.reset_place(np.full(N, NVE.START_PX, np.float32), np.full(N, NVE.START_PY, np.float32))

times = []
for st in range(1, NVE._N_LM + 1):
    spx, spy = NVE._stage_spawn(st)
    env = (st - 1) % N
    lm = st - 1
    t0 = time.perf_counter()
    pool.reset_place_one(env, spx, spy)
    dt = time.perf_counter() - t0
    times.append((dt, lm, spx, spy))

times.sort(reverse=True)
print("worst 20 resets (sec, landmark, spawn):")
for dt, lm, x, y in times[:20]:
    flag = "  <<< PATHOLOGICAL" if dt > 0.1 else ""
    print(f"  {dt*1000:8.2f} ms  lm={lm:3d}  spawn=({x:8.2f},{y:8.2f}){flag}")
med = np.median([t[0] for t in times]) * 1000
print(f"\nmedian reset: {med:.3f} ms   max: {times[0][0]*1000:.1f} ms")
n_slow = sum(1 for t in times if t[0] > 0.1)
print(f"resets > 100ms (pathological): {n_slow}")
