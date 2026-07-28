"""
vectorised replacement for NativeVecEnv's per-env Python glue

the old glue built a ~15-key dict and an 89-element array per world in a Python loop, ACTION_REPEAT+1 times a step: ~71% of a training step
VecGlue keeps per-env state as [N] arrays and does obs, reward, episode end and info with batch ops; physics still comes from the pool
it must match the old glue within ~1e-6 with no discrete state firing a step early or late
"""
import numpy as np
import environment as E

RAD2DEG = 180.0 / np.pi
_LM_PX = E._LM_PX          # (L,) landmark px
_LM_PY = E._LM_PY          # (L,) landmark py
_L = len(E.LANDMARKS)
# goal targets: landmark k is (px, py), and the last fallback is (last_px, COMPLETION_HEIGHT), as _goal_vector
_TGT_X = _LM_PX.astype(np.float64)
_TGT_Y = _LM_PY.astype(np.float64)
_FALLBACK_X = float(E.LANDMARKS[-1][2])
_FALLBACK_Y = float(E.COMPLETION_HEIGHT)

# coarse route potential for when no reference loads, as _route_potential's fallback but vectorised over the ~394 landmark segments
_FB_PREV_PX = np.concatenate([[float(E.CURRICULUM_SPAWNS[0][1])], _LM_PX[:-1]])
_FB_PREV_PY = np.concatenate([[float(E.CURRICULUM_SPAWNS[0][0])], _LM_PY[:-1]])
_FB_TARGET_PX = _LM_PX
_FB_TARGET_PY = _LM_PY


class VecGlue:
    """per-env episode state as arrays, with vectorised obs, reward, episode end and info"""

    def __init__(self, n, reference_path, lm_fracs_xp, lm_fp):
        self.n = n
        self.ref = reference_path
        self._lm_fracs_xp = lm_fracs_xp   # (L+1,) or None
        self._lm_fp = lm_fp               # (L+1,) or None
        z = np.zeros(n, np.float64)
        self.max_height = z.copy()
        self.max_px = z.copy()
        self.spawn_py = z.copy()
        self.episode_start = z.copy()
        self.prev_route_potential = z.copy()
        self.max_route_potential = z.copy()
        self.stall_steps = np.zeros(n, np.int64)
        self.arc_hint = np.full(n, -1, np.int64)  # -1 forces a global projection
        self.pace_t0 = z.copy()
        self.smooth_action = np.zeros((n, 2), np.float32)
        self.landmarks = np.zeros((n, _L), bool)   # per-env landmark accumulator
        self.seeded = np.zeros(n, np.int64)
        self.game_time = z.copy()
        # curriculum stage each env spawned at, 0 being the real start; reported in info
        self.stage = np.zeros(n, np.int64)
        # max_progress is set once at init and _reward never updates it, so it keeps the spawn value
        self.max_progress = z.copy()
        # cached per step for the info dict
        self._last_px = z.copy()
        self._last_py = z.copy()

    def init_episode(self, idx, phys):
        """start episodes for rows `idx` from phys[len(idx), 85]"""
        px = phys[:, 0].astype(np.float64)
        py = phys[:, 1].astype(np.float64)
        self.spawn_py[idx] = py
        self.max_height[idx] = py
        self.max_px[idx] = px
        self.max_progress[idx] = py + px * E.PX_WEIGHT
        self.episode_start[idx] = self.game_time[idx]
        self.stall_steps[idx] = 0
        self.arc_hint[idx] = -1
        self.smooth_action[idx] = 0.0
        # match _init_episode_state: no landmarks, seeded=0, pace_t0=0.0; seeding spawn-satisfied landmarks would change behaviour
        self.landmarks[idx] = False
        self.seeded[idx] = 0
        self.pace_t0[idx] = 0.0
        # route potential at spawn; hint -1 forces the global scan _init_episode_state uses
        rp = self._route_potential(px, py, self.arc_hint[idx])[0]
        self.prev_route_potential[idx] = rp
        self.max_route_potential[idx] = rp
        self._last_px[idx] = px
        self._last_py[idx] = py

    def seed_curriculum(self, idx, phys, stages):
        """
        mark landmarks the spawn already satisfies for rows `idx`, as environment.py does for curriculum spawns

        sets seeded so landmarks_earned counts only new ones and _goal_vector aims ahead of the spawn, not back down; stage 0 seeds nothing
        """
        px = phys[:, 0].astype(np.float64)
        py = phys[:, 1].astype(np.float64)
        reached = ((py[:, None] >= _LM_PY[None, :] - E.LANDMARK_HEIGHT_TOLERANCE)
                   & (px[:, None] >= _LM_PX[None, :] - E.LANDMARK_X_TOLERANCE))
        self.landmarks[idx] = reached
        self.seeded[idx] = reached.sum(axis=1)
        self.stage[idx] = np.asarray(stages, np.int64)

    # arc and potential
    def _route_potential(self, px, py, hint):
        """(potential[k], new_hint[k]) for the given rows"""
        if self.ref is not None:
            frac, kg = self.ref.arc_fraction_near_batch(px, py, hint)
            pot = np.interp(frac, self._lm_fracs_xp, self._lm_fp)
            return pot, kg, frac
        # no reference loaded: use _route_potential's coarse fallback against LANDMARKS, vectorised over the segments so a batch needs no row loop
        px = np.asarray(px, np.float64)
        py = np.asarray(py, np.float64)
        n = len(px)
        potential = np.zeros(n, np.float64)
        eps = 1e-6
        for idx in range(_L):
            prev_px, prev_py = _FB_PREV_PX[idx], _FB_PREV_PY[idx]
            target_px, target_py = _FB_TARGET_PX[idx], _FB_TARGET_PY[idx]
            k = float(idx + 1)  # 1-based, as enumerate(points, start=1) in the scalar loop

            reached = ((px >= target_px - E.LANDMARK_X_TOLERANCE)
                       & (py >= target_py - E.LANDMARK_HEIGHT_TOLERANCE))
            potential = np.where(reached, np.maximum(potential, k), potential)

            x_span = target_px - prev_px
            if abs(x_span) < eps:
                x_frac = np.ones(n)
            else:
                x_frac = (px - prev_px) / x_span

            y_span = target_py - prev_py
            if y_span <= eps:
                y_frac = np.where(py >= target_py - E.LANDMARK_HEIGHT_TOLERANCE, 1.0, 0.0)
            else:
                y_frac = (py - prev_py) / y_span

            frac = np.clip(np.minimum(x_frac, y_frac), 0.0, 1.0)
            seg_val = (k - 1.0) + frac
            potential = np.where((~reached) & (frac > 0.0), np.maximum(potential, seg_val), potential)

        return potential, hint, None

    # reward and episode over the ACTION_REPEAT loop
    def reward_tick(self, phys, active, smooth_sq):
        """
        reward for one ACTION_REPEAT sub-tick for all envs

        phys[N, 85] this sub-tick, active[N] for envs still accumulating, smooth_sq[N] = mean(smooth_action**2)
        returns reward[N], 0 when inactive; updates stall, landmark, height, route and hint state; non-finite rows get -STEP_COST
        """
        n = self.n
        px = phys[:, 0].astype(np.float64)
        py = phys[:, 1].astype(np.float64)
        finite = np.isfinite(px) & np.isfinite(py)
        r = np.zeros(n, np.float64)

        # non-finite rows get -STEP_COST with no state update, like the scalar path
        upd = active & finite
        r[active & ~finite] = -E.STEP_COST

        if upd.any():
            self.max_height[upd] = np.maximum(self.max_height[upd], py[upd])
            self.max_px[upd] = np.maximum(self.max_px[upd], px[upd])
            pot, kg, frac = self._route_potential(px[upd], py[upd], self.arc_hint[upd])
            if self.ref is not None:
                self.arc_hint[upd] = kg
            delta = np.clip(pot - self.prev_route_potential[upd],
                            -E.ROUTE_POTENTIAL_STEP_CLIP, E.ROUTE_POTENTIAL_STEP_CLIP)
            ru = E.ROUTE_POTENTIAL_SCALE * delta
            self.prev_route_potential[upd] = pot
            # stall gate
            gain = pot - self.max_route_potential[upd]
            improved = gain > E.ROUTE_PROGRESS_THRESHOLD
            mru = self.max_route_potential[upd]
            mru = np.where(improved, pot, mru)
            self.max_route_potential[upd] = mru
            ss = self.stall_steps[upd]
            ss = np.where(improved, 0, ss + 1)
            self.stall_steps[upd] = ss
            # landmarks
            reached = ((py[upd][:, None] >= _LM_PY[None, :] - E.LANDMARK_HEIGHT_TOLERANCE)
                       & (px[upd][:, None] >= _LM_PX[None, :] - E.LANDMARK_X_TOLERANCE))
            self.landmarks[upd] |= reached
            # pace bonus
            if frac is not None and E.PACE_BONUS_SCALE > 0.0:
                elapsed = self.game_time[upd] - self.episode_start[upd]
                # pace_fraction is np.interp, so it vectorises directly
                expert = np.interp(self.pace_t0[upd] + elapsed,
                                   self.ref._ref_t, self.ref._ref_frac,
                                   left=0.0, right=1.0)
                lead = np.clip(frac - expert, 0.0, E.PACE_BONUS_LEAD_CLIP)
                ru = ru + E.PACE_BONUS_SCALE * lead
            ru = ru - E.STEP_COST
            r[upd] = ru
            self._last_px[upd] = px[upd]
            self._last_py[upd] = py[upd]
        # the action cost applies to every active env each tick
        r[active] -= E.ACTION_COST * smooth_sq[active]
        return r

    def episode_end(self, phys):
        """(term[N], trunc[N]) from the vec env's truncation rules"""
        py = phys[:, 1].astype(np.float64)
        elapsed = self.game_time - self.episode_start
        climbed = np.maximum(0.0, self.max_height - self.spawn_py)
        timeout = E.EPISODE_BASE_S + climbed * E.EPISODE_PER_UNIT
        stall_cap = E.STALL_BASE + (climbed * E.STALL_PER_UNIT).astype(np.int64)
        term = np.zeros(self.n, bool)  # the done trigger isn't modelled on this build
        trunc = ((elapsed > timeout) | (self.stall_steps > stall_cap)
                 | (py < self.spawn_py - E.FALL_TRUNCATE_MARGIN))
        return term, trunc

    # obs
    def obs_batch(self, phys):
        """phys[N, 85] to obs[N, 89], matching env._obs"""
        n = self.n
        out = np.empty((n, 89), np.float32)
        px = phys[:, 0]; py = phys[:, 1]
        # body 0..12: px, py, vx, vy, sin, cos, angvel, ext, extvel, tipx, tipy, touch, ground
        # the scalar path goes through degrees and back, so do the same to stay bit-close
        ang = np.degrees(np.arctan2(phys[:, 4], phys[:, 5]))
        rad = np.deg2rad(ang)
        out[:, 0] = px
        out[:, 1] = py
        out[:, 2] = phys[:, 2]
        out[:, 3] = phys[:, 3]
        out[:, 4] = np.sin(rad)
        out[:, 5] = np.cos(rad)
        out[:, 6] = phys[:, 6]
        out[:, 7] = phys[:, 7]
        out[:, 8] = phys[:, 8]
        out[:, 9] = phys[:, 9]
        out[:, 10] = phys[:, 10]
        out[:, 11] = (phys[:, 11] > 0.5).astype(np.float32)
        out[:, 12] = (phys[:, 12] > 0.5).astype(np.float32)
        # goal vector, 13..16
        gx, gy, gd, gf = self._goal_vector(px.astype(np.float64), py.astype(np.float64))
        out[:, 13] = gx; out[:, 14] = gy; out[:, 15] = gd; out[:, 16] = gf
        # terrain 17..48, normals 49..80, tip 81..88
        out[:, 17:49] = phys[:, 13:45]
        out[:, 49:81] = phys[:, 45:77]
        out[:, 81:89] = phys[:, 77:85]
        return out

    def _goal_vector(self, px, py):
        """batched _goal_vector: aim at each env's first unreached landmark"""
        n = self.n
        not_reached = ~self.landmarks                 # (N, L)
        any_left = not_reached.any(axis=1)
        first = np.argmax(not_reached, axis=1)  # first True per row, 0 if none
        tx = np.where(any_left, _TGT_X[first], _FALLBACK_X)
        ty = np.where(any_left, _TGT_Y[first], _FALLBACK_Y)
        dx = tx - px; dy = ty - py
        dist = np.hypot(dx, dy)
        safe = dist > 1e-6
        dxn = np.where(safe, dx / np.where(safe, dist, 1.0), dx)
        dyn = np.where(safe, dy / np.where(safe, dist, 1.0), dy)
        gx = np.clip(dxn, -1.0, 1.0)
        gy = np.clip(dyn, -1.0, 1.0)
        gd = np.clip(dist / E.GOAL_DISTANCE_SCALE, 0.0, 1.0)
        gf = self.landmarks.sum(axis=1) / _L
        return gx, gy, gd, gf

    # info
    def info_dicts(self, phys, term, trunc):
        px = phys[:, 0].astype(np.float64)
        py = phys[:, 1].astype(np.float64)
        lm_count = self.landmarks.sum(axis=1)
        infos = []
        for i in range(self.n):
            infos.append({
                "height": float(py[i]),
                "max_height": float(self.max_height[i]),
                "max_px": float(self.max_px[i]),
                "progress": float(py[i] + px[i] * E.PX_WEIGHT),
                "max_progress": float(self.max_progress[i]),
                "route_potential": float(self.prev_route_potential[i]),
                "max_route_potential": float(self.max_route_potential[i]),
                "landmark_count": int(lm_count[i]),
                "height_gained": float(self.max_height[i] - self.spawn_py[i]),
                "landmarks_earned": int(lm_count[i] - self.seeded[i]),
                "curriculum_stage": int(self.stage[i]),
                "game_time": float(self.game_time[i]),
                "completed": False,
            })
        return infos
