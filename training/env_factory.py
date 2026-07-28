"""env and vec-env construction: game socket, in-process sim and native Box2D"""
from pathlib import Path

from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import SubprocVecEnv, VecFrameStack, VecNormalize

from environment import GettingOverItEnv, _int_env


def make_env(port):
    def _init():
        return Monitor(
            GettingOverItEnv(port=port),
            info_keywords=(
                "height",
                "max_height",
                "max_px",
                "max_progress",
                "route_potential",
                "max_route_potential",
                "landmark_count",
                "height_gained",
                "landmarks_earned",
                "curriculum_stage",
                "game_time",
                "completed",
            ),
        )
    return _init


# past observations the policy sees at once; one frame cannot show motion, so rising, falling and slipping back look the same
FRAME_STACK = _int_env("GOI_FRAME_STACK", 4)


def make_sim_env():
    """GettingOverItEnv on the in-process Box2D SimBackend (sim/backend.py) instead of a game socket, with the same reward, obs and curriculum; used by `train.py --sim` for the lower-mountain run (validated below py=300)"""
    def _init():
        from sim.backend import SimBackend
        return GettingOverItEnv(backend=SimBackend())
    return _init


def build_sim_vec_env(n_envs, vecnorm_path=None):
    # SubprocVecEnv so each sim env steps its own Box2D world in parallel; DummyVecEnv ran them in one process at about 400 fps total
    # make_sim_env's _init imports sim.backend lazily and captures no args, so cloudpickle can ship it and the unpicklable world is built in the child; workers inherit GOI_MAX_CURRICULUM_STAGE and other env vars
    from stable_baselines3.common.vec_env import DummyVecEnv
    if n_envs == 1:
        # one env gains nothing from a subprocess and pays a pickle and IPC hop, so keep it in-process
        env = DummyVecEnv([make_sim_env()])
    else:
        env = SubprocVecEnv([make_sim_env() for _ in range(n_envs)])
    if vecnorm_path and Path(vecnorm_path).exists():
        vec_env = VecNormalize.load(str(vecnorm_path), env)
        vec_env.training = True
        vec_env.norm_reward = False
        print(f"Loaded VecNormalize stats from {vecnorm_path}")
        return _stack(vec_env)
    return _stack(VecNormalize(env, norm_obs=True, norm_reward=False,
                               clip_obs=10.0, gamma=0.99))


def build_native_vec_env(n_envs, vecnorm_path=None):
    """NativeVecEnv: one in-process WorldPool stepping n_envs worlds on a C++ thread pool, a drop-in for SubprocVecEnv with the same env, reward and obs and physics bit-identical to the oracle; shares the VecNormalize, frame-stack and progress-graph pipeline"""
    import sys as _sys
    _sys.path.insert(0, str(Path(__file__).parent.parent / "sim_native"))
    from native_vec_env import NativeVecEnv
    env = NativeVecEnv(n_envs)
    if vecnorm_path and Path(vecnorm_path).exists():
        vec_env = VecNormalize.load(str(vecnorm_path), env)
        vec_env.training = True
        vec_env.norm_reward = False
        print(f"Loaded VecNormalize stats from {vecnorm_path}")
        return _stack(vec_env)
    return _stack(VecNormalize(env, norm_obs=True, norm_reward=False,
                               clip_obs=10.0, gamma=0.99))


def build_vec_env(ports, vecnorm_path=None):
    env = SubprocVecEnv([make_env(p) for p in ports])
    if vecnorm_path:
        path = Path(vecnorm_path)
        if path.exists():
            vec_env = VecNormalize.load(str(path), env)
            vec_env.training = True
            vec_env.norm_reward = False
            print(f"Loaded VecNormalize stats from {path}")
            return _stack(vec_env)
        print(f"[warn] VecNormalize stats not found: {path}; starting fresh stats")

    return _stack(VecNormalize(
        env,
        norm_obs=True,
        norm_reward=False,
        clip_obs=10.0,
        gamma=0.99,
    ))


def _stack(vec_env):
    """stack frames outside VecNormalize, so every frame is scaled by the same stats; stacking first would fit one set of stats across the concatenated frames"""
    if FRAME_STACK <= 1:
        return vec_env
    print(f"Stacking {FRAME_STACK} frames for motion perception")
    return VecFrameStack(vec_env, n_stack=FRAME_STACK)
