# Finally Over It

*Getting Over It with Bennett Foddy*, climbed in **48.65 seconds** in the real game. A neural network and a search found the climb in a C++ copy of the game's physics.

| Climb | Time |
|---|---|
| Network and search | **48.65 s** |
| Human record, Oyama Takeshi | 58.326 s |

Both are timed by the [speedrun.com rules](https://www.speedrun.com/goiwbf?h=glitchless) for glitchless runs, from the end of the loading screen until the credits start. About 5.5 s of that is the start, when the character wakes up and can't move.

The 48.65 s climb is a replay. It moves the mouse up to 30 times a second with no limit on hand speed, and it only works from one exact start. I haven't tested how much timing error it can take. A check of all 5,180 physics steps found no clipping, but no moderator has looked at it.

The network can also play the real game live, with no plan. Its best climb that way reached height 467, just before the credits, at 59.70 s. Next I want a climb that a person could do.

## How it works

1. I rebuilt the game's physics (Box2D 2.3.0 with Unity's changes) and scripts in C++, and checked them bit for bit against the real game
2. PPO trains a network that sees 196 numbers about the bodies, the hammer's grip and the terrain nearby and returns a mouse move
3. A search uses the network to find faster climbs
4. A plugin runs the real game one physics step at a time and sets the mouse on each one

There's one gap I know of. When the contact solver drops one of two contact points, the game reads that point's force from leftover memory, which can't be predicted. The simulator uses zero, and the search avoids steps where it would matter.

## Code

| Path | Contents |
|---|---|
| `sim/` | Simulator, header-only |
| `env/` | C interface that steps a batch of games on several threads |
| `gpu/` | The same simulator packed for GPUs, with the CUDA trainer, climb search and route explorer |
| `metal/` | Metal version of the GPU simulator and trainer, translated from `gpu/` |
| `learner/` | PPO on the CPU, and the training loop shared by the GPU trainers |
| `plugin/` | BepInEx plugin for the real game |
| `tools/` | Client, state recorder and installer for the plugin; live player, split times and clip check |
| `tests/` | Checks run by CTest |
| `third_party/box2d/` | Box2D 2.3.0; files changed to match the game are marked `// game:`, other changes `// goi:` |

The level, the animation curves, the recordings and the climb itself aren't included, and neither are the tools that convert them. Training, search and playback need them, so a fresh clone builds but can't reproduce the 48.65 s climb. The code does hold some of the game's constants, such as the positions of the gravity wells and teleporters.

## Build

Needs an Apple silicon Mac with Rosetta, CMake 3.28 or later, and Ninja.

```sh
cmake -S . -B build -G Ninja
cmake --build build
ctest --test-dir build --output-on-failure
```

Everything builds with `-ffp-contract=off -fno-fast-math`, because the game rounds each float operation separately.

| Test | What it checks |
|---|---|
| `sincosf_exhaustive` | the same bits as the game's x86_64 `__sincosf_stret` for all 2^32 float inputs |
| `atan2f_sampled` | the same bits as the x86_64 `atan2f` on sampled inputs |
| `no_fma` | the physics binary contains no fused multiply-add instruction |
| `step_gate` | single physics steps against the game's own `b2World::Step` |
| `frame_gate`, `frame_gate_snap`, `frame_gate_climb` | whole recorded game frames, including script callbacks |
| `player_control_gate`, `curve_gate`, `transform_gate`, `hub_pose_gate` | one part of the game each, against recorded values |
| `level_start_gate`, `ending_gate`, `env_gate` | the level start, the ending and the batch interface |
| `frame_world_gate_0` to `_13` | the GPU simulator, built for the CPU, against stock Box2D frame by frame |
| `ppo_gate` | the learner |

Tests that compare against the game need recordings of it. Those aren't included, so the tests are skipped without them.

The GPU programs build separately:

```sh
gpu/build.sh train      # or policy, search, explore, train_gate; needs CUDA and clang
metal/build.sh train    # or policy, frame_gate; needs macOS
```

`CUDA_HOME`, `ARCH` and `BLAS` set the CUDA folder, the GPU generation and the BLAS library.

## Plugin

Needs your own copy of the game, BepInEx 5 and the .NET SDK. `tools/install-instance` builds the plugin and installs it into a separate copy of the game under `~/goi_instances`. It does nothing until its config file sets a port.

It can show split times and race a see-through ghost of an earlier climb. Keys 1 to 4 choose the view: you, the ghost, the leader or both. The ghosts and split positions aren't included.

## Licence

[MIT](LICENSE) for this project's own code. Box2D, by Erin Catto, keeps its [zlib licence](third_party/box2d/License.txt), and the solver and collision code in `gpu/` and `metal/` is altered from it. The rewritten game scripts follow the originals and hold constants from them, and the rights in the originals belong to their owners. No game files are included.

Unofficial, and not affiliated with or endorsed by Bennett Foddy.
