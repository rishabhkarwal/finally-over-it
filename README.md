# Finally Over It

*Getting Over It with Bennett Foddy*, climbed in **49.97 seconds** in the real game. A neural network and a search found the climb in a C++ copy of the game's physics.

| Climb | Time |
|---|---|
| Network and search | **49.97 s** |
| Human record, Oyama Takeshi | 52.23 s |
| Network playing live | 52.80 s |

All three are from the real game, and stop when the pot passes height 467, just before the credits. I timed the record to the same point. On the leaderboard's own clock it's 58.326 s.

The 49.97 s climb is a replay. It moves the mouse up to 30 times a second with no limit on hand speed, and it only works from one exact start. I haven't tested how much timing error it can take. A check of all 6,020 physics steps found no clipping, but no moderator has looked at it.

Next I want a climb that a person could do.

## How it works

1. I rebuilt the game's physics (Box2D 2.3.0 with Unity's changes) and scripts in C++, and checked them bit for bit against the real game
2. PPO trains a network that sees 106 numbers about the bodies and the terrain nearby and returns a mouse move
3. A search uses the network to find faster climbs
4. A plugin runs the real game one physics step at a time and sets the mouse on each one

There's one gap I know of. When the contact solver drops one of two contact points, the game reads that point's force from leftover memory, which can't be predicted. The simulator uses zero, and the search avoids steps where it would matter.

## Code

| Path | Contents |
|---|---|
| `sim/` | Simulator, header-only |
| `env/` | C interface that steps a batch of games on several threads |
| `learner/` | PPO on the CPU |
| `plugin/` | BepInEx plugin for the real game |
| `tools/` | Client, state recorder and installer for the plugin |
| `tests/` | Checks run by CTest |
| `third_party/box2d/` | Box2D 2.3.0; each change to match the game is marked `// game:` |

The GPU simulator, the GPU trainer and the search aren't here yet, so this can't reproduce the 49.97 s climb by itself.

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
| `ppo_gate` | the learner |

Tests that compare against the game need recordings of it. Those aren't included, so the tests are skipped without them.

## Plugin

Needs your own copy of the game, BepInEx 5 and the .NET SDK. `tools/install-instance` builds the plugin and installs it into a separate copy of the game under `~/goi_instances`. It does nothing until its config file sets a port.

No game files are included. Unofficial, and not affiliated with or endorsed by Bennett Foddy.
