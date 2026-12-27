# Finally Over It

*Getting Over It with Bennett Foddy*, climbed in **48.56 seconds** in the real game. A neural network and a search found the climb in a C++ copy of the game's physics.

| Climb | Time |
|---|---|
| Network and search | **48.56 s** |
| Human record, Oyama Takeshi | 58.326 s |

Both are timed by the [speedrun.com rules](https://www.speedrun.com/goiwbf?h=glitchless) for glitchless runs, from the end of the loading screen until the credits start. About 5.5 s of that is the start, when the character wakes up and can't move.

The 48.56 s climb is a replay. It moves the mouse up to 30 times a second with no limit on hand speed, and it only works from one exact start. I haven't tested how much timing error it can take. A check of all its physics steps found no clipping, but no moderator has looked at it.

The network can also play the real game live, with no plan. Its best climb that way reached height 467, just before the credits, at 59.70 s. Next I want a climb that a person could do.

## How it works

1. I rebuilt the game's physics (Box2D 2.3.0 with Unity's changes) and scripts in C++, and checked them bit for bit against the real game
2. PPO trains a network that sees 196 numbers about the bodies, the hammer's grip and the terrain nearby and returns a mouse move
3. A search uses the network to find faster climbs
4. A plugin runs the real game one physics step at a time and sets the mouse on each one. It can also show split times and race a see-through ghost

There's one gap I know of. When the contact solver drops one of two contact points, the game reads that point's force from leftover memory, which can't be predicted. The simulator uses zero, and the search avoids steps where it would matter.

## Code

| Path | Contents |
|---|---|
| `sim/`, `env/` | Simulator, and a C interface to a batch of games |
| `gpu/`, `metal/` | CUDA and Metal versions of the simulator and trainer, and the CUDA search |
| `learner/` | PPO |
| `plugin/`, `tools/` | Game plugin, and the programs that drive it |
| `tests/` | Checks against the real game |
| `third_party/box2d/` | Box2D; changes to match the game are marked `// game:` |

## Build

Needs an Apple silicon Mac with Rosetta, CMake 3.28 or later, and Ninja.

```sh
cmake -S . -B build -G Ninja
cmake --build build
ctest --test-dir build --output-on-failure

gpu/build.sh train      # CUDA trainer; needs CUDA and clang
metal/build.sh train    # Metal trainer
```

Tests that need level data or recordings are skipped, as neither is included, and a fresh clone can't reproduce the climb. The plugin needs your own copy of the game, BepInEx 5 and the .NET SDK. `tools/install-instance` builds it and installs it into a separate copy of the game.

Memory offsets are left blank in `tools/native.example.json`: copy it to `recs/native.json`, fill it in and run `python3 tools/make_native.py`. C++ code from before 26 December 2026 needs this file to build.

## Licence

[MIT](LICENSE) for this project's own code. Box2D, by Erin Catto, keeps its [zlib licence](third_party/box2d/License.txt), and the solver and collision code in `gpu/` and `metal/` is altered from it. The rewritten game scripts follow the originals, whose rights belong to their owners.

Unofficial, and not affiliated with or endorsed by Bennett Foddy.
