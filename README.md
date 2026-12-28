# Finally Over It

*Getting Over It with Bennett Foddy*, finished in **48.56 seconds** in the real game. A neural network and a search found the route in a C++ reconstruction of the game.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="images/climb-dark.svg">
  <img src="images/climb-light.svg" alt="Height against time: this project reaches the top at 48.56 s, the human record at 58.33 s">
</picture>

| Climb | Time |
|---|---|
| Network and search | **48.56 s** |
| Human record, Oyama Takeshi | 58.326 s |

Both are from the real game, timed by the [speedrun.com rules](https://www.speedrun.com/goiwbf?h=glitchless) for glitchless runs. Mine is a replay of the climb the search found.

## Why I made this

I've played GOI myself, but I was never good enough at it. I was better at coding, so I tried to train something that could climb it for me.

The idea came from [Yoshtm](https://youtube.com/@yoshtm), whose Trackmania RL videos I watched years ago. I'd been looking for a game of my own to try it on ever since.

My first attempt, last year, learned by watching the screen while the game ran in real time, which was slow. When I came back to it, I pulled the game apart and rebuilt its physics, so it could practise thousands of climbs at once. The goal was to beat the world record with inputs a human could actually do.

## How it works

1. First I rebuilt the game's physics (Box2D) and scripts in C++, and checked them bit for bit against the real game
2. PPO then plays thousands of climbs at once and spends the most time on the parts where it's slow
3. A search tries faster lines from the best climb, and keeps the ones that still reach the top
4. A plugin sends the mouse moves to the real game

You can also train it with human limits on reaction time, hand speed and how fast the hand turns around.

## The network

| Part | Details |
|---|---|
| Network | Two hidden layers of 512 ReLU units, about 396,000 weights. A second one of the same shape scores positions during training |
| Learning | PPO, discount 0.995, lambda 0.95, minibatches of 131,072 |
| Action | A mouse move (dx, dy), up to 48 units each way per physics step, held for 4 steps: 30 actions a second |
| View | 256 numbers read from the physics, no pixels |
| Body | Position, angle and speed of the pot, the hammer and the parts that join them, and what each is gripping |
| Terrain | 40 rays, 24 from the pot (12 m) and 16 from the hammer tip (4 m), each with distance and surface direction |
| Route | The way ahead at 4, 8, 16 and 32 m |

## Training

A new network learns the route up to the zero-gravity ending in under an hour on one T4:

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="images/learning-dark.svg">
  <img src="images/learning-light.svg" alt="Distance along the route against training time: the median climb goes from 6 m to the full 704 m in 33 minutes">
</picture>

Training speed with nothing else on the GPU:

| GPU | Memory | Game steps per second | Against real time |
|---|---|---|---|
| NVIDIA RTX 3050 | 8 GB | 710,000 | 5,900× |
| NVIDIA T4 (cloud) | 16 GB | 570,000 | 4,800× |
| Apple M1 Max, 32-core GPU | 32 GB shared | 94,000 | 780× |

## Build

Runs on macOS and Linux. Needs CMake 3.28 or later, Ninja, a C++20 compiler and a BLAS library. Training on an NVIDIA GPU also needs CUDA and clang.

```sh
cmake -S . -B build -G Ninja && cmake --build build
ctest --test-dir build --output-on-failure

tools/train <run dir> <minutes> <worlds> <level capture>
```

`tools/train` uses an NVIDIA GPU if there is one, then an Apple silicon GPU, then the processor. A run can move between them.

Tests that need level data or recordings are skipped, as neither is included. The plugin needs your own copy of the game, BepInEx 5 and the .NET SDK. Memory offsets are left blank in `tools/native.example.json`.

## Code

| Path | Contents |
|---|---|
| `sim/`, `env/` | Simulator and its C interface |
| `gpu/`, `metal/` | CUDA and Metal versions, and the search |
| `learner/` | PPO, and training on the processor |
| `plugin/`, `tools/` | Game plugin and the programs that drive it |
| `tests/` | Checks against the real game |

## Licence

[MIT](LICENSE) for this project's own code. Box2D, by Erin Catto, keeps its [zlib licence](third_party/box2d/License.txt), and the solver and collision code in `gpu/` and `metal/` is altered from it. The rewritten game scripts follow the originals, whose rights belong to their owners.

Unofficial, and not affiliated with or endorsed by Bennett Foddy.
