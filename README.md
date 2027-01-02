# Finally Over It: an AI that beats Getting Over It

A reinforcement learning (RL) AI bot for *Getting Over It with Bennett Foddy*. It finished the real game in **49.76 seconds**, 8.56 seconds faster than the human world record, with a mouse hand that can't move faster than a person's. A neural network trained with PPO and a search found the climb in a C++ reconstruction of the game's physics.

This project is still in its early stages. I'm training on one modest GPU, so only the network's best climbs beat the world record. Most are still a little behind, but it's certainly catching up.

https://github.com/user-attachments/assets/b902bde0-ef37-4992-b92a-4a47532e4b4e

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="images/climb-dark.svg">
  <img src="images/climb-light.svg" alt="Height against time in Getting Over It: the AI reaches the top at 49.76 s, the human world record at 58.33 s">
</picture>

| Climb | Time |
|---|---|
| Network and search | **49.762 s** |
| Network alone | 57.105 s |
| Human world record, Oyama Takeshi | 58.326 s |

All three are from the real game, timed by the [speedrun.com rules](https://www.speedrun.com/goiwbf?h=glitchless). Both of the AI's climbs were found in the simulator and replayed in the real game. By itself, the network typically takes about 58.8 s, and about 99% of its climbs reach the top. Both climbs keep to the same [human limits](#human-limits), with no reaction delay yet.

## Why I made this

I've played GOI myself, but I was never good enough at it. I was better at coding, so I tried to train something that could climb it for me.

The idea came from [Yoshtm](https://youtube.com/@yoshtm), whose Trackmania RL videos I watched years ago. I'd been looking for a game of my own to try it on ever since.

My first attempt, last year, learned by watching the screen while the game ran in real time, which was slow. When I came back to it, I pulled the game apart and rebuilt its physics, so it could practise thousands of climbs at once. The goal was to beat the world record with inputs a human could actually do.

## How the AI works

1. First I rebuilt the game's physics (Box2D) and scripts in C++, and checked them bit for bit against the real game
2. PPO then plays thousands of climbs at once, moving the mouse through a hand with [human limits](#human-limits)
3. It practises from places all along the route, taken from five of the top 10 speedruns, and is paid for getting up faster than they did
4. A search tries variations on the network's best climb, suggested by the network, and keeps the faster ones that still reach the top
5. A plugin sends the mouse moves to the real game

## The neural network

| Part | Details |
|---|---|
| Network | Two hidden layers of 512 ReLU units, about 519,000 weights. A second one of the same shape scores positions during training |
| Learning | PPO, with a learning rate that adjusts itself |
| Action | A mouse move (dx, dy), up to 33 units (0.7 m/s of hand), on every physics step: 120 actions a second |
| View | 496 numbers read from the physics, no pixels |
| Body | Position, angle and speed of the pot, the hammer and the parts that join them, and what each is gripping |
| Terrain | 120 rays, each with distance and surface direction. From the pot, 48 reach 40 m and 24 reach 12 m; from the hammer tip, 32 reach 12 m and 16 reach 4 m |
| Hand and route | The hand's speed and last change of speed, the way ahead up to 32 m, and where the pot and the hammer tip are in the level |

## Human limits

The network or the search says where it wants the hand to go, and a model of a hand follows as fast as these limits allow. They come from traced top 10 speedruns and the [mouse movement of 74 Counter-Strike 2 professionals](https://www.kaggle.com/datasets/zhangx1ang/cs2-s-tier-demos-member-a).

| Limit | Value | Highest in this climb | Based on |
|---|---|---|---|
| Hand speed | 0.7 m/s | 0.70 | Fast enough for the top 10's quickest swings. Professionals reach 1.80 |
| Acceleration | 27 m/s² | 27.2 | Quickest professional |
| Sideways acceleration | 11.5 m/s² | 11.9 | Quickest professional |
| Change of acceleration | 700 m/s³ | 1,920 | Turns about as quick as the quickest professional's |
| Finest move | 0.018 mm | Smallest step, so no highest | [Published range](https://doi.org/10.1007/978-3-642-23771-3_10) |
| Reaction delay | None | None | People take [about 90 ms](https://doi.org/10.1523/JNEUROSCI.3112-18.2019) |

Values are for an 800 DPI mouse, and rounding puts both accelerations slightly over. The change of acceleration is well over in about 5% of steps, because the speed and sideways limits act after it. No limit yet covers how often the hand can make its quickest moves, so this climb has 35 hammer swings shorter than 150 ms, against 14 in the traced world record. The network also reads the game's internal state, where a person only sees the screen. The [usage guide](USAGE.md#the-human-limits) has more detail.

## Training

The network started from random weights and played 10.7 billion actions, which took 15 hours on an RTX 3050:

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="images/training-dark.svg">
  <img src="images/training-light.svg" alt="Getting Over It climb time against billions of PPO actions: both lines flatten after about 8 billion, with the median climb at 58.8 s and the fastest at 57.4 s, under the human record of 58.33 s">
</picture>

The times are from the climbs it trained on, smoothed and joined over restarts. They have hardly improved since about 8 billion actions.

- A third of climbs start at the bottom, the rest along five traced top 10 speedruns
- It's paid for progress, for beating the human runs' pace and for finishing, and loses reward for time and falls
- The hand limits were looser until 3.25 billion actions, and it made 60 actions a second until 4.3 billion

The [usage guide](USAGE.md#the-settings-i-used) has every setting.

Search finds faster climbs than the network plays by itself. Starting from the network's best climb, it took 7.3 seconds off in just over seven hours:

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="images/search-dark.svg">
  <img src="images/search-light.svg" alt="Best Getting Over It climb against hours of search: it falls from 57.10 s, the network alone, to 49.76 s after just over seven hours, against the human record of 58.33 s">
</picture>

- Beam search goes up the climb once, keeping the climbs that are furthest ahead
- The route explorer keeps the fastest way it has found to each place in the level, and tries new moves from there

Training speed at 30 actions a second, with no other heavy work running:

| Machine | Memory | Game steps per second | Against real time |
|---|---|---|---|
| NVIDIA RTX 3050 | 8 GB | 824,000 | 6,870× |
| NVIDIA T4 (cloud) | 16 GB | 677,000 | 5,640× |
| Apple M1 Max, 32-core GPU | 32 GB shared | 368,000 | 3,070× |
| NVIDIA GTX 1650 | 4 GB | 238,000 | 1,980× |
| Apple M1 Max, processor only (10 cores) | 32 GB shared | 187,000 | 1,560× |

The [usage guide](USAGE.md#2-train) has slower machines.

## Build

> [!IMPORTANT]
> Training needs data from your own copy of the game, version 1.5861 for macOS, Windows or Linux. `tools/extract` finds it in your Steam libraries and reads it from the game's files; for a copy anywhere else, give it the game's folder.
>
> Recording the game's memory for the tests also needs its offsets, which aren't included, so you need to find them yourself. `tools/native.example.json` lists the ones to fill in. Training and playing don't need them.

Runs on macOS and Linux. Needs CMake 3.28 or later, Ninja, a C++20 compiler and a BLAS library, and [uv](https://docs.astral.sh/uv/) for `tools/extract`. Training on an NVIDIA GPU also needs CUDA and clang.

```sh
cmake -S . -B build -G Ninja && cmake --build build
ctest --test-dir build --output-on-failure

tools/extract [<game folder>]
HAND=recs/hub/hub.bin build/frame_world_gate recs/scene.bin recs/curves.bin 0 recs/start.bin
tools/train <run dir> <minutes> <worlds> recs/start.bin
```

The `frame_world_gate` line writes the start of the climb, which training begins from. `tools/train` uses an NVIDIA GPU if there is one, then an Apple silicon GPU, then the processor. A run can move between them.

Tests that need recordings of the game are skipped, as they aren't included. The plugin needs your own copy of the game, BepInEx 5 and the .NET SDK.

The [usage guide](USAGE.md) covers the rest: training settings, scoring a network, searching, playing in the real game and making videos.

## Code

| Path | Contents |
|---|---|
| `sim/`, `env/` | Simulator and its C interface |
| `backends/` | Shared fast simulator, the CUDA, Metal and processor versions, and the search |
| `learner/` | PPO and the trainer |
| `plugin/`, `tools/` | Game plugin and the programs that drive it |
| `tests/` | Checks against the real game |

## Licence

[MIT](LICENSE) for this project's own code. Box2D, by Erin Catto, keeps its [zlib licence](third_party/box2d/License.txt), and the solver and collision code in `backends/` is altered from it. The rewritten game scripts follow the originals, whose rights belong to their owners.

Unofficial, and not affiliated with or endorsed by Bennett Foddy.
