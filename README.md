# Finally Over It: an AI that beats Getting Over It

A reinforcement learning (RL) AI bot for *Getting Over It with Bennett Foddy*. It finished the real game in **57.65 seconds**, 0.68 seconds faster than the human world record, with a mouse hand that can't move faster than a person's. A neural network trained with PPO found the climb in a C++ reconstruction of the game's physics.

https://github.com/user-attachments/assets/ae010dea-b473-4577-b9e0-bea82f3ec007

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="images/climb-dark.svg">
  <img src="images/climb-light.svg" alt="Height against time in Getting Over It: the AI reaches the top at 57.65 s, the human world record at 58.33 s">
</picture>

| Climb | Time |
|---|---|
| Network, with human limits | **57.647 s** |
| Human world record, Oyama Takeshi | 58.326 s |

Both are from the real game, timed by the [speedrun.com rules](https://www.speedrun.com/goiwbf?h=glitchless) for glitchless runs.

57.647 s is the network's fastest climb from training, found in the simulator and then replayed in the real game, where every physics step matched. Most of its climbs are slower than the record. In a test of 512 simulated climbs it reached the top in 98.6% of them, with a median of about 59.9 s.

Every climb here is made inside the [human limits](#human-limits). They cover how the hand moves, but don't include a reaction delay yet.

## Why I made this

I've played GOI myself, but I was never good enough at it. I was better at coding, so I tried to train something that could climb it for me.

The idea came from [Yoshtm](https://youtube.com/@yoshtm), whose Trackmania RL videos I watched years ago. I'd been looking for a game of my own to try it on ever since.

My first attempt, last year, learned by watching the screen while the game ran in real time, which was slow. When I came back to it, I pulled the game apart and rebuilt its physics, so it could practise thousands of climbs at once. The goal was to beat the world record with inputs a human could actually do.

## How the AI works

1. First I rebuilt the game's physics (Box2D) and scripts in C++, and checked them bit for bit against the real game
2. PPO then plays thousands of climbs at once, moving the mouse through a hand with [human limits](#human-limits)
3. It practises from places all along the route, taken from five of the top 10 speedruns, and is paid for getting up faster than they did
4. A plugin sends the mouse moves to the real game

## The neural network

| Part | Details |
|---|---|
| Network | Two hidden layers of 512 ReLU units, about 519,000 weights. A second one of the same shape scores positions during training |
| Learning | PPO, discount 0.99875 an action, lambda 0.9875, minibatches of 65,536. The learning rate starts at 0.0002 and adjusts itself |
| Action | A mouse move (dx, dy), up to 33 units (0.7 m/s of hand), on every physics step: 120 actions a second |
| View | 496 numbers read from the physics, no pixels |
| Body | Position, angle and speed of the pot, the hammer and the parts that join them, and what each is gripping |
| Terrain | 120 rays, each with distance and surface direction. From the pot, 48 reach 40 m and 24 reach 12 m; from the hammer tip, 32 reach 12 m and 16 reach 4 m |
| Hand | Its speed and last change of speed, so the network knows what its limits allow next |
| Route | The way ahead at 4, 8, 16 and 32 m |
| Place | Where the pot and the hammer tip are in the level, encoded as waves 2 to 64 m long |

## Human limits

The network doesn't move the mouse directly. It says where it wants the hand to go, and a model of a hand follows as fast as these limits allow.

Most of the limits come from two sources:

- The hammer's movement in top 10 speedruns, traced from their videos
- The mouse movement of 74 Counter-Strike 2 professionals in [match recordings](https://www.kaggle.com/datasets/zhangx1ang/cs2-s-tier-demos-member-a), using the quickest of the 74 for each limit

| Limit | Value | Based on |
|---|---|---|
| Hand speed | 0.7 m/s | The game and the speedruns: the hammer's head reaches 38 to 43 m/s in the traced runs' fastest 1% of moments, close to the most the game allows, and a faster hand swings it no more often. The quickest professional's hand reaches 1.80 m/s |
| Acceleration | 27 m/s² | The highest professional's hardest 1% of moments |
| Sideways acceleration | 11.5 m/s² | The highest professional's hardest 0.1% of moments. It limits tight circles and corners |
| Change of acceleration | 700 m/s³ | Set so that no turn is slower than the quickest professional's. Turning the hand round takes 38 ms for a 3 mm stroke and 75 ms for a 25 mm one, where the quickest professional takes 47 and 78 |
| Finest move | 0.018 mm | [Published range](https://doi.org/10.1007/978-3-642-23771-3_10) of 0.018 to 0.036 mm |
| Reaction delay | None | People start to correct a movement [after about 90 ms](https://doi.org/10.1523/JNEUROSCI.3112-18.2019) and reach full force by [about 150 ms](https://arxiv.org/abs/2104.06275). The trainer can add a delay, but this network was trained without one |

The hand in the 57.65 s climb, measured from its mouse moves:

| | Half the time under | 99% under | Highest |
|---|---|---|---|
| Speed | 0.59 m/s | 0.70 m/s | 0.70 m/s |
| Acceleration | 6.7 m/s² | 18.7 m/s² | 27.1 m/s² |
| Sideways acceleration | 4.9 m/s² | 11.7 m/s² | 11.8 m/s² |

The highest accelerations are slightly over the limits because each move is rounded to the finest one.

Distances are for an 800 DPI mouse with the game's sensitivity at its highest. A video shows the hammer and not the mouse, so the speedruns can't give the hand's own figures. They do check the limits: a hand inside them can follow four of the traced runs to the top in the simulator, the record included.

Hand error, tiredness, pad size and lifting the mouse are not limited. The network also reads the game's internal state, where a person only sees the screen.

## Training

The network started from random weights and played 5 billion actions, which took 7.7 hours on an RTX 3050:

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="images/training-dark.svg">
  <img src="images/training-light.svg" alt="Getting Over It climb time against billions of PPO actions: the median falls from 79 s to 59.9 s, and the fastest of each test from 71 s to 58.0 s, just under the human record of 58.33 s">
</picture>

Each point is a test of 512 simulated climbs, with the opening of the game added to their times. The graph starts at 0.5 billion actions, the first test where over half the climbs finished.

- A third of the climbs begin at the bottom. The rest begin at places along five of the top 10 speedruns, the record included, which I traced from their videos. Most of these get small errors in the moves just before, so that no two are the same
- The network is paid for new ground, for time saved on the human runs and for reaching the top. It loses a little for every second, and more for a fall
- It's also paid for holding the hammer and pot as the human runs did. That pay stops on each part of the route once the network is as quick there
- It learns to finish first, and then time gets more expensive. The trainer does this by itself, tests the network every 250 million actions and keeps the best one
- Until 3.25 billion actions the hand had looser limits: up to 1.0 m/s, and twice the other values. After that it had the limits above
- It made 60 actions a second until 4.3 billion, then 120

The [usage guide](USAGE.md#the-settings-i-used) has every setting.

Training speed at 30 actions a second, with no other heavy work running:

| Machine | Memory | Game steps per second | Against real time |
|---|---|---|---|
| NVIDIA RTX 3050 | 8 GB | 824,000 | 6,870× |
| NVIDIA T4 (cloud) | 16 GB | 677,000 | 5,640× |
| Apple M1 Max, 32-core GPU | 32 GB shared | 368,000 | 3,070× |
| NVIDIA GTX 1650 | 4 GB | 238,000 | 1,980× |
| Apple M1 Max, processor only (10 cores) | 32 GB shared | 187,000 | 1,560× |
| AMD EPYC 9654P, 6 cores | 32 GB | 127,000 | 1,060× |
| Intel i5-9500, 6 cores | 64 GB | 50,400 | 420× |
| Arm Neoverse-N1, 4 cores (cloud) | 24 GB | 33,000 | 275× |
| Intel Xeon 2.2 GHz, 2 cores (cloud) | 30 GB | 18,700 | 156× |
| Intel Xeon 2.2 GHz, 1 core (cloud) | 12 GB | 8,700 | 73× |

## Build

> [!IMPORTANT]
> Training needs data from your own copy of the game, version 1.5861 for macOS. `tools/extract` reads it from the game's files. It looks in Steam's usual folder on a Mac; anywhere else, give it the game's folder.
>
> Playing in the real game also needs the game's memory offsets, which aren't included, so you need to find them yourself. `tools/native.example.json` lists the ones to fill in.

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
