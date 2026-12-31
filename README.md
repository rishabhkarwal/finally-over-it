# Finally Over It: an AI that beats Getting Over It

A reinforcement learning (RL) AI bot for *Getting Over It with Bennett Foddy*. It finished the real game in **47.33 seconds**, 11 seconds faster than the human world record. A neural network trained with PPO and a search found the climb in a C++ reconstruction of the game's physics.

https://github.com/user-attachments/assets/ae010dea-b473-4577-b9e0-bea82f3ec007

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="images/climb-dark.svg">
  <img src="images/climb-light.svg" alt="Height against time in Getting Over It: the AI reaches the top at 47.33 s, the human world record at 58.33 s">
</picture>

| Climb | Time |
|---|---|
| Network and search | **47.328 s** |
| Network alone | 54.229 s |
| Human world record, Oyama Takeshi | 58.326 s |

All three are from the real game, timed by the [speedrun.com rules](https://www.speedrun.com/goiwbf?h=glitchless) for glitchless runs. The current network reaches the top in 99.1% of 8,192 climbs, with a median of 54.850 s.

It also found a faster route, but I'm not counting it because I don't think it's humanly possible.

## Why I made this

I've played GOI myself, but I was never good enough at it. I was better at coding, so I tried to train something that could climb it for me.

The idea came from [Yoshtm](https://youtube.com/@yoshtm), whose Trackmania RL videos I watched years ago. I'd been looking for a game of my own to try it on ever since.

My first attempt, last year, learned by watching the screen while the game ran in real time, which was slow. When I came back to it, I pulled the game apart and rebuilt its physics, so it could practise thousands of climbs at once. The goal was to beat the world record with inputs a human could actually do.

## How the AI works

1. First I rebuilt the game's physics (Box2D) and scripts in C++, and checked them bit for bit against the real game
2. PPO then plays thousands of climbs at once and spends the most time on the parts where it's slow
3. A search tries variations on the best climb, suggested by the network, and keeps the faster ones that still reach the top
4. A plugin sends the mouse moves to the real game

You can also train it with [human limits](#human-limits) on the hand that moves the mouse.

## The neural network

This is the network in training now. The climbs on this page came from earlier ones with 256 inputs and 40 rays, which saw 12 m from the pot and 4 m from the hammer tip.

| Part | Details |
|---|---|
| Network | Two hidden layers of 512 ReLU units, about 519,000 weights. A second one of the same shape scores positions during training |
| Learning | PPO, discount 0.9975, lambda 0.975, minibatches of 65,536. The learning rate starts at 0.0002 and adjusts itself |
| Action | A mouse move (dx, dy), up to 33 units per physics step (0.7 m/s of hand), held for 2 steps: 60 actions a second |
| View | 496 numbers read from the physics, no pixels |
| Body | Position, angle and speed of the pot, the hammer and the parts that join them, and what each is gripping |
| Terrain | 120 rays, each with distance and surface direction. From the pot, 48 reach 40 m and 24 reach 12 m; from the hammer tip, 32 reach 12 m and 16 reach 4 m |
| Hand | Its speed and last change of speed, so the network knows what its limits allow next |
| Route | The way ahead at 4, 8, 16 and 32 m |
| Place | Where the pot and the hammer tip are in the level, encoded as waves 2 to 64 m long |

## Human limits

The climbs on this page were made without these limits. A network is now being trained with them on.

Most of the limits come from two sources:

- The hammer's movement in top 10 speedruns, traced from their videos
- The mouse movement of 74 Counter-Strike 2 professionals in match recordings, using the quickest of the 74 for each limit

| Limit | Value | Based on |
|---|---|---|
| Hand speed | 0.7 m/s | The game and the speedruns: the hammer's head reaches 38 to 43 m/s in the traced runs' fastest 1% of moments, close to the most the game allows, and a faster hand swings it no more often. The quickest professional's hand reaches 1.80 m/s |
| Acceleration | 27 m/s² | The highest professional's hardest 1% of moments |
| Sideways acceleration | 11.5 m/s² | The highest professional's hardest 0.1% of moments. It limits tight circles and corners |
| Change of acceleration | 700 m/s³ | Set so that no turn is slower than the quickest professional's. Turning the hand round takes 33 ms for a 3 mm stroke and 75 ms for a 25 mm one, where the quickest professional takes 47 and 78 |
| Finest move | 0.018 mm | [Published range](https://doi.org/10.1007/978-3-642-23771-3_10) of 0.018 to 0.036 mm |
| Reaction delay | Up to 133 ms | People start to correct a movement [after about 90 ms](https://doi.org/10.1523/JNEUROSCI.3112-18.2019) and reach full force by [about 150 ms](https://arxiv.org/abs/2104.06275) |

Distances are for an 800 DPI mouse with the game's sensitivity at its highest. A video shows the hammer and not the mouse, so the speedruns can't give the hand's own figures. They do check the limits: without the delay, a hand inside them can follow four of the traced runs to the top in the simulator, the record included.

Hand error, tiredness, pad size and lifting the mouse are not limited. The network also reads the game's internal state, where a person only sees the screen.

The match recordings are from [CS2 Pro Match Demos](https://www.kaggle.com/datasets/zhangx1ang/cs2-s-tier-demos-member-a).

## Training

The best network's last 11 hours of training, on an RTX 3050. It starts from a network trained at 30 actions a second and moves to 60:

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="images/network-dark.svg">
  <img src="images/network-light.svg" alt="Getting Over It climb time against hours of PPO training: the median falls to 54.8 s and the fastest to 54.0 s, both under the human record of 58.33 s">
</picture>

Search finds faster climbs than the network plays by itself. Its best climb over the first three days:

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="images/search-dark.svg">
  <img src="images/search-light.svg" alt="Best Getting Over It climb against hours since the first search: 55.64 s with beam search, 50.40 s with the route explorer, 48.56 s with a wider network, 47.33 s with the automatic search">
</picture>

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
