# Usage

Everything from a fresh clone to a film of a climb. Run every command from the top folder of the repo.

| I want to | Section |
|---|---|
| Set it up | [1](#1-set-up) |
| Train a network | [2](#2-train), all [settings](#settings) |
| Score a network | [3](#3-score-a-network) |
| Search for a faster climb | [4](#4-search) |
| Connect the real game | [5](#5-connect-the-real-game) |
| Watch a network or a climb in the game | [6](#6-play-in-the-real-game) |
| Race a ghost, or change the display | [7](#7-ghosts-and-display) |
| Make a video | [8](#8-make-a-video) |
| Fix a problem | [9](#9-problems) |

What works where:

| Part | macOS | Linux |
|---|---|---|
| Extract, simulator, training | Yes | Yes |
| Search | Yes | Yes |
| Playing in the real game | Yes | Yes |
| Films, tracing a video | Yes | Not tested |

Use version 1.5861. It works on every system, the network is fastest in it, and training data comes from it only. The others can be played too:

| Version | macOS game | Linux game | Windows game |
|---|---|---|---|
| 1.5861 | Yes | Yes | Yes |
| 1.60 and the newest | No | No | Yes |

The macOS and Linux games from 1.60 on are compiled in a way BepInEx 5 can't load. On Linux, play the Windows game through [Wine](https://www.winehq.org) instead. That is tested without graphics only, and not on macOS at all.

On Windows, use Linux inside [WSL2](https://learn.microsoft.com/windows/wsl/install) with your Windows copy of the game. That isn't tested yet.

## 1. Set up

You need:

- Your own copy of the game, version 1.5861 for macOS, Windows or Linux
- CMake 3.28 or later, Ninja, a C++20 compiler and a BLAS library (macOS has one)
- [uv](https://docs.astral.sh/uv/), for `tools/extract`
- For an NVIDIA GPU, also CUDA and clang (22 or later for CUDA 13)

```sh
cmake -S . -B build -G Ninja && cmake --build build
ctest --test-dir build --output-on-failure
```

Tests that need recordings of the game are skipped.

Next, read the level from the game and write the start of the climb:

```sh
tools/extract
HAND=recs/hub/hub.bin build/frame_world_gate recs/scene.bin recs/curves.bin 0 recs/start.bin
```

`tools/extract` looks in every Steam library on the machine. For another place, use `tools/extract <game folder>`. The macOS, Windows and Linux copies of 1.5861 all work, and give the same files. Steam installs a newer version by default: to get 1.5861, open the game's Properties in Steam and choose it under Betas. It only reads the game, and it writes to `recs/`:

| File | Contents |
|---|---|
| `recs/scene.bin` | The level's shapes and bodies |
| `recs/curves.bin` | The game's mouse curves |
| `recs/hub/hub.bin` | The hand's animation |
| `recs/route.bin` | The way up |
| `recs/start.bin` | The start of the climb, from the second command |

This is the game's own data, so don't share it.

To train on another machine, build there and copy `recs/` over. The game itself isn't needed there.

## 2. Train

```sh
tools/train <run dir> <minutes> <worlds> recs/start.bin
```

It builds what it needs, and uses an NVIDIA GPU if there is one, then an Apple silicon GPU, then the processor. `BACKEND=cuda`, `metal` or `cpu` overrides that.

`<worlds>` is how many games are played at once. These fit:

| Machine | Worlds |
|---|---|
| NVIDIA with 8 GB or more | 32768 |
| NVIDIA with 4 GB, or Apple M1 Max | 16384 |
| Processor only | 4096 |

The README has the speed of the five fastest machines. Slower ones, at 30 actions a second:

| Machine | Memory | Game steps per second | Against real time |
|---|---|---|---|
| AMD EPYC 9654P, 6 cores | 32 GB | 127,000 | 1,060× |
| Intel i5-9500, 6 cores | 64 GB | 50,400 | 420× |
| Arm Neoverse-N1, 4 cores (cloud) | 24 GB | 33,000 | 275× |
| Intel Xeon 2.2 GHz, 2 cores (cloud) | 30 GB | 18,700 | 156× |
| Intel Xeon 2.2 GHz, 1 core (cloud) | 12 GB | 8,700 | 73× |

A good first run, with the network size and the human limits I use:

```sh
HUMAN=0 HUMAN_SPEED=33 HIDDEN=512 MINIBATCH=131072 LEARNING_RATE=1e-4 tools/train run_logs/first 60 32768 recs/start.bin
```

Without `HUMAN` the mouse has no human limits. For the full method, see [The settings I used](#the-settings-i-used).

With 16384 worlds or fewer, halve `MINIBATCH` each time you halve the worlds.

**To stop**, create a file called `STOP` in the run folder (`touch run_logs/first/STOP`), and the run saves and ends after the round. Ctrl-C loses the work since the last save, which is every 10 rounds. Delete `STOP` before you carry on.

**To carry on**, run the same command again. The run folder can be moved to another machine first, even one with a different kind of GPU.

### The run folder

| File | Contents |
|---|---|
| `ppo.bin` | The network. Every other tool takes this file |
| `archive.bin` | Places to practise from. One from an older trainer is refused: delete it, and the network carries on without it |
| `log.csv` | One line a round |
| `success.csv` | Every 10 rounds: the share of practice that succeeds in each 20 m of route, from the metre at the top of the column. Empty where it doesn't practise |
| `tests.csv` | With `AUTO`: one line a test |
| `nets/<actions>.bin` | With `KEEP_EVERY`: the network as it was after that many actions. 0 is before any training |
| `settings.txt` | Every setting of the run. `SETTINGS=<file>` starts another run with the same ones |
| `best.moves`, `best.pot` | The fastest climb so far, once one has finished |
| `taught.txt` | How far `TEACH` has faded, if used |
| `state.txt` | How far the run is, so that it carries on from there |
| `STOP` | Ends the run. With `AUTO`, a run that is done leaves one itself |
| `best.bin` | With `AUTO`: the network that did best in a test |

### Reading `log.csv`

| Column | Meaning |
|---|---|
| 1, 2, 3 | Round, seconds, actions played |
| 4, 5, 6 | Metres of route reached from the start: median, best 10%, best. The route is 824 m long |
| 7, 8 | Parts of the route with a practice start, and the furthest of them |
| 9 | Wins, practice included |
| 10 | Worlds dropped because the simulator couldn't follow them |
| 11, 12 | Reward an action, and the critic's error |
| 13 | How much the policy changed (KL). Updates stop early when it passes the limit |
| 14 | Random variation in the actions |
| 15 | Tries lost to falling or leaving the route |
| 16 | Updates done this round |
| 17, 18, 19 | Seconds spent on physics, on playing (physics included), and on the whole round |
| 20, 21, 22 | Share of full climbs that finish, then the fastest and the median time |
| 23 | Actions a second |
| 24 | With `STARTS`: seconds of the known climb covered for each second played. Above 1 is faster than that climb |
| 25 | Tries that ended this round |
| 26 to 31 | The parts of column 11: new ground, time, speed, poses, falls and wins |
| 32, 33 | The learning rate, and what a second costs |

Times are in simulator seconds. Add 5.47 for the official time, which also counts the opening.

Columns 4 to 6 drop for a few minutes after a restart. Don't judge a run by them until they recover.

### Settings

All settings are environment variables in front of the command, as above.

**Learning**

| Setting | Default | What it does |
|---|---|---|
| `HIDDEN` | The saved network's, else 256 | Units in each of the two hidden layers |
| `LEARNING_RATE` | 3e-4 | 512 units learn more safely at 1e-4 |
| `KL_GOAL` | Off | Moves the learning rate by itself to keep the policy's change near this. Try 0.008 |
| `MINIBATCH` | 16384 | Samples an update. 131072 is much faster on a GPU |
| `GAMMA` | 0.995 | Discount over 4 physics steps. It adapts to `HOLD_FRAMES` |
| `LAMBDA` | 0.95 | Use 0.975 at 60 actions a second and 0.9875 at 120. Only `tools/run` adapts it |
| `ENTROPY` | 3e-3 | Reward for random variation. Higher explores more |
| `SMOOTH` | 0 | Seconds over which the random variation in the moves fades, so it bends whole swings instead of shaking the hand. 0 draws every action afresh |
| `SEED` | Random | Fixes every random number, to repeat a run or compare two. The run's `settings.txt` keeps the one it used |
| `BOUND` | 0 | Cost of aiming outside the limits of the mouse. Try 0.01 |
| `HALVES` | On, except on Apple | Half-precision arithmetic, 0 or 1 |
| `STEPS` | 32 | Actions each world plays in a round |
| `EPOCHS` | 4 | Times each round's samples are used |
| `CLIP` | 0.2 | PPO's limit on how far one round moves an action's probability |
| `TARGET_KL` | 0.03 | Updates stop for the round once the policy has changed this much |
| `VALUE_WEIGHT`, `MAX_GRAD_NORM` | 0.5, 0.5 | Weight of the critic's error, and the largest gradient |

**Where it practises**

| Setting | Default | What it does |
|---|---|---|
| `STARTS="<climb.moves> ..."` | None | Practises from places along one or more known climbs, spread evenly over the route. A third of the games still begin at the bottom. It doesn't copy the climbs' moves. I recommend it for every run |
| `RUN_UP` | 0 | With `STARTS`: each start first plays up to this many seconds of its climb with a small error in the moves, so no two are the same. Those that fall or lose the path are dropped. Try 1 |
| `SMALL_ERROR`, `LARGE_ERROR` | 0.5, 2 | The size of that error, in mouse units a step. A person's hand manages about 12 |
| `EXACT`, `LARGE_SHARE` | 0.2, 0.2 | The share of starts with no error and with the large one. The rest have the small one |
| `WHOLE` | A third with `STARTS`, else a quarter | The share of games that begin at the bottom |
| `SEEK` | 0 | With `STARTS`: 1 practises most where about half the tries work, instead of evenly over the route |
| `NEAR_PATH`, `KEPT_SPEED` | 5, 6 | The network's own places become starts only this many metres from a known climb, and below this many metres a second. A launch is faster than 6, so try 100 |
| `CLIMB=<climb.moves>` | None | Races a known climb: its places are starts, and the reward is time gained on it. Not together with `STARTS` |
| `DRILL="<from> <to>"` | Everywhere | With `CLIMB`: keeps practice between these seconds of it |

`STARTS` and `CLIMB` also need `CLOCK=2177 BREATH_AT=4.83817768`, the state of the game's clock and animation when the player can first move. The climbs in the [releases](https://github.com/rishabhkarwal/finally-over-it/releases) use the same numbers.

The climb must hold each move for at least as many physics steps as your trainer does. The 57.10 s climb changes its move on every step, so it needs a trainer built for 120 actions a second (see [Actions a second](#actions-a-second)):

```sh
CLOCK=2177 BREATH_AT=4.83817768 STARTS=57_10.moves LAMBDA=0.9875 build/train_gpu run_logs/first 60 32768 recs/start.bin
```

`CLIMB` also needs a few moves after the win. Wins saved by `tools/play` go on for 2 seconds after it, but a training run's `best.moves` stops at the win. This repeats its last move 60 times:

```sh
{ cat best.moves; for i in $(seq 60); do tail -c 8 best.moves; done; } > longer.moves
```

**Reward**

By default it gets 0.1 for each new metre of the route, and loses a little for every second.

| Setting | Default | What it does |
|---|---|---|
| `TIME_COST` | 0.06 | Reward lost a second, without `CLIMB` |
| `WIN_PAY` | 5 | Reward for reaching the top |
| `FALL_PAY` | 0 | Reward lost once when a fall, or being stuck, ends a try |
| `PATHS=<paths.bin>` | None | The way up as human climbs took it, written by `tools/paths.py <climb.moves>...`. The next nine settings need it, and it can't be used with `CLIMB` |
| `PACE_PAY` | 0 | Pays for the seconds the quickest human took over new ground, instead of for metres. Slow, hard parts are then worth more. Set it whenever you set `PATHS`: 1.5 is a good start |
| `WIDE` | 4 | Metres from the nearest human path with full pay. It falls to 0 at twice that |
| `METRE_PAY` | 0 | Pays for each new metre too. Without it a long launch is worth little, since it is over so quickly, and my run got stuck below one. Try 0.1 |
| `MOST_PAY` | 1.5 | The most one action is paid for ground and speed. The next actions are paid the rest |
| `FAST_PAY` | 0 | Pays for each second saved on the quickest human, every 2 seconds of the way, and takes as much for each second lost |
| `TEACH="<climb.moves> ..."` | None | Human climbs whose poses draw the network. The pull adds up to nothing over a try, and goes from each part of the climb once the network is as quick there in half its tries. It also needs `CLOCK` and `BREATH_AT` |
| `POSE_PAY` | 0 | How strong that pull is. Set it whenever you set `TEACH` |
| `SLOW_COST` | 0 | Makes time dearer where the network is slower than the quickest human: 1 doubles the price where no try is as quick, and the extra fades as more are. It needs `TEACH`. Times the price of time it must stay below `PACE_PAY`, or standing still pays better |
| `SLOW_ENTROPY` | 0 | The same for `ENTROPY`, so the network tries more where it is slow |

**A run that looks after itself**

With `AUTO=1` a run needs nobody to watch it. It first learns to finish, at the price of time in `TIME_COST`. Once enough climbs finish, time slowly gets dearer and speed is paid too. It tests the network now and then, keeps the best one as `best.bin`, and goes back to it if the network gets much worse. When the network stops getting better, it makes the starts more varied, twice, and then the run ends. Everything counts actions, so it does the same on any machine.

| Setting | Default | What it does |
|---|---|---|
| `AUTO` | 0 | 1 turns all of this on. It can't be used with `CLIMB` |
| `CHECK_EVERY` | 20 | Million actions between looks at the share of climbs from the bottom that finish |
| `FINISHED`, `HELD` | 0.8, 3 | Speed starts to count once this share finishes, this many looks in a row |
| `EASE`, `PLATEAU` | 0.6, 15 | A share above `EASE` is also enough if it hasn't risen for `PLATEAU` looks. Below `EASE`, time gets cheaper again |
| `LATE_ENTROPY` | 3e-3 | What `ENTROPY` becomes once a share of `EASE` finishes. A finished network gets faster with less random variation |
| `FAST_COST`, `RAMP` | 1, 500 | What `TIME_COST` rises to, and the million actions that takes. `FAST_PAY` rises from 0 beside it |
| `TEST_EVERY`, `TEST_WORLDS` | 250, 2048 | Million actions between tests, and climbs in each. A quarter of them count: those with all the random variation |
| `COLLAPSE` | 1.25 | Two tests in a row this many times slower than the best send the run back to `best.bin` |
| `PATIENCE` | 6 | Tests without a better network before the starts get more varied, or the run ends |

`KEEP_EVERY=60` keeps a copy of the network every 60 million actions, and every 12 million early on, to look back at how it learned. It works without `AUTO` too.

`tools/run` keeps such a run going. It starts it again after a crash, and ends when the run is done or finds `STOP`. With `COPY=<folder>`, which can be on another machine, it copies the network, the logs and the state there every 5 minutes. If the run folder is lost, the same command carries on from that copy.

```sh
COPY=~/copies/first tools/run run_logs/first settings.txt 16384 recs/start.bin
```

It can also move a run up to twice the [actions a second](#actions-a-second) by itself. Build both trainers, start on the slower one with `PROGRAM` and name the other in `FASTER`:

```sh
PROGRAM=build/train_60 FASTER=build/train_120 tools/run run_logs/first settings.txt 16384 recs/start.bin
```

When the network stops getting better, a copy of the run trains on the faster one until its next test. If its middle climb is over 0.3 s quicker, the run goes on from the copy, and what it had before stays in `before_faster`. If not, the run carries on as it was and tries again the next time it gets stuck. `LAMBDA` is changed to fit.

**Copying**

| Setting | Default | What it does |
|---|---|---|
| `TEACHER=<ppo.bin>` | None | Copies another network instead of learning from the reward. Run again without it to carry on alone |
| `IMITATE=<weight>` | 0 | With `CLIMB`: also copies the climb's moves. 0.03 is mild, 1 was far too much |

**Human limits**

| Setting | Default | What it does |
|---|---|---|
| `HUMAN=<0 to 4>` | Off | Moves the mouse through a hand with [human limits](README.md#human-limits). The number is the reaction delay in actions, and 0 is no delay |
| `HUMAN_EASE` | 1 | Times the limits are loosened. 1 is the quickest of 74 professionals on each limit |
| `HUMAN_MM` | 0.176 | Millimetres of hand for one unit of mouse movement |
| `HUMAN_SPEED` | 85.2 | The hand's top speed in mouse units a step, before `HUMAN_EASE`. 85.2 is 1.8 m/s |

The 57.10 s climb and its network used `HUMAN=0 HUMAN_EASE=1 HUMAN_SPEED=33`: no delay, and at most 0.7 m/s.

**Speed.** These change nothing about what is learned:

| Setting | Default | What it does |
|---|---|---|
| `PARTS` | 4 | NVIDIA: groups the worlds are split into, so that one can wait while another runs. 6 was about 4% faster on an RTX 3050 |
| `EVENTS` | 1 | NVIDIA: how the processor waits for the GPU |
| `SHARE=<0 to 1>` | Found by itself | Apple: the part of the physics on the GPU. The rest runs on the processor |
| `STAGES` | Off | Times each stage on the GPU, which slows the run. NVIDIA: the step to start from, with `PARTS=1` |

### The settings I used

These trained the network behind the 57.10 s climb. Save them as `settings.txt` and give the file to `tools/run`, or to `tools/train` as `SETTINGS=settings.txt`:

```
HIDDEN 512
MINIBATCH 65536
LEARNING_RATE 2e-4
KL_GOAL 0.005
LAMBDA 0.9875
ENTROPY 0.01
LATE_ENTROPY 0.001
CLOCK 2177
BREATH_AT 4.83817768
STARTS <climb.moves> ...
RUN_UP 1
SEEK 1
KEPT_SPEED 100
TIME_COST 0.3
FALL_PAY 2
PATHS recs/paths.bin
PACE_PAY 1.5
METRE_PAY 0.1
FAST_PAY 1.5
TEACH <climb.moves> ...
POSE_PAY 1.5
AUTO 1
KEEP_EVERY 60
HUMAN 0
HUMAN_EASE 1
HUMAN_SPEED 33
```

The trainer was built with `DEFS="-DHOLD_FRAMES=1 -DFAR_SIGHT"`. `FAR_SIGHT` adds the longer rays, for 496 inputs instead of 256. It played 16,384 worlds on an RTX 3050. These changed on the way:

| Actions played | Setting | From | To |
|---|---|---|---|
| 3.25 billion | `HUMAN_EASE`, `HUMAN_SPEED` | 2, 24 (up to 1.0 m/s) | 1, 33 (0.7 m/s) |
| 4.3 billion | `HOLD_FRAMES`, `LAMBDA` | 2, 0.975 | 1, 0.9875 |

The network is paid for new ground, for time saved on the human runs and for reaching the top. It loses a little for every second, and more for a fall. It's also paid for holding the hammer and pot as the human runs did, which stops on each part of the route once it is as quick there. It learns to finish first, and then time gets more expensive. With `AUTO`, the trainer does this by itself, tests the network every 250 million actions and keeps the best one.

**The human climbs.** `STARTS`, `TEACH` and `PATHS` were made from five of the top 10 speedruns. They aren't included, but you can make your own from videos:

```sh
tools/trace <video> <run>.npz <check>.jpg
backends/cuda/build.sh follow
CLOCK=2177 BREATH_AT=4.83817768 HUMAN=0 tools/follow <run>.npz <run>.moves recs/start.bin
tools/paths.py <run>.moves ...
```

`tools/trace` finds the pot and the hammer in the video. `tools/follow` finds mouse moves that take the simulator's climber the same way. Without an NVIDIA GPU, build it with `backends/metal/build.sh follow` for an Apple one or `cmake --build build --target follow_cpu` for the processor. It uses the fastest one you built. `tools/paths.py` joins the climbs into `recs/paths.bin`. One climb is enough, so `57_10.moves` from the [releases](https://github.com/rishabhkarwal/finally-over-it/releases) works too, with a trainer built for 120 actions a second.

### The human limits

`HUMAN=0 HUMAN_SPEED=33` gives the limits in the [README](README.md#human-limits). Where they come from:

| Limit | Value | Based on |
|---|---|---|
| Hand speed | 0.7 m/s | The game and the speedruns: the hammer's head reaches 38 to 43 m/s in the traced runs' fastest 1% of moments, close to the most the game allows, and a faster hand swings it no more often. The quickest professional's hand reaches 1.80 m/s |
| Acceleration | 27 m/s² | The highest professional's hardest 1% of moments |
| Sideways acceleration | 11.5 m/s² | The highest professional's hardest 0.1% of moments. It limits tight circles and corners |
| Change of acceleration | 700 m/s³ | Set so that no turn is slower than the quickest professional's. Turning the hand round takes 38 ms for a 3 mm stroke and 75 ms for a 25 mm one, where the quickest professional takes 47 and 78 |
| Finest move | 0.018 mm | [Published range](https://doi.org/10.1007/978-3-642-23771-3_10) of 0.018 to 0.036 mm |
| Reaction delay | None | People start to correct a movement [after about 90 ms](https://doi.org/10.1523/JNEUROSCI.3112-18.2019) and reach full force by [about 150 ms](https://arxiv.org/abs/2104.06275). The trainer can add a delay, but this network was trained without one |

The hand in the 57.10 s climb, measured from its mouse moves:

| | Half the time under | 99% under | Highest |
|---|---|---|---|
| Speed | 0.60 m/s | 0.70 m/s | 0.70 m/s |
| Acceleration | 6.8 m/s² | 18.0 m/s² | 26.3 m/s² |
| Sideways acceleration | 4.9 m/s² | 11.7 m/s² | 11.8 m/s² |

The highest sideways acceleration is slightly over its limit because each move is rounded to the finest one.

Distances are for an 800 DPI mouse with the game's sensitivity at its highest. A video shows the hammer and not the mouse, so the speedruns can't give the hand's own figures. They do check the limits: a hand inside them can follow four of the traced runs to the top in the simulator, the record included.

Hand error, tiredness, pad size and lifting the mouse are not limited. The network also reads the game's internal state, where a person only sees the screen.

### Actions a second

This is set when the trainer is built. The default is 30 actions a second, each held for 4 physics steps. 60 climbs faster:

```sh
ARCH=sm_86 DEFS="-DHOLD_FRAMES=2" backends/cuda/build.sh train
HIDDEN=512 LAMBDA=0.975 build/train_gpu run_logs/sixty 60 32768 recs/start.bin
```

120 (`HOLD_FRAMES=1`, `LAMBDA=0.9875`) was better still for a network already trained at 60: after 250 million more actions its middle climb was 1.4 s quicker than one left at 60. The released network plays at 120. I haven't trained one at 120 from nothing.

`-DMOUSE_SCALE=24.0f` in `DEFS` doubles the largest mouse move, but `tools/play` can't play such a network yet.

- `DEFS` works for NVIDIA and Metal builds, not for the processor one
- `ARCH` is the card's type: `sm_75` for a T4 or GTX 1650, `sm_86` for an RTX 30 card
- `CUDA_HOME` is CUDA's folder, `/usr/local/cuda` by default. `BLAS` is the linker flag, `-lcblas` by default
- Start the program itself, as above. `tools/train` would build it again without `DEFS` after a source file changes
- Build `policy`, `search` and `explore` with the same `DEFS` as the network
- Use `HOLD=2` when playing a network with 60 in the game, and `HOLD=1` for 120

## 3. Score a network

With an NVIDIA GPU:

```sh
ARCH=sm_86 DEFS="-DHOLD_FRAMES=1 -DFAR_SIGHT" backends/cuda/build.sh policy
CLOCK=2177 BREATH_AT=4.83817768 build/policy_gpu <ppo.bin> 2048 out recs/start.bin
```

`DEFS` must match the network. These are for the released one: 120 actions a second and 496 inputs.

It plays 2,048 climbs, a quarter of them at each of four amounts of random variation: 0, 0.25, 0.5 and 1 times the network's own. It prints how many finish and how fast. It writes the fastest climb to `out.moves` and `out.pot`, or the one that got furthest if none finished. Compare networks by their median and the share that finishes, as the fastest climb is mostly luck.

The random variation is the same every time, so a second run gives the same scores. The hand and the clock come from `settings.txt` beside the network; `HUMAN`, `CLOCK` and `BREATH_AT` change them.

On an Apple GPU, or on the processor for networks with 30 actions a second:

```sh
DEFS="-DHOLD_FRAMES=2" backends/metal/build.sh policy
build/metal_policy <ppo.bin> 2048 out recs/start.bin
build/score_cpu <ppo.bin> 512 out recs/start.bin
```

**Compare it with another climb.** This shows how much of the time a climb is behind another one, and where it loses it:

```sh
tools/behind --than <other>.ghost <climb>.ghost
```

Each can be a `.ghost`, or a `.moves` with its `.pot` beside it.

**See what the trainer pays for it.** This plays climbs in the simulator with a run's settings, draws each part of the reward on every game step, and lists payments that look wrong. Build it once with `cmake --build build --target rewards`:

```sh
tools/rewards <run dir> <climb.moves> ...
```

The climbs need not come from that run, so you can compare the network with a human or with an older climb. The graphs go to `run_logs/rewards`.

**Check that a climb is fair.** This looks for parts of the climber inside rock or passing through it:

```sh
build/clip_check 2177 recs/start.bin <climb.moves>
```

The file needs a few moves after the win; [Settings](#settings) shows how to add them. `SINK=0.3` lowers the climber 0.3 m into the ground, and must fail.

## 4. Search

> [!NOTE]
> Both searches keep to the human limits the network trained with, read from the `settings.txt` beside it. Without that file there are no limits. The explorer doesn't check that the climb it starts from keeps to them. I used neither for the 57.10 s climb.

Search finds faster climbs than the network plays by itself. Both searches need a trained network to suggest moves. Build them first, here for an NVIDIA GPU:

```sh
ARCH=sm_86 DEFS="-DHOLD_FRAMES=2" backends/cuda/build.sh search
ARCH=sm_86 DEFS="-DHOLD_FRAMES=2" backends/cuda/build.sh explore
export CLOCK=2177 BREATH_AT=4.83817768
```

On an Apple GPU, use `backends/metal/build.sh` with the same `DEFS`, and `build/metal_search` and `build/metal_explore` below. `cmake --build build --target search_cpu explore_cpu` builds them for the processor, for networks with 30 actions a second and 256 inputs. Use fewer worlds there, such as 256.

**Beam search** starts from nothing but the network. It plays many climbs side by side and keeps the ones ahead. It takes a few minutes. It compares them every 3 actions; `-DSEARCH_WINDOW=12` in `DEFS` changes that:

```sh
build/search_gpu <ppo.bin> 16384 fast.moves fast.pot recs/start.bin
```

**The explorer** starts from a climb that wins, made with the same actions a second as the program, and looks for faster ways through any part of it:

```sh
build/explore_gpu <ppo.bin> fast.moves <out dir> <minutes> 16384 recs/start.bin
```

It writes `win.moves` and `win.pot` for the fastest whole climb, `way0` to `way11` for savings that haven't reached the top yet, and `map.bin`.

| Setting | What it does |
|---|---|
| `PRACTISE="<from> <to>"` | Explorer: starts only between these heights. Sections of about 60 m work well |
| `WAYS="<way.moves> ..."` | Explorer: carries on from the savings of earlier runs |
| `LEG=<actions>` | Explorer: length of each try, 12 by default |
| `AVOID="<x from> <y from> <x to> <y to>"` | Keeps the pot out of a box, to rule out a route |

To go as fast as possible, repeat a loop: explore each section, explore the whole climb with `WAYS`, then train the network with `CLIMB` on the result, and search again.

## 5. Connect the real game

You need [BepInEx 5](https://github.com/BepInEx/BepInEx/releases) and the [.NET SDK](https://dotnet.microsoft.com/download). For the Windows game, take BepInEx's Windows x86 file for version 1.5861 and the x64 file for later ones. For the other two, take the macOS or the Linux x64 file.

**A copy of the game.** The tools never start your Steam copy. They use copies in `~/goi_instances`, and `tools/play` uses the one called `instance_2`:

```sh
mkdir -p ~/goi_instances/instance_2
# macOS
cp -R "$HOME/Library/Application Support/Steam/steamapps/common/Getting Over It/GettingOverIt.app" ~/goi_instances/instance_2/
# Linux
cp -R "$HOME/.local/share/Steam/steamapps/common/Getting Over It/." ~/goi_instances/instance_2/
```

Unpack BepInEx into the same folder. In its `run_bepinex.sh`, set `executable_name="GettingOverIt.app"` on macOS, or `executable_name="GettingOverIt.x86_64"` on Linux. The folder should then hold the game, `BepInEx`, `run_bepinex.sh` and `libdoorstop.dylib` or `libdoorstop.so`.

**The Windows game.** Copy the whole game folder into the instance and unpack BepInEx beside `GettingOverIt.exe`. There is no `run_bepinex.sh` to edit. `tools/play` starts the game by itself in WSL2 and through `wine` anywhere else.

- In WSL2, set `networkingMode=mirrored` under `[wsl2]` in Windows' `.wslconfig`, so that the tools can reach the game
- On Linux, [DepotDownloader](https://github.com/SteamRE/DepotDownloader) fetches the Windows game with your Steam account: `DepotDownloader -app 240720 -os windows -branch 1.60 -username <name> -dir ~/goi_instances/instance_2`. The other branches are `1.5861` and `public`, the newest
- It can't make films

**The plugin:**

```sh
tools/install-instance ~/goi_instances/instance_2 9101
```

On Linux this also deletes the game's start-up window from the copy (`ScreenSelector.so`), because it crashes once BepInEx is loaded.

The port is 9099 plus the instance's number. Run the last command again for every instance after an update, since the tools expect the current plugin. A third argument caps the frame rate. The settings are in `BepInEx/config/goi.lockstep.cfg`:

| Setting | Default | What it does |
|---|---|---|
| `port` | 0 | Where the tools connect. 0 leaves the game as it was, for normal play |
| `max_fps` | -1 | Frame rate cap. -1 is none |
| `trackpad` | false | The game's trackpad option, fixed for every run |
| `sensitivity` | 1 | The game's mouse sensitivity, fixed for every run |

**Three things `tools/play` expects:**

```sh
mkdir -p run_logs/show
head -c 5248 /dev/zero > recs/opening.bin
curl -o recs/autosplitter.asl https://raw.githubusercontent.com/Tairoon92/LiveSplit.ASLScripts/master/GettingOverIt/GettingOverIt.asl
```

`opening.bin` is the mouse during the opening, before the player can move: 656 steps of no movement. `autosplitter.asl` is the speedrunning community's list of splits, which the display uses.

**Memory offsets, for recording only.** `tools/dump` records the game's memory for the tests, on macOS only. The offsets it needs aren't included, and playing doesn't use them. To record, fill in every `null`, write the source files that use them, and install the plugin again:

```sh
cp -n tools/native.example.json recs/native.json
python3 tools/make_native.py
```

## 6. Play in the real game

**A network, live:**

```sh
HOLD=1 GHOST= LIVE=1 tools/play <ppo.bin>
```

**A saved climb:**

```sh
HOLD=1 GHOST= REPLAY=<climb.moves> tools/play <ppo.bin>
```

The climb's `.pot` file must be beside it. The network takes over if the climb goes off course, or if the game starts at a different clock than 2177.

To try it without training, download `57_10.moves`, `57_10.pot`, `57_10.bin` and `settings.txt` from the [releases](https://github.com/rishabhkarwal/finally-over-it/releases) into one folder. The tools read the hand's limits and the actions a second from `settings.txt`:

```sh
GHOST= REPLAY=<folder>/57_10.moves tools/play <folder>/57_10.bin
```

On Linux, a climb made for macOS leaves its path after about half a second, because the game rounds sines and arctangents with the system's own maths library. The network then plays the rest itself.

To watch the network play by itself, use `LIVE=1` instead of `REPLAY=...`. Its climbs differ each time, most are slower than 57.10 s, and about 1 in 100 doesn't reach the top.

| Setting | What it does |
|---|---|
| `HOLD` | Physics steps each action is held, if there is no `settings.txt` beside the network: 4 by default, 2 for a network or climb with 60 actions a second, 1 for 120. It must match |
| `GREEDY=1` | Plays without random variation |
| `HUMAN`, `HUMAN_EASE`, `HUMAN_MM`, `HUMAN_SPEED` | As in training. Use the same values |
| `FULLSCREEN=1` | Fills the display |
| `GHOST` | See below |

Close the game first, as only one copy may run. `tools/play` puts the game's own settings back afterwards, and keeps a copy of them in `~/goi_instances/prefs`.

Every win is saved in `run_logs/show/wins/` as `<seconds>_clock<frame>`, with `.moves`, `.pot`, `.ghost` and `.sounds`.

**How often does it win?** `tools/eval` lets a network climb many times and logs each climb:

```sh
HOLD=1 tools/eval <ppo.bin> <climbs> <out dir> 1,2
```

The last argument lists the instances to use, one climb at a time in each. Set up each one as in [section 5](#5-connect-the-real-game). `climbs.tsv` in the output folder has a line for each climb:

| Column | Meaning |
|---|---|
| `won` | 1 if it reached the top |
| `official_s` | Official time, in seconds |
| `top_y` | Greatest height |
| `fall_from`, `fall_to` | Where its biggest fall began and ended |
| `clean` | 1 if it passed the clip check |

To carry on after a stop, run the same command again.

**Other ways to drive the game:**

| Command | What it does |
|---|---|
| `SHOW=<pot file> tools/play <moves file>` | Plays mouse moves blindly and compares the pot with the file. For climbs with 30 actions a second |
| `tools/goi probe --port 9101` | Checks that the game runs one frame for each physics step and keeps exact time. Start the game with the plugin first. It also loads a saved state twice and lists the parts that differ. Most do, so nothing here relies on loading a state in the game |

`tools/play <moves file> <folder>` and `tools/dump` record the game's memory for the tests. They need recordings that aren't included.

## 7. Ghosts and display

A ghost is a see-through climber from an earlier win. `LIVE` and `REPLAY` race one by default.

| To race | Do this |
|---|---|
| The default | Leave `GHOST` out: `run_logs/show/wr.ghost` if you have one, else your fastest other win |
| A certain climb | `GHOST=run_logs/show/wins/<name>.ghost` |
| Someone's `.rec` file | `GHOST=<run>.rec` |
| A climb in a video | Trace it first, below, then `GHOST=<run>.rec` |
| Nobody | `GHOST=` with nothing after it |

To make a win the default ghost:

```sh
cp run_logs/show/wins/<name>.ghost run_logs/show/wr.ghost
```

There is no ghost until you have a win, so play one climb with `GHOST=` first. The ghost of the human record isn't included.

**A ghost from a `.rec` file.** The speedrun plugin records these. `tools/play` takes one as it is, or make a ghost file from it once and keep it:

```sh
tools/ghost <run>.rec <run>.ghost
```

- A `.rec` holds the pot and the hammer at every physics step, so those are exact. It has no body, so the arms and the rest are borrowed from your own wins: you need at least one `.ghost` in `run_logs/show/wins`
- The ghost starts when you do, at the hammer's first move, however long the player waited
- It has to be one unbroken run. A file that loads a save is refused, with the time of the load

**A ghost from a video.** `tools/trace` follows the pot and the hammer through a video and writes the same kind of `.rec`:

```sh
tools/trace <video> <run>.npz <check>.jpg
GHOST=<run>.rec LIVE=1 bash tools/play <net>
```

- It needs `ffmpeg`, and `recs/scene.bin` and `recs/route.bin` from `tools/extract`
- The video has to show the whole climb in one take, from before the first move, with the game's own camera. Text and timers over the picture are fine
- It uses 6 cores. A one-minute run took 5 minutes at 30 frames a second and 9 minutes at 60
- Open the check picture before you race the ghost: the outlines should lie on the rocks, the ring on the pot and the red line on the hammer
- It is an estimate, unlike a recorded `.rec`. This is its error over a whole climb whose positions are known exactly (720p, 60 frames a second):

  | | Error |
  |---|---|
  | Pot, typical | 0.05 m |
  | Pot, worst tenth starts at | 0.14 m |
  | Pot, worst frame | 0.83 m |
  | Hammer's head, typical | 0.05 m |
  | Hammer's head, worst tenth starts at | 0.17 m |
  | Hammer's head, worst frame | 4.1 m |

- The hammer's head was over 0.4 m off in 4% of the climb, in stretches of up to 0.7 s. The worst one is where it is hidden from view. The tool learnt what the pot and hammer look like from that same climb, so expect a little more error on other videos
- A very compressed video can lose the climber in the dark of space. In a copy of the film squeezed to 0.35 Mbit/s, the trace stopped at 44 s

**Sound.** A ghost makes its own sounds in films if a `.sounds` file with the same name is beside it. Wins have one. A ghost from a `.rec` or a video is silent.

With a ghost on screen, keys 1 to 4 choose the camera:

| Key | View |
|---|---|
| 1 | You |
| 2 | The ghost |
| 3 | Whoever leads |
| 4 | Both |

**The splits panel** is always on during `LIVE` and `REPLAY`. There is no key to hide it yet. It compares the run with your best win, the human record and the tool-assisted record.

Its fonts are made from the ones on your Mac:

```sh
uv run tools/fonts.py
```

They go in `/Library/Fonts`. They are Apple's, so keep them on your Mac.

## 8. Make a video

This needs [ffmpeg](https://ffmpeg.org), a climb that has won in the real game (so it has a `.ghost` beside it), and `run_logs/show/wr.ghost` to race.

Try the camera first, small and quick:

```sh
WIDTH=1280 HEIGHT=720 QUALITY=0 FILM=test.mkv HOLD=1 REPLAY=run_logs/show/wins/<name>.moves tools/play <ppo.bin>
```

Then the real one, at 4K and the best graphics:

```sh
FILM=climb.mkv HOLD=1 REPLAY=run_logs/show/wins/<name>.moves tools/play <ppo.bin>
```

It films at 60 frames a second, slower than real time, and the file is large. It has the game's sound without the music or the narrator, and each climber gets quieter the further it is from the middle of the view.

For a smaller one to upload:

```sh
ffmpeg -i climb.mkv -c:v libx264 -preset slow -crf 20 -pix_fmt yuv420p -c:a aac -b:a 320k -movflags +faststart climb.mp4
```

The film ends when the human record would, so the ghost should be about that long.

## 9. Problems

| What you see | What to do |
|---|---|
| `tools/extract` refuses the game | It isn't version 1.5861. Later versions have a different pot, rocks or hammer. Choose 1.5861 under Betas in the game's Properties in Steam |
| `tools/extract` won't write a file | A different one is already in `recs/`. Move the old one away |
| Out of memory while training | Halve the worlds, and `MINIBATCH` with them |
| Column 16 of the log stays near 1 | Each update changes the policy too much. Lower `LEARNING_RATE`, or set `KL_GOAL=0.008` |
| `CLIMB and STARTS need the CLOCK and BREATH_AT it was made for` | Add `CLOCK=2177 BREATH_AT=4.83817768` |
| `recs/native.json still has blank values` | Fill in every offset |
| `a game is already running` | Close the game |
| `the game never waited for a client` | The plugin didn't load, has no port, or the Mac was too busy to start the game in 3 minutes. Read `BepInEx/LogOutput.log` in the instance, then try again |
| `the plan's moves and pot do not match` | Wrong `HOLD`. Try 1, 2 or 4 |
| `the net would not see what it was trained on` | The game started differently from `recs/start.bin`. Check `recs/opening.bin` is 5,248 bytes, and the version |
| `clocks ... do not fit the saved climb` | The game's clock differs a little between starts. Run it again |
| `... is missing or does not win` | The climb has no moves after the win. Add some, as shown under `CLIMB` |
| `... changes its move within an action` | The climb was made with more actions a second than the trainer. Build with a smaller `HOLD_FRAMES` |
