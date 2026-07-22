# Finally Over It

I'm trying to train something that can beat the [speedrun record (58s 326ms)](https://www.speedrun.com/goiwbf/runs/zx0o25ez) in *Getting Over It with Bennett Foddy*, using reinforcement learning.

It plays the real game. A plugin sends the state of the game to Python and the network's moves back.

## What's here

| Path | Contents |
|---|---|
| `plugin/GOIRLPlugin` | BepInEx plugin that controls the game over TCP, one JSON message per line |
| `environment.py` | Gymnasium environment: resets, starting points along the climb, and rewards for progress |
| `launch_games.py` | Starts the games, two by default on ports 9999 and 10000 |
| `harness.py` | Records me playing into `play_log.csv` |
| `pretrain.py` | Trains a first network to copy those recordings, saved as `bc_policy.pth` |
| `train.py` | PPO, starting from the copied network if `bc_obs_stats.npz` is there |
| `tools/plot_training.py` | Draws training curves from the TensorBoard logs |

The network sees 9 numbers: `px`, `py`, `vx`, `vy`, `sin(angle)`, `cos(angle)`, `hammer_angvel`, `hammer_ext` and `hammer_ext_vel`.

## Training

```sh
python3 pretrain.py
python3 launch_games.py
python3 train.py
```

For more than two games:

```sh
python3 launch_games.py 4
python3 train.py --ports 9999,10000,10001,10002
```

To carry on from a checkpoint (ones from before the 9 numbers above don't work any more):

```sh
python3 train.py --resume checkpoints/goi_ppo_6000000_steps.zip --vecnorm checkpoints/goi_ppo_vecnormalize_6000000_steps.pkl
```

To draw the training curves:

```sh
python3 tools/plot_training.py logs/ppo_run_14 --out plots/ppo_run_14
```

## Watching it

The game windows move off the screen once they've loaded, so I can use the computer while it trains. To look at one:

```sh
python3 launch_games.py --peek 0     # bring game 0 on screen
python3 launch_games.py --unpeek 0   # send it back
```

This is safe during training, because the games ignore the real mouse. `harness.py` still records it, and creating `BepInEx/human.txt` turns it back on for one game.

`--visible` tiles the windows on the screen and `--minimise` minimises them. All three run at 120 steps a second per game. `--headless` runs without a window at all, but it's experimental, so go back to the default if the game doesn't start.

## Checks

A hammer stuck in the ground can show up a frame or two after a reset, so this holds each reset open for longer and checks it:

```sh
python3 tools/verify_reset.py --ports 9999,10000 --resets 10
```

This measures physics steps per second for each game:

```sh
python3 tools/bench_throughput.py --ports 9999,10000
```
