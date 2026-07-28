#!/usr/bin/env python3
"""CLI entry point for PPO training; it stays at the repo root because the watchdog relaunches `python train.py ...`, and the logic lives in `training`"""
from training.cli import main

if __name__ == "__main__":
    main()
