#!/usr/bin/env python3
"""resize and tile all GOI windows; run after train.py connects"""
import subprocess

W, H = 640, 400
COLS = 3
X0, Y0 = 0, 440

r = subprocess.run(["osascript", "-e", '''
tell application "System Events"
    set out to ""
    repeat with proc in (every process whose name contains "GettingOverIt")
        set out to out & (unix id of proc) & ","
    end repeat
    return out
end tell'''], capture_output=True, text=True)

pids = [int(x) for x in r.stdout.strip().split(",") if x.strip()]
print(f"found {len(pids)} windows")

for i, pid in enumerate(pids):
    x = X0 + (i % COLS) * (W + 5)
    y = Y0 + (i // COLS) * (H + 5)
    subprocess.run(["osascript", "-e", f'''
tell application "System Events"
    set proc to first process whose unix id is {pid}
    set win to window 1 of proc
    set size of win to {{{W}, {H}}}
    set position of win to {{{x}, {y}}}
end tell'''], capture_output=True)
    print(f"  [{i}] pid={pid} → {W}x{H} at ({x},{y})")
