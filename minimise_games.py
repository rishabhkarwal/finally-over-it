#!/usr/bin/env python3
"""minimise all GOI windows to the Dock; run after train.py connects"""
import subprocess

r = subprocess.run(["osascript", "-e", '''
tell application "System Events"
    set out to ""
    repeat with proc in (every process whose name contains "GettingOverIt")
        set out to out & (unix id of proc) & ","
    end repeat
    return out
end tell'''], capture_output=True, text=True)

pids = [int(x) for x in r.stdout.strip().split(",") if x.strip()]
print(f"found {len(pids)} windows — minimising to Dock")

for i, pid in enumerate(pids):
    subprocess.run(["osascript", "-e", f'''
tell application "System Events"
    set proc to first process whose unix id is {pid}
    set miniaturized of window 1 of proc to true
end tell'''], capture_output=True)
    print(f"  [{i}] pid={pid} minimised")
