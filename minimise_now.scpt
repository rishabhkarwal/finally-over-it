tell application "System Events"
    set procs to every process whose name contains "GettingOverIt"
    set i to 0
    repeat with proc in procs
        set win to window 1 of proc
        set size of win to {640, 400}
        set position of win to {(i mod 3) * 645, 25 + (i div 3) * 405}
        set i to i + 1
    end repeat
end tell
