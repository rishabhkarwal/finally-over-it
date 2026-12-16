# Finally Over It

I'm training something to climb *Getting Over It with Bennett Foddy* in the real game (macOS build 1.5861). First it has to reach the top every time, then do it as fast as possible without glitches. The human record is 58.326 s.

Training in the real game was slow, so I'm starting again with a C++ copy of its physics, which has to match the game bit for bit on every physics step. Every result still gets checked in the real game, where a BepInEx plugin sets the mouse on each step.

## Code

| Path | Contents |
|---|---|
| `sim/` | C++ simulator, header-only so one source also builds for CUDA and Metal |
| `tests/` | Checks run by CTest |

## Build

```sh
cmake -S . -B build -G Ninja
cmake --build build
ctest --test-dir build --output-on-failure
```

Everything builds with `-ffp-contract=off -fno-fast-math`, because the game rounds each float operation separately.

## Tests

| Test | What it checks |
|---|---|
| `sincosf_exhaustive` | `sim/sincosf.hpp` gives the same bits as the game's x86_64 `__sincosf_stret` for all 2^32 float inputs (needs Rosetta) |
| `no_fma` | the physics binary contains no fused multiply-add instruction |
