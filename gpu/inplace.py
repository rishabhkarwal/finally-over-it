"""turn accesses to `here`, a shared variable that stands for one world, into its interleaved words in global memory

usage: inplace.py <in.ptx> <out.ptx>
byte `o` of world `t` is at base + 4 * t + (o & ~3) * n + (o & 3); a `//HERE` line in the kernel gives base + 4 * t, n
"""

from __future__ import annotations

import re
import sys

NAME = "_ZL4here"
ACCESS = re.compile(
    r"^(\s*)(@\S+\s+)?(ld|st)\.(?:volatile\.)?shared\.(?:(v2|v4)\.)?([bfsu])(8|16|32|64)\s+(.*);\s*(?://.*)?$"
)
ADDRESS = re.compile(r"\[([^\]]+)\]")


def split_address(text: str) -> tuple[str | None, int]:
    m = re.fullmatch(r"\s*([^+\s]+)\s*(?:\+\s*(-?\d+))?\s*", text)
    base, off = m[1], int(m[2] or 0)
    return (None, off) if base == NAME else (base, off)


def function(lines: list[str]) -> list[str]:
    if not any(NAME in x or ".shared" in x for x in lines):
        return lines
    out, count, held = [], 0, False

    def fresh() -> int:
        nonlocal count
        count += 1
        return count

    for line in lines:
        m = re.match(r"\s*//HERE (\S+) (\S+) (\S+)", line)
        if m:
            out += [f"\tmov.b64 %hb0, {m[1]};", f"\tmov.b32 %hn0, {m[2]};"]
            held = True
            continue
        if line.lstrip().startswith(".shared"):
            continue
        m = ACCESS.match(line)
        if not m:
            if ".shared" in line:
                sys.exit(f"left a shared access: {line}")
            out.append(line.replace(NAME, "0") if NAME in line else line)
            continue
        if m[2]:
            sys.exit(f"predicated access: {line}")
        if not held:
            sys.exit(f"access before the world is named: {line}")
        op, vec, kind, bits, rest = m[3], int((m[4] or "v1")[1:]), m[5], int(m[6]), m[7]
        base, off = split_address(ADDRESS.search(rest)[1])
        value = (rest[: rest.index("[")] if op == "ld" else rest[rest.index("]") + 1 :]).strip().strip(",").strip()
        values = [v.strip() for v in value.strip("{}").split(",")]
        assert len(values) == vec, line

        def place(at: int) -> str:
            """emit the address of the four or fewer bytes at offset `at` and return its register"""
            k = fresh()
            if base is None:
                out.append(f"\tmad.wide.u32 %hb{k}, %hn0, {(off + at) & ~3}, %hb0;")
                return f"%hb{k}+{(off + at) & 3}"
            out.append(f"\tcvt.u32.u64 %hn{k}, {base};")
            if off + at:
                out.append(f"\tadd.s32 %hn{k}, %hn{k}, {off + at};")
            if bits >= 32:
                out.append(f"\tmad.wide.u32 %hb{k}, %hn{k}, %hn0, %hb0;")
                return f"%hb{k}"
            j = fresh()
            out.append(f"\tand.b32 %hn{j}, %hn{k}, -4;")
            out.append(f"\tand.b32 %hn{k}, %hn{k}, 3;")
            out.append(f"\tmad.wide.u32 %hb{j}, %hn{j}, %hn0, %hb0;")
            out.append(f"\tcvt.u64.u32 %hb{k}, %hn{k};")
            out.append(f"\tadd.s64 %hb{j}, %hb{j}, %hb{k};")
            return f"%hb{j}"

        # a wide load may overwrite its own address register, so addresses all come first
        width = bits // 8
        if bits == 64:
            where = [(place(width * q), place(width * q + 4)) for q in range(vec)]
            for v, (low, high) in zip(values, where):
                a, b = fresh(), fresh()
                if op == "ld":
                    out += [
                        f"\tld.global.b32 %hn{a}, [{low}];",
                        f"\tld.global.b32 %hn{b}, [{high}];",
                        f"\tmov.b64 {v}, {{%hn{a}, %hn{b}}};",
                    ]
                else:
                    out += [
                        f"\tmov.b64 {{%hn{a}, %hn{b}}}, {v};",
                        f"\tst.global.b32 [{low}], %hn{a};",
                        f"\tst.global.b32 [{high}], %hn{b};",
                    ]
            continue
        where = [place(width * q) for q in range(vec)]
        for v, at in zip(values, where):
            out.append(
                f"\tld.global.{kind}{bits} {v}, [{at}];" if op == "ld" else f"\tst.global.{kind}{bits} [{at}], {v};"
            )
    brace = next(k for k, x in enumerate(out) if x.startswith("{"))
    return out[: brace + 1] + [f"\t.reg .b64 %hb<{count + 1}>;", f"\t.reg .b32 %hn<{count + 1}>;"] + out[brace + 1 :]


def main() -> None:
    lines = open(sys.argv[1]).read().split("\n")
    out, body = [], None
    for line in lines:
        if body is not None:
            body.append(line)
            if line.startswith("}"):
                out += function(body)
                body = None
        elif re.match(r"\.(visible|weak)?\s*\.?(entry|func)|\.(entry|func)", line) and not line.rstrip().endswith(";"):
            body = [line]
        elif NAME in line and ".shared" in line:
            continue
        else:
            out.append(line)
    text = "\n".join(out)
    if NAME in text or ".shared" in text:
        sys.exit("some use of the world variable was not rewritten")
    open(sys.argv[2], "w").write(text)


main()
