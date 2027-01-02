#!/usr/bin/env python3
"""write recs/native.hpp and recs/Offsets.cs from recs/native.json, a filled-in copy of native.example.json"""
import json
import os

os.chdir(os.path.dirname(os.path.abspath(__file__)) + "/../recs")
with open("native.json") as f:
    native = json.load(f)
at = native["at"]
if any(n is None for v in (native["functions"], *at.values()) for n in v.values()):
    raise SystemExit("recs/native.json still has blank values: fill in every null")
groups = {g: v for g, v in at.items() if not any(k.isdigit() for k in v)}
with open("native.hpp", "w") as f:
    f.write("#pragma once\n\n#include <cstddef>\n\n// potentially memory offsets\nnamespace native {\n")
    for g, v in groups.items():
        f.write(f"namespace {g} {{\n" + "".join(f"constexpr std::size_t {k} = {n:#x};\n" for k, n in v.items()) + "}\n")
    f.write("}\n")


def camel(s):
    return "".join(p.title() for p in s.split("_"))


with open("Offsets.cs", "w") as f:
    f.write("namespace Goi\n{\n    // potentially memory offsets\n    static class Offsets\n    {\n")
    for g in ("rigidbody", "body", "time"):
        for k, n in groups[g].items():
            f.write(f"        internal const int {camel(g)}{camel(k)} = {n:#x};\n")
    f.write(f"        internal const long TimeManager = {native['functions']['time_manager']:#x};\n")
    f.write("    }\n}\n")
