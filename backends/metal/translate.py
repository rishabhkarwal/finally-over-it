"""flatten the shared C++ source and rewrite it as Metal: thread qualifiers, software doubles, small vectors by value"""

import os
import re
import struct
import subprocess
import sys

ROOT = "backends/metal/unit.cpp"
KEEP = ("backends/metal/", "backends/common/", "sim/", "third_party/", "build/narrow_src/", "./")
SMALL = {"b2Vec2", "b2Vec3", "b2Rot", "b2Transform", "b2Mat22", "b2Mat33", "b2AABB", "b2Sweep"}
# where references and pointers to each type point; every other type lives in thread memory
SPACE = {
    name: "device"
    for name in (
        "b2Shape b2PolygonShape b2CircleShape ProxyInfo TerrainNode FrameCollider "
        "World WBody WContact b2Manifold b2ManifoldPoint Frame Entry Record Script Move Chain Local PlayerControl Curve CurveCache Parent "
        "FJoint H RoutePoint HubAnimation Breath"
    ).split()
}
SPACE |= {name: "constant" for name in "Level FrameLevel LevelBody ScriptInfo ChainJoint".split()}
STD = {"b2BlockAllocator"}
TOKEN = re.compile(
    r"\s+|0[xX][0-9a-fA-F]*\.[0-9a-fA-F]*[pP][+-]?\d+[fF]?|#[^\n]*|"
    r'"(?:\\.|[^"\\])*"|\'(?:\\.|[^\'\\])*\'|0[xX][0-9a-fA-F]+[uUlL]*|'
    r"(?:\d+\.\d*|\.\d+|\d+(?=[eE]))(?:[eE][+-]?\d+)?[fFlL]?|\d+[uUlL]*|"
    r"[A-Za-z_]\w*|::|&&|\|\||->|<<=|>>=|<<|[-+*/%&|^<>=!]=|\+\+|--|.",
    re.S,
)


# what Metal lacks or names differently, as (pattern, replacement); each must match
FIX = [
    (r"f\.cursor\.saved\.Set\(", "f.cursor.saved = b2Vec2("),
    (
        r"manifold->(\w+)\.(Normalize\(\)|SetZero\(\)|Set\([^;]*\));",
        r"{ b2Vec2 v_ = manifold->\1; v_.\2; manifold->\1 = v_; }",
    ),
    (r"const Key (\*k = cv\.keys|&\w+ = cv\.keys)", r"const device Key \1"),
    (r"r\.relative\.Set\(", "r.relative = b2Vec2("),
    (r"const b2AABB &own\b", "const device b2AABB &own"),
    (r"\bjoint_fits\(int k, const FJoint &j\)", "joint_fits(int k, FJoint j)"),
    (r"\bunpack_joint\(World &w, int k, const FJoint &f\)", "unpack_joint(World &w, int k, FJoint f)"),
    (r"w\.b\[k\]\.force\.SetZero\(\)", "w.b[k].force = b2Vec2(0.0f, 0.0f)"),
    (r"b\.xf\.q\.Set\(b\.a\), b\.xf\.p\.Set\(x, y\)", "b.xf.q = b2Rot(b.a), b.xf.p = b2Vec2(x, y)"),
    (r"j\.impulse\.SetZero\(\)", "j.impulse = b2Vec3(0.0f, 0.0f, 0.0f)"),
    (r"w\.fat\[k\]\.Contains\(box\)", "b2AABB(w.fat[k]).Contains(box)"),
    (r"const float \*(k = a\.key|s = breath\.v)", r"const device float *\1"),
    (r"const (goi::)?Vec2 \*caught", r"const device \1Vec2 *caught"),
    (r"const float32 \*m = slide", "const constant float32 *m = slide"),
    (r"CJoint j\[S::J\];", "CJoint j[S::J ? S::J : 1];"),
    (r"inline b2(Circle|Polygon)Shape::b2\w+\(\)\s*\{[^}]*\}", ""),
    (r"\bb2(Circle|Polygon)Shape\(\);", ""),
    (r"\bvertex\b", "vertex_"),
    (r"\bconstant\(", "hold_constant("),
    (r"\bkernel\(", "atan_kernel("),
    (r"\bhalf\b", "half_length"),
    (r"b2Shape\* Clone[^;]*;", ""),
    (r"\b__builtin_huge_valf\(\)", "INFINITY"),
    (r"struct Hierarchy \{[^}]*\};", ""),
    (r"case b2Shape::e_chain:.*?break;\s*case b2Shape::e_edge:.*?break;", ""),
    (r"const b2Vec2\* m_vertices;", "const device b2Vec2* m_vertices;"),
    (r"const b2Vec2 \*v = circle", "const device b2Vec2 *v = circle"),
    (r"const b2Vec2 ?\* ?(\w+) = (\w+->m_)", r"const device b2Vec2* \1 = \2"),
    (r"\b(u?)int(8|16)\b", lambda m: m[1] + {"8": "char", "16": "short"}[m[2]]),
    (r"typedef (un)?signed (char|short) \w+;", ""),
    (r"constexpr double from_bits\(uint64_t bits\) \{[^}]*\}", ""),
    (r"\bfrom_bits\((0x\w+|row\[\d\])\)", r"double(\1, true)"),
    (r"const uint64_t \*row", "const constant uint64_t *row"),
    (r"void\* b2Alloc[^;]*;|void b2Free[^;]*;|void b2Log[^;]*;", ""),
    (r"const char \*shapes\b", "const device char *shapes"),
    (r"const uint32 \*collide;", "const device uint32 *collide;"),
    (r"const ushort \*collider;", "const device ushort *collider;"),
    (r"const float32 \*craneX;", "const device float32 *craneX;"),
    (r"reinterpret_cast<const b2Shape \*>\(((?:lv\.)?shapes)", r"reinterpret_cast<const device b2Shape *>(\1"),
    (r"static_cast<const (b2\w+Shape) ?\*>", r"reinterpret_cast<const device \1 *>"),
    (
        r"class (b2\w+Shape) : public b2Shape\s*\{\s*public:",
        r"class \1 { public: enum Type { e_circle = 0, e_edge = 1, e_polygon = 2, e_chain = 3 }; "
        r"ulong vtable_; Type m_type; float32 m_radius;",
    ),
    (r"class b2Shape\s*\{\s*public:", "class b2Shape { public: ulong vtable_;"),
    (r"const b2Vec2 b2Vec2_zero\([^;]*;", ""),
]


def flatten() -> str:
    """preprocess, keeping only the project's own lines"""
    out = subprocess.run(
        [
            "clang++",
            "-std=c++20",
            "-E",
            "-D__METAL_PORT__",
            "-DNDEBUG",
            *os.environ.get("DEFS", "").split(),
            "-Isim",
            "-Ibackends/common",
            "-Ithird_party/box2d",
            "-Ibuild",
            ROOT,
        ],
        check=True,
        capture_output=True,
        text=True,
    ).stdout
    keep, lines = False, []
    for line in out.splitlines():
        m = re.match(r'# \d+ "([^"]*)"', line)
        if m:
            keep = m[1].startswith(KEEP) and not m[1].startswith("/")
        elif keep and line.strip() and not line.startswith("#pragma once"):
            lines.append(line)
    return "\n".join(lines) + "\n"


def drop_class(text: str, name: str) -> str:
    """remove a class and every member it defines outside itself"""
    text = drop_block(text, rf"\b(class|struct) {name}\b[^;{{(]*\{{")
    while m := re.search(rf"[^;{{}}]*\b{name}::~?\w+\s*\([^;{{}}]*\{{", text):
        text = drop_block(text, re.escape(m[0]))
    return text


def drop_block(text: str, start: str) -> str:
    """remove the declaration that starts at a regex, up to its matching brace"""
    m = re.search(start, text)
    if not m:
        sys.exit(f"nothing to drop: {start}")
    i = text.index("{", m.end() - 1)
    depth, k = 0, i
    while True:
        depth += {"{": 1, "}": -1}.get(text[k], 0)
        k += 1
        if not depth:
            break
    if text[k : k + 1] == ";":
        k += 1
    return text[: m.start()] + text[k:]


def scope_owner(scope: list, head: list) -> str:
    """the class whose method the declaration in `head` is; empty for constructors, statics and free functions"""
    if "static" in head or ":" in head or "(" not in head or "=" in head[: head.index("(")]:
        return ""
    if scope and scope[-1][0] == "type":
        return scope[-1][2]
    at = head.index("(")
    if (not scope or scope[-1][0] == "namespace") and "::" in head[:at]:
        k = len(head[:at]) - 1 - head[:at][::-1].index("::")
        return "" if head[k - 1] in ("mstd", "goi", "mono") else head[k - 1]
    return ""


def translate(text: str) -> str:
    text = re.sub(r"\bstd::", "mstd::", text)
    text = re.sub(r"\bvirtual\s+~\w+\(\)\s*\{\s*\}", "", text)
    text = re.sub(r"\bvirtual\s+", "", text)
    text = re.sub(r"(\))(\s*const)?\s*=\s*0\s*;", r"\1\2;", text)
    text = re.sub(r"\bstatic_cast<(?:const )?void \*>\(", "(", text)
    text = re.sub(r"\bextern[^;{]*;", "", text)
    for pattern, new in FIX:
        text, count = re.subn(pattern, new, text, flags=re.S)
        if not count:
            sys.exit(f"nothing matches: {pattern}")
    toks = [t for t in TOKEN.findall(text)]
    types = {
        "float32",
        "float64",
        "int",
        "char",
        "bool",
        "float",
        "double",
        "unsigned",
        "auto",
        "void",
        "short",
        "long",
        "uint32_t",
        "uint64_t",
        "int32_t",
        "uint8_t",
        "size_t",
    }
    code = [t for t in toks if not t.isspace()]
    for a, b in zip(code, code[1:]):
        if a in ("struct", "class", "enum", "union", "typename", "using") and re.match(r"[A-Za-z_]", b):
            types.add(b)
    types |= set(re.findall(r"\btypedef[^;]*?(\w+)\s*;", text))
    types -= {"namespace", "class"}
    out, scope, paren = [], [], 0
    head = []  # tokens since the last ; { or } at this level

    def before(k: int) -> int:
        """index of the previous token that is not a space"""
        k -= 1
        while k >= 0 and toks[k].isspace():
            k -= 1
        return k

    def after(k: int) -> int:
        k += 1
        while k < len(toks) and toks[k].isspace():
            k += 1
        return k

    def base_type(k: int):
        """the type name a declarator at k applies to, and its first token's index, or None"""
        p = before(k)
        if toks[p] == "const":
            p = before(p)
        if toks[p] == ">":
            depth = 1
            while depth:
                p = before(p)
                depth += {">": 1, "<": -1}.get(toks[p], 0)
                if toks[p] in ";{}":
                    return None
            p = before(p)
        return (toks[p], p) if toks[p] in types else None

    k = 0
    while k < len(toks):
        t = toks[k]
        if t.isspace():
            out.append(t)
            k += 1
            continue
        if t.startswith("#"):
            out.append(t)
            k += 1
            continue
        if t in "&*" or t == "&&":
            base = base_type(k)
            nxt = toks[after(k)]
            if base and (re.match(r"[A-Za-z_]", nxt) or nxt in (")", ",", ">", "*", "&", "(", "...")):
                name, p = base
                q = before(p)
                while toks[q] == "::":
                    q = before(before(q))
                if toks[q] in ("=", "return", "+", "-", "/", "device", "constant", "thread"):
                    out.append(t)
                    k += 1
                    continue
                is_const = toks[q] == "const" or toks[before(k)] == "const"
                if (
                    t == "&"
                    and is_const
                    and name in SMALL
                    and (paren and nxt != ">" or toks[after(after(k))] in ("(", "::"))
                ):
                    k += 1
                    out.append(" ")
                    continue
                space = SPACE.get(name, "thread")
                out.append(f" {space} {t}")
                k += 1
                continue
        if re.fullmatch(r"(?:\d+\.\d*|\.\d+|\d+)(?:[eE][+-]?\d+)?", t) and not t.isdigit():
            bits = struct.unpack("<Q", struct.pack("<d", float(t)))[0]
            out.append(f"f64(0x{bits:016x}ul, true)")
            k += 1
            continue
        if re.fullmatch(r"(0[xX][0-9a-fA-F]+|\d+)[uU]?[lL][lL][uU]?", t):
            t = re.sub(r"[uUlL]+$", "", t) + ("ul" if re.search("[uU]", t) else "l")
        if t == "double":
            t = "f64"
        if t == "(":
            paren += 1
        elif t == ")":
            paren -= 1
            nxt = after(k)
            const = toks[nxt] == "const"
            method = not paren and scope_owner(scope, head)
            if method and (toks[after(nxt)] if const else toks[nxt]) in ("{", ";", ":"):
                out.append(") " + ("const " if const else "") + SPACE.get(method, "thread"))
                head.append(")")
                k = nxt + 1 if const else k + 1
                continue
        if t == "{":
            joined = " ".join(head)
            kind = (
                "type"
                if re.search(r"\b(struct|class|union|enum)\b", joined) and "(" not in joined
                else "namespace"
                if "namespace" in head
                else "code"
            )
            owner = re.search(r"\b(?:struct|class|union) (\w+)", re.sub(r"template < .*? >", "", joined))
            scope.append((kind, paren, owner[1] if owner else ""))
            paren = 0
            head = []
        elif t == "}":
            paren = scope.pop()[1]
            head = []
        elif t == ";":
            head = []
        else:
            head.append(t)
        if (
            t == "constexpr"
            and not paren
            or t == "const"
            and len(head) == 1
            and (not scope or scope[-1][0] == "namespace")
        ):
            # an object becomes a program constant; a function keeps the word
            j, line = k, ""
            while toks[j] not in "=({;":
                line += toks[j]
                j = after(j)
            here = scope[-1][0] if scope else "namespace"
            if toks[j] != "(" and here != "code":
                t = "constexpr constant" if t == "constexpr" else "constant"
        out.append(t)
        k += 1
    return "".join(out)


if __name__ == "__main__":
    source = flatten()
    for start in open("backends/metal/drop.txt").read().splitlines():
        source = drop_class(source, start)
    source = drop_block(source, r"template <int KIND> inline void narrow\([^{]*\{")
    for loader in (
        r"inline std::vector<HubAnimation> load_animation\([^{]*\{",
        r"inline std::vector<Breath> breath_table\([^{]*\{",
    ):
        source = drop_block(source, loader)
    body = translate(source)
    open(sys.argv[1], "w").write(
        open("backends/metal/prelude.metal").read() + body + "".join(open(f).read() for f in sys.argv[2:])
    )
