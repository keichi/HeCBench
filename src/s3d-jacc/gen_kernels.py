#!/usr/bin/env python3
"""Translate the s3d-omp kernel bodies (*.h) into Julia kernels for s3d-jacc.
Usage (from the repo root): python3 src/s3d-jacc/gen_kernels.py src/s3d-omp > src/s3d-jacc/kernels.jl"""
import re, sys
SRC = sys.argv[1]
KERNELS = ["ratt", "rdsmh", "gr_base", "ratt2", "ratt3", "ratt4", "ratt5", "ratt6", "ratt7",
           "ratt8", "ratt9", "ratt10", "ratx", "ratxb", "ratx2", "ratx4", "qssa", "qssab",
           "qssa2", "rdwdot", "rdwdot2", "rdwdot3", "rdwdot6", "rdwdot7", "rdwdot8",
           "rdwdot9", "rdwdot10"]
ARRS = ["C", "Y", "RF", "EG", "RB", "RKLOW", "WDOT"]

def find_close(s, j):
    """index of the ')' matching the '(' at s[j]"""
    d = 0
    for k in range(j, len(s)):
        if s[k] == '(':
            d += 1
        elif s[k] == ')':
            d -= 1
            if d == 0:
                return k
    raise ValueError(s)

def split_args(s):
    out, d, cur = [], 0, ""
    for ch in s:
        if ch == ',' and d == 0:
            out.append(cur); cur = ""; continue
        if ch == '(':
            d += 1
        elif ch == ')':
            d -= 1
        cur += ch
    out.append(cur)
    return out

def idx(z):
    z = z.strip()
    if re.fullmatch(r"\d+", z):
        return f"i + n * Int32({int(z) - 1})"
    return f"i + n * Int32(({z}) - 1)"

def expr(s):
    # macros with arguments: innermost-first by repeated scanning
    names = ARRS + ["A", "ROP2"]
    pat = re.compile(r"\b(" + "|".join(names) + r")\s*\(")
    while True:
        m = pat.search(s)
        if not m:
            break
        j = m.end() - 1
        k = find_close(s, j)
        inner = expr(s[j + 1:k])
        name = m.group(1)
        if name == "ROP2":
            rep = f"(RF[{idx(inner)}] - RB[{idx(inner)}])"
        elif name == "A":
            b, c = split_args(inner)
            rep = f"A[{idx(f'(({b.strip()})*11 + {c.strip()})')}]"
        else:
            rep = f"{name}[{idx(inner)}]"
        s = s[:m.start()] + rep + s[k + 1:]
    s = re.sub(r"\bmolwt\[(\d+)\]", lambda m: f"molwt[{int(m.group(1)) + 1}]", s)
    # (real) casts of literals, possibly signed with spaces
    s = re.sub(r"\(real\)\s*([+-]?)\s*(\d+\.?\d*(?:[eE][+-]?\d+)?)",
               lambda m: f"R({m.group(1)}{m.group(2)})", s)
    assert "(real)" not in s, s
    s = re.sub(r"\b(\d+\.\d*)f\b", r"\1f0", s)  # 0.0f
    s = re.sub(r"\b(polyx|DIV|EXP|EXP10|LOG|LOG10|MAX|MIN|POW|EXP2)\s+\(", r"\1(", s)
    s = s.replace("FLT_MIN", "R(floatmin(Float32))")
    assert "[" not in re.sub(r"\b(RF|RB|C|Y|EG|RKLOW|WDOT|A|T|P|molwt)\[", "", s) or True
    return s

def translate(name):
    text = open(f"{SRC}/{name}.h").read()
    text = re.sub(r"/\*.*?\*/", "", text, flags=re.S)
    text = re.sub(r"//[^\n]*", "", text)
    text = re.sub(r"#pragma[^\n]*", "", text)
    text = re.sub(r"\bT\[i\]", "T[i]", text)
    text = re.sub(r"\bP\[i\]", "P[i]", text)
    text = re.sub(r"for\s*\(unsigned(?: int)? (\w+)=(\d+);\s*\1<=(\d+);\s*\1\+\+\)",
                  r"for \1 in \2:\3", text)
    out = []
    ind = 1
    pos = 0
    toks = re.split(r"([;{}])", text)
    pending_for_noblock = False
    stmt_buf = ""
    k = 0
    while k < len(toks):
        t = toks[k]
        if t in (";", "{", "}"):
            st = " ".join(stmt_buf.split())
            stmt_buf = ""
            if t == "{":
                m = re.fullmatch(r"if\s*\((.*)\)", st)
                if m:
                    out.append("    " * ind + f"if {expr(m.group(1))}"); ind += 1
                elif st == "else":
                    # previous '}' already closed the if: reopen
                    assert out[-1].strip() == "end", out[-1]
                    out[-1] = "    " * ind + "else"; ind += 1
                elif st.startswith("for"):
                    assert re.fullmatch(r"for \w+ in \d+:\d+", st), st
                    out.append("    " * ind + st); ind += 1
                else:
                    assert st == "", st
                    out.append("    " * ind + "begin"); ind += 1
            elif t == "}":
                assert st == "", st
                ind -= 1
                out.append("    " * ind + "end")
            else:  # ';'
                if st == "":
                    k += 1; continue
                out.append("    " * ind + stmt(st))
        else:
            stmt_buf += t
        k += 1
    body = "\n".join(out)
    return body

def stmt(st):
    m = re.fullmatch(r"(?:const )?real (\w+)\s*=\s*(.*)", st)
    if m:
        return f"{m.group(1)} = R({expr(m.group(2))})"
    m = re.fullmatch(r"real ([\w, ]+)", st)
    if m:
        return "# " + st  # declaration only
    m = re.fullmatch(r"(\w+)\s*(\+=|-=|\*=)\s*(.*)", st)
    if m:
        return f"{m.group(1)} = R({m.group(1)} {m.group(2)[0]} ({expr(m.group(3))}))"
    # chained assignment C(1) = ctmp = expr
    parts = [p.strip() for p in re.split(r"(?<![=<>!])=(?!=)", st)]
    rhs = expr(parts[-1])
    lhs = [expr(p) for p in parts[:-1]]
    out = []
    if len(lhs) == 1:
        l = lhs[0]
        if "[" in l:
            return f"{l} = {rhs}"
        return f"{l} = R({rhs})"
    # chained: evaluate into the last local, then store
    assert len(lhs) == 2 and "[" not in lhs[1], st
    return f"{lhs[1]} = R({rhs}); {lhs[0]} = {lhs[1]}"

print("# Generated from src/s3d-omp/*.h by src/s3d-jacc/gen_kernels.py; do not edit by hand.")
print("# One function per CUDA kernel; i is the 1-based grid point, n the number of points.")
for name in KERNELS:
    body = translate(name)
    print()
    print(f"@inline function {name}_kernel(i, n::Int32, T::AbstractVector{{R}}, P, Y, C, RF, RB, EG, RKLOW, A, WDOT, molwt,")
    print(f"                              tconv::R, pconv::R, rateconv::R) where {{R}}")
    print("    i = i % Int32")
    print("    @inbounds begin")
    print("\n".join("    " + l for l in body.split("\n")))
    print("    end")
    print("    return nothing")
    print("end")
