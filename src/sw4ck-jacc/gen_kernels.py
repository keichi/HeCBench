#!/usr/bin/env python3
"""Generate kernels.jl from ../sw4ck-cuda/kernel{1..5}.cpp.

The C macros of curvilinear4sg.h are expanded textually, as cpp does, with
integer literals in index arguments made Int32. Statements are emitted one
per line; `{ }` blocks become `let ... end`, declarations become `local`.
Run: python3 gen_kernels.py > kernels.jl
"""
import os
import re
import sys

SRC = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "sw4ck-cuda")

# name -> (params, Julia template); templates mirror curvilinear4sg.h.
MACROS = {
    "mu": ("i j k", "a_mu[base + (i) + ni * (j) + nij * (k) + 1]"),
    "la": ("i j k", "a_lambda[base + (i) + ni * (j) + nij * (k) + 1]"),
    "jac": ("i j k", "a_jac[base + (i) + ni * (j) + nij * (k) + 1]"),
    "u": ("c i j k", "a_u[base3 + (i) + ni * (j) + nij * (k) + nijk * (c) + 1]"),
    "lu": ("c i j k", "a_lu[base3 + (i) + ni * (j) + nij * (k) + nijk * (c) + 1]"),
    "met": ("c i j k", "a_met[base4 + (i) + ni * (j) + nij * (k) + nijk * (c) + 1]"),
    "strx": ("i", "a_strx[i - ifirst0 + 1]"),
    "stry": ("j", "a_stry[j - jfirst0 + 1]"),
    "acof": ("i j k", "a_acof[(i - 1i32) + 6i32 * (j - 1i32) + 48i32 * (k - 1i32) + 1]"),
    "bope": ("i j", "a_bope[i - 1i32 + 6i32 * (j - 1i32) + 1]"),
    "ghcof": ("i", "a_ghcof[i - 1i32 + 1]"),
    "acof_no_gp": ("i j k", "a_acof_no_gp[(i - 1i32) + 6i32 * (j - 1i32) + 48i32 * (k - 1i32) + 1]"),
    "ghcof_no_gp": ("i", "a_ghcof_no_gp[i - 1i32 + 1]"),
}
MACRO_RE = re.compile(r"\b(" + "|".join(sorted(MACROS, key=len, reverse=True)) + r")\s*\(")


def i32(s):
    return re.sub(r"(?<![\w.])(\d+)(?![\w.])", r"\1i32", s)


def split_args(s, start):
    """Parse a parenthesised argument list starting after '(' at `start`."""
    depth, args, cur, p = 0, [], "", start
    while True:
        ch = s[p]
        if ch == "(":
            depth += 1
        elif ch == ")":
            if depth == 0:
                args.append(cur)
                return args, p + 1
            depth -= 1
        elif ch == "," and depth == 0:
            args.append(cur)
            cur = ""
            p += 1
            continue
        cur += ch
        p += 1


def expand(s):
    out, p = "", 0
    while True:
        m = MACRO_RE.search(s, p)
        if not m:
            return out + s[p:]
        out += s[p:m.start()]
        args, p = split_args(s, m.end())
        params, tmpl = MACROS[m.group(1)]
        params = params.split()
        assert len(args) == len(params), (m.group(1), args)
        sub = {k: i32(expand(a).strip()) for k, a in zip(params, args)}
        # Single-letter parameter names, substituted as whole words like cpp.
        out += re.sub(r"\b(" + "|".join(params) + r")\b",
                      lambda mm: sub[mm.group(1)], tmpl)


def floatlit(e):
    return e + ".0" if re.fullmatch(r"\d+", e) else e


FOR_RE = re.compile(r"for\s*\(\s*int\s+(\w+)\s*=\s*([^;]+);\s*(\w+)\s*<=\s*([^;]+);\s*\w+\+\+\s*\)\s*\{")


def translate(body, indent):
    lines, p, depth = [], 0, indent
    while p < len(body):
        ch = body[p]
        if ch.isspace():
            p += 1
            continue
        m = FOR_RE.match(body, p)
        if m:
            v, a, v2, b = m.groups()
            assert v == v2
            lines.append("    " * depth + f"for {v} in {i32(a.strip())}:{i32(b.strip())}")
            depth += 1
            p = m.end()
            continue
        if ch == "{":
            lines.append("    " * depth + "let")
            depth += 1
            p += 1
            continue
        if ch == "}":
            depth -= 1
            lines.append("    " * depth + "end")
            p += 1
            continue
        q = body.index(";", p)
        stmt = " ".join(body[p:q].split())
        p = q + 1
        m = re.match(r"float_sw4\s+(.*)$", stmt)
        if m:
            decl = m.group(1)
            if "=" in decl:
                parts = [decl] if "(" in decl else decl.split(",")
                for part in parts:
                    name, expr = part.split("=", 1)
                    lines.append("    " * depth + f"local {name.strip()} = {floatlit(expand(expr).strip())}")
            else:
                # Uninitialised in C; zero here (always assigned before use).
                for name in decl.split(","):
                    lines.append("    " * depth + f"local {name.strip()} = 0.0")
            continue
        m = re.match(r"(\w+) = (\d+)$", stmt)
        if m:  # keep float_sw4 variables Float64 (C converts the int literal)
            stmt = f"{m.group(1)} = {floatlit(m.group(2))}"
        lines.append("    " * depth + expand(stmt))
    assert depth == indent
    return lines


def kernel(n):
    src = open(os.path.join(SRC, f"kernel{n}.cpp")).read()
    src = re.sub(r"/\*.*?\*/", "", src, flags=re.S)
    src = re.sub(r"//[^\n]*", "", src)
    m = re.search(r"if \(\(i < N0\) && \(j < N1\) && \(k < N2\)\) \{", src)
    p, depth = m.end(), 1
    q = p
    while depth:
        depth += {"{": 1, "}": -1}.get(src[q], 0)
        q += 1
    body = src[p:q - 1]
    nk = ", nk" if n == 5 else ""
    out = [f"@inline function kernel{n}(idx, start0, N0, start1, N1, start2, N2,",
           f"        ifirst, ilast, jfirst, jlast, kfirst, klast{nk}, a1, sgn,",
           "        a_u, a_mu, a_lambda, a_met, a_jac, a_lu,",
           "        a_acof, a_bope, a_ghcof, a_acof_no_gp, a_ghcof_no_gp, a_strx, a_stry)",
           "    t, i0 = divrem((idx - 1) % Int32, N0 - start0)",
           "    k0, j0 = divrem(t, N1 - start1)",
           "    i = start0 + i0",
           "    j = start1 + j0",
           "    k = start2 + k0",
           "    ni = ilast - ifirst + 1i32",
           "    nij = ni * (jlast - jfirst + 1i32)",
           "    nijk = nij * (klast - kfirst + 1i32)",
           "    base = -(ifirst + ni * jfirst + nij * kfirst)",
           "    base3 = base - nijk",
           "    base4 = base - nijk",
           "    ifirst0 = ifirst",
           "    jfirst0 = jfirst",
           "    @inbounds if (i < N0) && (j < N1) && (k < N2)"]
    out += translate(body, 2)
    out += ["    end", "    return nothing", "end", ""]
    return "\n".join(out)


print("# Generated by gen_kernels.py from ../sw4ck-cuda/kernel{1..5}.cpp; do not edit.")
print()
for n in range(1, 6):
    print(kernel(n))
