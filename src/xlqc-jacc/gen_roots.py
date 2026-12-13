#!/usr/bin/env python3
"""Generate roots.jl (Rys quadrature roots/weights) from xlqc-cuda's cuda_rys_{dp,sp}.cu.

The C functions cuda_Root123/Root4/Root5 are translated statement by statement.
C locals become typed Julia locals (`x::T = ...`), so assignments round to
float or double exactly as in C; float literals with an `f` suffix become
Float32 literals, other literals stay Float64 (C promotion rules carry over).
Each function returns (roots, weights) as two NTuple{5,T} (unused slots 0).
Usage: python3 gen_roots.py  (writes roots.jl next to this script)
"""
import os
import re

HERE = os.path.dirname(os.path.abspath(__file__))
CUDA = os.path.join(HERE, "..", "xlqc-cuda")


def extract(src, name):
    m = re.search(r"__device__ void " + name + r"\(([^)]*)\)\s*\{", src)
    start = m.end()
    depth = 1
    i = start
    while depth:
        if src[i] == "{":
            depth += 1
        elif src[i] == "}":
            depth -= 1
        i += 1
    return src[start:i - 1]


def tokenize(body):
    body = re.sub(r"/\*.*?\*/", " ", body, flags=re.S)
    body = re.sub(r"//[^\n]*", " ", body)
    return re.findall(r"[A-Za-z_][A-Za-z_0-9]*|[0-9.]+(?:[Ee][+-]?[0-9]+)?f?|==|<=|>=|!=|&&|\|\||\S", body)


def conv_literal(tok):
    m = re.fullmatch(r"([0-9.]+)(?:[Ee]([+-]?[0-9]+))?(f?)", tok)
    if not m or not re.search(r"[0-9]", tok):
        return tok
    mant, exp, f = m.groups()
    if mant.endswith("."):
        mant += "0"
    if mant.startswith("."):
        mant = "0" + mant
    if f:
        return mant + "f" + (exp if exp else "0")
    if exp is not None:
        return mant + "e" + exp
    return mant


FUNCS = {"exp": "exp", "expf": "exp", "sqrt": "sqrt", "sqrtf": "sqrt", "pow": "cpow", "powf": "cpow"}


def expr(toks):
    out = []
    for t in toks:
        if t in FUNCS:
            out.append(FUNCS[t])
        elif re.match(r"[0-9.]", t):
            out.append(conv_literal(t))
        else:
            out.append(t)
    s = " ".join(out)
    s = s.replace("( ", "(").replace(" )", ")").replace(" ,", ",")
    s = re.sub(r"([A-Za-z_0-9]) \(", r"\1(", s)  # Julia rejects a space before call parentheses
    return s


class Parser:
    def __init__(self, toks, T):
        self.t = toks
        self.i = 0
        self.T = T
        self.lines = []
        self.decls = set()

    def peek(self):
        return self.t[self.i] if self.i < len(self.t) else None

    def take(self, x=None):
        tok = self.t[self.i]
        if x is not None:
            assert tok == x, (tok, x, self.t[self.i - 5:self.i + 5])
        self.i += 1
        return tok

    def paren(self):
        self.take("(")
        depth = 1
        toks = []
        while True:
            tok = self.take()
            if tok == "(":
                depth += 1
            elif tok == ")":
                depth -= 1
                if depth == 0:
                    return toks
            toks.append(tok)

    def emit(self, ind, s):
        self.lines.append("    " * ind + s)

    def stmt(self, ind):
        tok = self.peek()
        if tok == "{":
            self.take("{")
            while self.peek() != "}":
                self.stmt(ind)
            self.take("}")
        elif tok == "if":
            self.take("if")
            self.emit(ind, "if " + expr(self.paren()))
            self.stmt(ind + 1)
            while self.peek() == "else":
                self.take("else")
                if self.peek() == "if":
                    self.take("if")
                    self.emit(ind, "elseif " + expr(self.paren()))
                    self.stmt(ind + 1)
                else:
                    self.emit(ind, "else")
                    self.stmt(ind + 1)
                    break
            self.emit(ind, "end")
        elif tok == "return":
            self.take("return")
            self.take(";")
        elif tok in ("float", "double"):
            self.take()
            toks = []
            while self.peek() != ";":
                toks.append(self.take())
            self.take(";")
            # split on top-level commas
            parts, cur = [], []
            for x in toks:
                if x == ",":
                    parts.append(cur)
                    cur = []
                else:
                    cur.append(x)
            parts.append(cur)
            for p in parts:
                name = p[0]
                init = expr(p[2:]) if len(p) > 2 else "0"
                self.decls.add(name)
                self.emit(ind, f"{name}::{self.T} = {init}")
        else:
            toks = []
            while self.peek() != ";":
                toks.append(self.take())
            self.take(";")
            if toks[0] in ("roots", "weights"):
                return  # output arrays: returned as tuples instead
            self.emit(ind, expr(toks))


def gen(src, name, jname, T, nout):
    body = extract(src, name)
    p = Parser(tokenize(body), T)
    while p.peek() is not None:
        p.stmt(1)
    sig = "(n::Int32, X::%s)" % T if "123" in name else "(X::%s)" % T
    rt = ", ".join(f"RT{k}" if k <= nout else f"zero({T})" for k in range(1, 6))
    ww = ", ".join(f"WW{k}" if k <= nout else f"zero({T})" for k in range(1, 6))
    lines = [f"@inline function {jname}{sig}"] + p.lines
    lines.append(f"    return ({rt}), ({ww})")
    lines.append("end\n")
    return "\n".join(lines)


def main():
    out = ["# Generated by gen_roots.py from ../xlqc-cuda/cuda_rys_{dp,sp}.cu; do not edit.",
           "# Rys roots/weights; unused slots (n < 5) are zero. In Root123 the slots above n",
           "# hold values the original does not store; callers read only the first n.\n"]
    for fname, T, suf in (("cuda_rys_dp.cu", "Float64", "_dp"), ("cuda_rys_sp.cu", "Float32", "")):
        src = open(os.path.join(CUDA, fname)).read()
        for cname, jn, nout in (("cuda_Root123", "root123", 3), ("cuda_Root4", "root4", 4), ("cuda_Root5", "root5", 5)):
            out.append(gen(src, cname + suf, jn, T, nout))
    open(os.path.join(HERE, "roots.jl"), "w").write("\n".join(out))


if __name__ == "__main__":
    main()
