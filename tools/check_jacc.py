#!/usr/bin/env python3
"""Check a Julia + JACC.jl port against the CUDA build of the same benchmark.

Usage: tools/check_jacc.py NAME [NAME ...] [--preset cuda-sm80] [--args ARG ...]

For each NAME it runs src/NAME-jacc/main.jl and build/<preset>/bin/cuda/NAME
with run arguments and timing regex from --args/--regex, else
src/jacc-common/overrides.json, else src/scripts/benchmarks/subset.json,
and reports:
  - verdict: PASS/FAIL printed by the port (its own verification)
  - the time extracted with the benchmark's regex from subset.json, for both
  - ratio = jacc / cuda (above 2.0 means "needs investigation")
Exit status is non-zero if any port fails, prints no time, or crashes.
"""
import argparse
import json
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "src"
SUBSET = SRC / "scripts" / "benchmarks" / "subset.json"
ENV = SRC / "jacc-common"
OVERRIDES = ENV / "overrides.json"  # where subset.json's regex or args are wrong
SLOW = 2.0


def run(cmd, cwd, timeout):
    try:
        p = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True, timeout=timeout)
    except subprocess.TimeoutExpired:
        return "timeout", ""
    return p.returncode, p.stdout + p.stderr


def verdict(out):
    if re.search(r"\b(FAIL(ED)?|Fail(ure|ed)?|Test failed)\b", out):
        return "FAIL"
    return "PASS" if re.search(r"\b(PASS(ED)?|Passed|Test passed|All tests passed|SUCCESS(FUL)?|Success(ful)?)\b", out) else "-"


def extract(regex, out):
    if regex is None:
        return None
    m = re.findall(regex, out)
    return sum(float(x) for x in m) if m else None


def resolve(name, args_override=None, regex_override=None):
    """(regex, args, overrides entry) from the overrides, then subset.json."""
    meta = json.loads(SUBSET.read_text()).get(name)
    ov = json.loads(OVERRIDES.read_text()).get(name, {}) if OVERRIDES.exists() else {}
    regex = regex_override or ov.get("regex") or (meta[0] if meta else None)
    if args_override is not None:
        args = args_override
    elif "args" in ov:
        args = ov["args"]
    else:
        args = meta[1] if meta and len(meta) > 1 else None
    return regex, args, ov


def check(name, preset, args_override, regex_override, timeout):
    regex, args, ov = resolve(name, args_override, regex_override)
    if args is None:
        print(f"{name}: no run arguments in subset.json; pass --args")
        return False

    jdir = SRC / f"{name}-jacc"
    rc_j, out_j = run(["julia", "-t", "auto", f"--project={ENV}", "main.jl", *args], jdir, timeout)
    cuda_bin = ROOT / "build" / preset / "bin" / "cuda" / name
    rc_c, out_c = (run([str(cuda_bin), *args], SRC / f"{name}-cuda", timeout)
                   if cuda_bin.exists() else ("missing", ""))

    tj, tc = extract(regex, out_j), extract(regex, out_c)
    v = verdict(out_j)
    if ov.get("higher_is_better") and tj and tc:  # throughput, not time
        tj, tc = 1 / tj, 1 / tc
    ratio = f"{tj / tc:.2f}" if tj and tc else "-"
    slow = " (slow)" if tj and tc and tj / tc > SLOW else ""
    print(f"{name}: jacc={v} rc={rc_j} time={tj} | cuda={verdict(out_c)} rc={rc_c} time={tc} | ratio={ratio}{slow}")
    ok = rc_j == 0 and v != "FAIL" and (regex is None or tj is not None)
    if not ok:
        err = next((l for l in out_j.splitlines() if "ERROR" in l or "Error" in l), None)
        if err:
            print("first error: " + err)
        print("---- jacc output (tail) ----")
        print("\n".join(out_j.splitlines()[-20:]))
    return ok


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("names", nargs="+")
    ap.add_argument("--preset", default="cuda-sm80")
    ap.add_argument("--args", nargs="*", help="override run arguments (must come last; values may start with -)")
    ap.add_argument("--regex", help="override the timing regex (else src/jacc-common/overrides.json, then subset.json)")
    ap.add_argument("--timeout", type=int, default=1800)
    argv = sys.argv[1:]
    run_args = None
    if "--args" in argv:  # everything after --args is passed through verbatim
        k = argv.index("--args")
        argv, run_args = argv[:k], argv[k + 1:]
    a = ap.parse_args(argv)
    a.args = run_args
    results = [check(n, a.preset, a.args, a.regex, a.timeout) for n in a.names]
    sys.exit(0 if all(results) else 1)


if __name__ == "__main__":
    main()
