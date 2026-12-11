#!/usr/bin/env python3
"""Run JACC ports under a memory checker; one log per benchmark in OUTDIR.

Usage: tools/sanitize_jacc.py OUTDIR [--tool memcheck|racecheck|initcheck|synccheck|checkbounds] [--timeout S] [NAME ...]

memcheck, racecheck, initcheck and synccheck run julia under that tool of
NVIDIA compute-sanitizer (CUDA backend only).
checkbounds runs julia --check-bounds=yes, which turns every array index in a
kernel, @inbounds included, into a checked one; it works on any backend
(compute-sanitizer does not exist for AMD GPUs). NAMEs default to every port.
Benchmarks that already have a log are skipped, so a run can be resumed.
"""
import argparse, os, re, signal, subprocess, time
from pathlib import Path

from check_jacc import ENV, SRC, resolve

ap = argparse.ArgumentParser()
ap.add_argument("outdir")
ap.add_argument("names", nargs="*")
ap.add_argument("--tool", default="memcheck", choices=["memcheck", "racecheck", "initcheck", "synccheck", "checkbounds"])
ap.add_argument("--timeout", type=int, default=1800)
a = ap.parse_intermixed_args()
out = Path(a.outdir); out.mkdir(parents=True, exist_ok=True)
names = a.names or sorted(p.name[:-5] for p in SRC.glob("*-jacc") if (p / "main.jl").exists())

# No pool: lets memcheck see out-of-bounds within what would be one pooled block.
env = dict(os.environ, JULIA_CUDA_MEMORY_POOL="none")
for n in names:
    log = out / f"{n}.{a.tool}.log"
    if log.exists():
        continue
    _, args, _ = resolve(n)
    if args is None:
        log.write_text("SKIP: no args\n"); continue
    julia = ["julia", "-t", "auto", f"--project={ENV}", "main.jl", *args]
    if a.tool != "checkbounds":
        cmd = ["compute-sanitizer", f"--tool={a.tool}", "--launch-timeout=0",
               "--target-processes=all", "--error-exitcode=99", *julia]
    else:
        cmd = [julia[0], "--check-bounds=yes", *julia[1:]]
    t = time.time()
    # Own process group: on timeout kill julia too, not only compute-sanitizer.
    p = subprocess.Popen(cmd, cwd=SRC / f"{n}-jacc", env=env, stdout=subprocess.PIPE,
                         stderr=subprocess.STDOUT, text=True, start_new_session=True)
    try:
        text, _ = p.communicate(timeout=a.timeout)
        rc = p.returncode
    except subprocess.TimeoutExpired:
        os.killpg(p.pid, signal.SIGKILL)
        text, _ = p.communicate()
        rc = "timeout"
    if a.tool != "checkbounds":  # racecheck ends with "RACECHECK SUMMARY: N hazards"
        m = re.search(r"(?:ERROR|RACECHECK) SUMMARY: (\d+) (?:error|hazard)", text)
        errors = m.group(1) if m else "?"
    else:
        errors = len(re.findall(r"BoundsError|out of bounds|Kernel ?Exception", text))
    summary = f"{n}\trc={rc}\terrors={errors}\t{time.time()-t:.0f}s"
    log.write_text(" ".join(cmd) + "\n" + text + "\n" + summary + "\n")
    print(summary, flush=True)
