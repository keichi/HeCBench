# Working as one of several parallel porters

Read when you were given a batch of benchmarks and told other agents work on
the same machine at the same time. The **lead** (defined in SKILL.md)
collects your report.

- Read the tier file for your batch's tier before starting: tiers B and C,
  [shared-memory-atomics-warp.md](shared-memory-atomics-warp.md); tier D,
  [vendor-libraries.md](vendor-libraries.md). Tier A needs neither unless a
  benchmark turns out to use shared memory, atomics or a library.
- Touch only `src/<name>-jacc/` for your benchmarks (plus data, see Data
  files in [special-cases.md](special-cases.md)). Do not edit
  `progress.csv`, `jacc-common/`, the skill, or anything else, and do not
  commit. If a shared helper is missing, write it locally in your `main.jl`
  and say so. Keep scratch files in your own subdirectory of the scratch
  folder, by absolute path (a scratch script run from `src/jacc-common` for
  `--project=.` writes relative paths there).
- Before reporting, make sure none of your background commands is still
  running. Never leave a `tail -f` running. Take PIDs from the backgrounded
  command itself (`$!`), never from `pgrep -f '<pattern>'` (it matches its
  own command line and loops forever; `tail --pid=$(pgrep -f ...)` matches
  its own shell too). Wait on the PID (`timeout N tail --pid=PID -f
  /dev/null`) or on a line in the log. Never `pkill -f` a pattern that could
  match another porter's process. Julia may ignore SIGTERM inside threaded
  loops: kill your own PID with `-9`. Foreground commands move to the
  background after a few minutes: for a long run start one backgrounded
  command with output redirected and wait for its notification, rather than
  piling up `tail --pid` waits. A command the harness moved to the
  background has no `$!`: wait with an until-loop on a sentinel line in its
  log. For runs over ~20 min, start one backgrounded command that does the
  whole run and ends with a sentinel line, rather than re-arming waits.
- Timings on the shared GPU are noisy (see Measuring in
  [performance.md](performance.md)): use them only to spot gross slowdowns
  (> 2x); the final ratio is measured later, one at a time. Out-of-memory
  errors and intermittent CUDA-binary crashes are usually other porters: see
  the last bullet of The reference binary in [checking.md](checking.md).
- Finish with one line per benchmark: `<name> | status | tier (corrected) |
  ratio | note | args | regex` (args and regex when they differ from
  `subset.json`, and always for a benchmark missing from it: args from the
  -cuda Makefile `run` target, a regex you wrote against both outputs; mark
  a throughput regex; installing a fixed CUDA binary under `build/` as
  checking.md describes is allowed), then a list of anything in this skill
  that was wrong, missing or unclear.
