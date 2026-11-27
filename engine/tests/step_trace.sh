#!/bin/bash
# step_trace.sh [step_trace.py args] --rank R --head-ip IP — step_trace.py with a torch.profiler (CUPTI) trace of the
# verify steps on this rank (nsys records no CUDA activity of this process on these nodes); rank 0 then prints
# step_trace_an.py's tables. Trace in ${HY4_TRACE_DIR:-/work/dev/vfix/trace}/r0.json.
set -uo pipefail
cd "$(dirname "$0")/../.."
r=0; prev=""; rows=1,4; reps=5
for x in "$@"; do
  [ "$prev" = --rank ] && r=$x
  [ "$prev" = --rows ] && rows=$x
  [ "$prev" = --reps ] && reps=$x
  prev=$x
done
D=${HY4_TRACE_DIR:-/work/dev/vfix/trace}
mkdir -p "$D"
rm -f "$D/r$r.json" "$D/r$r-on.json"
python3 engine/tests/step_trace.py --trace "$D/r$r.json" "$@" || exit 1
[ "$r" = 0 ] || exit 0
python3 engine/tests/step_trace_an.py "$D/r0.json" --rows "$rows" --reps "$reps"
[ -f "$D/r0-on.json" ] && { echo "== with --trace-on"; python3 engine/tests/step_trace_an.py "$D/r0-on.json" --rows "$rows" --reps "$reps"; }
exit 0
