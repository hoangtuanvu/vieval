# Shared by the experiment scripts: . "$(dirname "${BASH_SOURCE[0]}")/lib.sh"
#
# vieval_run ARGS...
#   `$PYTHON -m vieval run ARGS...` (PYTHON defaults to python3). Its exit 3 means the run is incomplete:
#   failed calls beyond --max-errors (default 0), or an endpoint that stopped answering. The answers so far
#   are kept and the same command asks the rest. vieval_run records such a run in $INCOMPLETE (default
#   ./incomplete.txt: time, "incomplete", the command, shell-quoted so it can be pasted) and returns 0, so a
#   script under `set -e` goes on to the next run. Any other failure returns its own code (2: refused, a
#   setting to fix; 130: Ctrl-C).
vieval_run() {
  local rc=0 command
  "${PYTHON:-python3}" -m vieval run "$@" || rc=$?
  if [ "$rc" -eq 3 ]; then
    printf -v command '%q ' "$@"
    printf '%s\tincomplete\tvieval run %s\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)" "${command% }" \
      >>"${INCOMPLETE:-incomplete.txt}"
    echo "vieval run exited 3 (incomplete): recorded in ${INCOMPLETE:-incomplete.txt}; going on" >&2
    return 0
  fi
  return "$rc"
}

# incomplete_start: empty $INCOMPLETE, so the summary at the end speaks of this batch only.
incomplete_start() {
  : >"${INCOMPLETE:-incomplete.txt}"
}

# incomplete_summary: one line on stderr when vieval_run recorded incomplete runs.
incomplete_summary() {
  local file=${INCOMPLETE:-incomplete.txt}
  if [ -s "$file" ]; then
    echo "$(wc -l <"$file" | tr -d ' ') runs are incomplete (see $file): run the same commands again to ask the rest" >&2
  fi
}
