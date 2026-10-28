#!/usr/bin/env bash
# Live monitoring for unattended PC runs: every INTERVAL seconds (default 900) while process PID
# lives, write status.md (time, stage, CPU/RAM/GPU, running jobs, the last lines of each watched
# file, error lines) and force-push it as a single commit to the branch 'progress'. The working
# tree, index and current branch are not touched (temporary index + commit-tree).
# Usage (started by the run scripts):  bash scripts/heartbeat.sh LABEL PID 'GLOB'...
# (globs are expanded at every snapshot, so files created later are picked up)
# Read on the Mac:  git fetch -q origin progress && git show origin/progress:status.md
set -u
shopt -s nullglob
cd "$(dirname "$0")/.."
LABEL=$1; PID=$2; shift 2
INTERVAL=${HEARTBEAT_INTERVAL:-900}
OUT=$(mktemp -d)
START=$(date +%s)

snapshot() {
  local final=$1 f pat files=()
  shift
  for pat in "$@"; do for f in $pat; do files+=("$f"); done; done
  {
    echo "# $LABEL — $(date '+%Y-%m-%d %H:%M') ($( [ "$final" = 1 ] && echo FINISHED || echo running ), $(( ($(date +%s) - START) / 60 )) min since start)"
    echo; echo '## Machine'; echo '```'
    uptime
    free -g 2>/dev/null | head -2
    nvidia-smi --query-gpu=utilization.gpu,memory.used,memory.total,temperature.gpu --format=csv,noheader 2>/dev/null | sed 's/^/GPU: /'
    echo "python processes: $(pgrep -fc 'python3 .*-m experiments' 2>/dev/null || echo 0)"
    ps -eo pid,etime,pcpu,rss,args 2>/dev/null | grep '[-]m experiments' | cut -c1-160
    echo '```'
    for f in "${files[@]}"; do
      [ -f "$f" ] || continue
      echo; echo "## $f (last 15 lines)"; echo '```'; tail -15 "$f" | cut -c1-400; echo '```'
    done
    echo; echo '## Error lines (all watched files)'; echo '```'
    [ ${#files[@]} -gt 0 ] && grep -hiE 'error|traceback|failed|killed|out of memory' "${files[@]}" 2>/dev/null | grep -v 'error=""' | tail -10 | cut -c1-300
    echo '```'
  } > "$OUT/status.md"
  local idx="$OUT/index" tree commit
  GIT_INDEX_FILE=$idx git read-tree --empty
  GIT_INDEX_FILE=$idx git update-index --add --cacheinfo 100644,"$(git hash-object -w "$OUT/status.md")",status.md
  tree=$(GIT_INDEX_FILE=$idx git write-tree)
  commit=$(git -c user.name="${GIT_AUTHOR_NAME:-heartbeat}" -c user.email="${GIT_AUTHOR_EMAIL:-heartbeat@localhost}" \
           commit-tree "$tree" -m "heartbeat: $LABEL $(date '+%H:%M')")
  git push -q -f origin "$commit:refs/heads/progress" 2>/dev/null || echo "[heartbeat] push failed $(date +%H:%M)" >&2
}

while kill -0 "$PID" 2>/dev/null; do
  snapshot 0 "$@"
  for _ in $(seq "$INTERVAL"); do kill -0 "$PID" 2>/dev/null || break; sleep 1; done
done
snapshot 1 "$@"
rm -rf "$OUT"
