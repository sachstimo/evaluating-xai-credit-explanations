#!/usr/bin/env bash
# Run split batch parts one after another (Tier 1 allows 3M active batch tokens per model).
# For each part manifest: submit if not yet submitted, wait until it ends, fetch, parse.
# Network errors are retried, so the loop survives the machine going offline.
# Usage: scripts/judge_batch_parts.sh <env-file> <part1.manifest.json> [part2 ...]
set -u
ENV_FILE="$1"; shift
JB=(uv run --no-project -q --with google-genai --with pydantic python scripts/judge_batch.py)
POLL=120

for M in "$@"; do
  echo "$(date '+%F %T') == $M"
  until python3 -c "import json,sys; sys.exit(0 if 'submitted' in json.load(open('$M')) else 1)"; do
    if out=$("${JB[@]}" submit --manifest "$M" --env-file "$ENV_FILE" --confirm 2>&1); then
      echo "$(date '+%F %T') $(echo "$out" | tail -1)"
    else
      echo "$(date '+%F %T') submit failed, retrying: $(echo "$out" | tail -1 | cut -c1-200)"; sleep $POLL
    fi
  done
  while true; do
    s=$("${JB[@]}" status --manifest "$M" --env-file "$ENV_FILE" 2>&1 | head -1)
    case "$s" in
      *SUCCEEDED*) echo "$(date '+%F %T') $s"; break ;;
      *FAILED*|*CANCELLED*|*EXPIRED*) echo "$(date '+%F %T') $s; stopping"; exit 1 ;;
      *JOB_STATE*) sleep $POLL ;;
      *) echo "$(date '+%F %T') status error, retrying: $(echo "$s" | cut -c1-200)"; sleep $POLL ;;
    esac
  done
  until "${JB[@]}" fetch --manifest "$M" --env-file "$ENV_FILE" >/dev/null 2>&1; do sleep $POLL; done
  R="${M%.manifest.json}.results.jsonl"
  "${JB[@]}" parse --manifest "$M" --results "$R"
done
echo "$(date '+%F %T') all parts done"
