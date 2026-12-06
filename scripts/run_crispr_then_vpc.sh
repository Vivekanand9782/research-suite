#!/usr/bin/env bash
# Run the two six-key literature batches sequentially so their API-key pools and
# output writers never overlap. Ordinary batch failures are recorded and the
# second batch still gets a chance to run; an explicit interruption stops the
# active child and does not start the next batch.

set -o pipefail

ROOT="${ANTIGRAVITY_ROOT:-/Users/vivekanandsirohi/Desktop/antigravity}"
PAPER_AGENT_ROOT="$ROOT"
if [[ -f "$ROOT/paper-downloader/scripts/run_crispr_wheat_searches.sh" ]]; then
  PAPER_AGENT_ROOT="$ROOT/paper-downloader"
elif [[ -f "$ROOT/paper_agent/scripts/run_crispr_wheat_searches.sh" ]]; then
  PAPER_AGENT_ROOT="$ROOT/paper_agent"
fi
CRISPR_SCRIPT="$PAPER_AGENT_ROOT/scripts/run_crispr_wheat_searches.sh"
VPC_SCRIPT="$PAPER_AGENT_ROOT/scripts/run_vpc_searches.sh"
STATUS_FILE="${STATUS_FILE:-$PAPER_AGENT_ROOT/pipeline_output/sequential_batch_status.txt}"
child_pid=""

write_status() {
  local phase="$1"
  local detail="$2"
  mkdir -p "$(dirname "$STATUS_FILE")"
  printf 'updated=%s\nphase=%s\n%s\n' "$(date '+%Y-%m-%dT%H:%M:%S%z')" "$phase" "$detail" > "$STATUS_FILE"
}

stop_supervisor() {
  trap - INT TERM HUP
  write_status "stopping" "active_child_pid=${child_pid:-none}"
  if [[ -n "$child_pid" ]] && kill -0 "$child_pid" 2>/dev/null; then
    kill -TERM "$child_pid" 2>/dev/null || true
    wait "$child_pid" 2>/dev/null || true
  fi
  write_status "stopped" "exit_status=130"
  exit 130
}
trap stop_supervisor INT TERM HUP

run_batch() {
  local name="$1"
  local script="$2"
  local status
  write_status "$name" "script=$script"
  printf '\n[%s] Starting %s\n' "$(date '+%Y-%m-%d %H:%M:%S')" "$name"
  bash "$script" &
  child_pid=$!
  wait "$child_pid"
  status=$?
  child_pid=""
  printf '[%s] %s exited with status %d\n' "$(date '+%Y-%m-%d %H:%M:%S')" "$name" "$status"
  return "$status"
}

crispr_status=0
vpc_status=0
run_batch "crispr_wheat" "$CRISPR_SCRIPT" || crispr_status=$?
if [[ "$crispr_status" == "130" || "$crispr_status" == "143" ]]; then
  write_status "stopped" "crispr_status=$crispr_status"
  exit "$crispr_status"
fi

run_batch "vpc_transgene_free" "$VPC_SCRIPT" || vpc_status=$?
if [[ "$vpc_status" == "130" || "$vpc_status" == "143" ]]; then
  write_status "stopped" "crispr_status=$crispr_status vpc_status=$vpc_status"
  exit "$vpc_status"
fi

write_status "complete" "crispr_status=$crispr_status vpc_status=$vpc_status"
if [[ "$crispr_status" == "0" && "$vpc_status" == "0" ]]; then
  exit 0
fi
exit 1
