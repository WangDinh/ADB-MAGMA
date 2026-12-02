#!/bin/bash
# Wait for a process to exit, then run a command.
# Usage: scripts/run_after.sh <pid> <command> [args...]
PID=$1
shift
while kill -0 "$PID" 2>/dev/null; do sleep 60; done
exec "$@"
