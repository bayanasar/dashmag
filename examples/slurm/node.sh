#!/bin/sh
# Starts munge, then this node's Slurm daemon in the foreground:
#   node controller | node compute
set -eu
runuser -u munge -- munged
case "${1:-}" in
    controller) exec runuser -u slurm -- slurmctld -D -i ;;
    compute) exec slurmd -D -N "$(hostname)" ;;
    *) echo "node controller | node compute" >&2; exit 2 ;;
esac
