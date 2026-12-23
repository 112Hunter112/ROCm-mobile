#!/usr/bin/env bash
# run_overhead_ab.sh: interleaved overhead test for the nooks_ledger module.
#
# Why interleave: tonight two identical unloaded batches differed by 4.4% in whole-run
# time (an A/A check), because ~600 ms KFD allocation stalls land at random. Running all
# "loaded" trials, then all "unloaded" ones, lets that drift look like overhead.
# Here each round runs one trial of each, and the order flips every round (A B, B A, ...),
# so drift hits both sides equally.
#
# Usage:   ./run_overhead_ab.sh [rounds]   (default 8 rounds = 16 fresh processes)
# Needs:   your sudo password once (insmod/rmmod), clocks locked low.
set -euo pipefail
cd "$(dirname "$0")"

ROUNDS=${1:-8}
[[ $ROUNDS =~ ^[1-9][0-9]*$ ]] || { echo "rounds must be a positive integer" >&2; exit 2; }
KO=$(cd ../nooks-gpu/ledger && pwd)/nooks_ledger.ko
python rocm_guard.py
[[ -r $KO && -c /dev/kfd ]] || { echo "need nooks_ledger.ko and /dev/kfd" >&2; exit 1; }
python -c 'import torch; raise SystemExit(0 if torch.version.hip and torch.cuda.is_available() else "ROCm PyTorch required")'

loaded() { grep -q '^nooks_ledger ' /proc/modules; }
set_mode() {
    if [ "$1" = loaded ]; then
        loaded || sudo insmod "$KO"
        loaded
    elif loaded; then
        sudo rmmod nooks_ledger
        ! loaded
    fi
}

# Only remove a module that this script inserted. Never overwrite a prior run.
if loaded; then echo "start with the ledger unloaded" >&2; exit 1; fi
sudo -v
LOG=$(mktemp ./overhead_ab.XXXXXXXX.jsonl)
echo "trial log: $LOG"
trap 'set_mode unloaded' EXIT
for i in $(seq 1 "$ROUNDS"); do
    if (( i % 2 )); then order="loaded unloaded"; else order="unloaded loaded"; fi
    for mode in $order; do
        python rocm_guard.py
        sudo -v                                # keep the sudo timestamp fresh
        set_mode "$mode"
        echo "round $i: $mode"
        python overhead.py --log "$LOG" --label "ab-$mode" --trials 1
    done
done

set_mode unloaded
trap - EXIT
python overhead.py --log "$LOG" --report --paired
