#!/bin/bash
# Runs the boosting series of the BoostA2DE experiment (S3 to S8, without S7) with the
# library of this tree on the given datasets, with ADDITIVE alpha = 1, which is
# the ORIGINAL smoothing of 1.5.1. tests/level2/compare.py then compares every
# fold with the second execution.
#
#   DATASETS=~/experiments/boosta2de/datasets/ OUT=out THREADS=25 tests/level2/run_boosting.sh dataset...
set -u
cd "$(dirname "$0")/../.."
DATASETS=${DATASETS:-$HOME/Code/experiments/boosta2de/experiment/datasets/}
OUT=${OUT:-level2_out}
THREADS=${THREADS:-25}
run() { # series model hyperparameters dataset
    mkdir -p "$OUT/$1"
    [ -s "$OUT/$1/$4.json" ] && return
    echo "$(date '+%F %T') start $1 $4"
    build_Level2/protocol "$DATASETS" "$4" "$2" "$3" ADDITIVE 1 "$OUT/$1/$4.json" "$THREADS" 2>> "$OUT/$1/progress-$4.txt" \
        || echo "$(date '+%F %T') FAILED $1 $4"
}
for dataset in "$@"; do
    run S3 XBAODE '{}' "$dataset"
    run S4 XBA2DE '{}' "$dataset"
    run S5 XBA2DE '{"beta":0}' "$dataset"
    run S6 XBA2DE '{"beta":5}' "$dataset"
    # S7 (order = "rand") is not run: since 2.0.0 the random order needs a seed
    # and shuffles differently on every training set, so the S7 of the second
    # execution, with the seed 173 fixed in the code, cannot be reproduced (R4)
    run S8 XBA2DE '{"weightless":true}' "$dataset"
done
echo "$(date '+%F %T') done"
