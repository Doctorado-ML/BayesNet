#!/bin/bash
# Runs XA1DE with the library of this tree on the given datasets, in the three
# ways that the gate of phase 2 compares (tests/level2/compare_aode.py):
#
#   legacy   ADDITIVE with alpha = 1 / N of the fold and no frequency limit:
#            what XA1DE gave in 1.5.1, series S1 of the second execution
#   norm     ADDITIVE alpha = 1 and no frequency limit: the AODE with normalized
#            weights that the audit measured (contrafactual-aode.json)
#   default  ADDITIVE alpha = 1 and the default frequency limit of 1
#
#   DATASETS=~/experiments/boosta2de/datasets/ OUT=out THREADS=25 tests/level2/run_aode.sh dataset...
set -u
cd "$(dirname "$0")/../.."
DATASETS=${DATASETS:-$HOME/Code/experiments/boosta2de/experiment/datasets/}
OUT=${OUT:-level2_out}
THREADS=${THREADS:-25}
run() { # variant hyperparameters smoothing dataset
    mkdir -p "$OUT/$1"
    [ -s "$OUT/$1/$4.json" ] && return
    echo "$(date '+%F %T') start $1 $4"
    build_Level2/protocol "$DATASETS" "$4" XA1DE "$2" "$3" 1 "$OUT/$1/$4.json" "$THREADS" 2>> "$OUT/$1/progress-$4.txt" \
        || echo "$(date '+%F %T') FAILED $1 $4"
}
for dataset in "$@"; do
    run legacy '{"min_frequency":0}' LEGACY_1_OVER_N "$dataset"
    run norm '{"min_frequency":0}' ADDITIVE "$dataset"
    run default '{}' ADDITIVE "$dataset"
done
echo "$(date '+%F %T') done"
