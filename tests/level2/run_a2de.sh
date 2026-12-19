#!/bin/bash
# Runs series S2 of the BoostA2DE experiment (XA2DE as 1.5.1 had it: the mean
# of the posteriors and no frequency limit, aggregation = "posterior" and
# min_frequency = 0) with the library of this tree
# on the given datasets, with ADDITIVE alpha = 1, which is the ORIGINAL
# smoothing of 1.5.1. HYPER gives other hyperparameters. tests/level2/compare.py then
# compares every fold with the second execution (gate of phase 3).
#
#   DATASETS=~/experiments/boosta2de/datasets/ OUT=out THREADS=8 tests/level2/run_a2de.sh dataset...
#
# THREADS is the number of folds fitted at once, and every one holds its own
# model: the datasets whose model takes GiB get fewer, whatever THREADS says
# (figures for a machine with 45 GiB free). The peak of resident memory of every
# dataset is left in $OUT/S2/peak-<dataset>.txt (Linux).
set -u
cd "$(dirname "$0")/../.."
DATASETS=${DATASETS:-$HOME/Code/experiments/boosta2de/experiment/datasets/}
OUT=${OUT:-level2_out}
THREADS=${THREADS:-8}
# VARIANT says what XA2DE is run (gates of phases 3 and 4); HYPER, if given,
# replaces its hyperparameters:
#   posterior  the mean of the posteriors and no frequency limit: what XA2DE
#              was in 1.5.1, series S2 of the second execution
#   webb       the sum of joints and no frequency limit: the A2DE of Webb that
#              the audit measured (tests/data/audit/contrafactual-a2de.json)
#   default    the sum of joints and the default frequency limit of 1
VARIANT=${VARIANT:-posterior}
case "$VARIANT" in
    posterior) variant_hyper='{"aggregation": "posterior", "min_frequency": 0}' ;;
    webb) variant_hyper='{"min_frequency": 0}' ;;
    default) variant_hyper='{}' ;;
    *) echo "Unknown VARIANT: $VARIANT"; exit 1 ;;
esac
HYPER=${HYPER:-$variant_hyper}
for dataset in "$@"; do
    case "$dataset" in
        madelon|usps) threads=1 ;;                                  # 25 and 22 GiB per fold
        indian-pines|cnae-9|mfeat-factors|philippine) threads=2 ;;  # 9 to 13 GiB
        volkert|scene|madeline|gas-drift) threads=4 ;;              # 3 to 7 GiB
        *) threads=$THREADS ;;
    esac
    mkdir -p "$OUT/S2"
    [ -s "$OUT/S2/$dataset.json" ] && continue
    echo "$(date '+%F %T') start S2 $dataset ($threads folds at once)"
    build_Level2/protocol "$DATASETS" "$dataset" XA2DE "$HYPER" ADDITIVE 1 "$OUT/S2/$dataset.json" "$threads" 2>> "$OUT/S2/progress-$dataset.txt" &
    pid=$!
    # The peak of resident memory of the process (VmHWM), sampled while it runs
    while kill -0 $pid 2>/dev/null; do
        grep VmHWM /proc/$pid/status > "$OUT/S2/peak-$dataset.tmp" 2>/dev/null && mv "$OUT/S2/peak-$dataset.tmp" "$OUT/S2/peak-$dataset.txt"
        sleep 2
    done
    if wait $pid; then result=end; else result=FAILED; fi
    echo "$(date '+%F %T') $result S2 $dataset ($threads folds at once) $(cat "$OUT/S2/peak-$dataset.txt" 2>/dev/null | tr -s '\t ' ' ')"
done
echo "$(date '+%F %T') done"
