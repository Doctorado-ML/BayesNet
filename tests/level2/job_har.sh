#!/bin/bash
#SBATCH --partition=cpu-2026.1
#SBATCH --nodelist=n013
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=96
#SBATCH --mem=290000M
#SBATCH --time=24:00:00
#SBATCH -J l2-har
# Gate of phase 4 of the 2.0.0 development: XA2DE on har (561 features), whose
# model takes about 240 GiB and only fits in n013 or n012 (377 GB). Two runs of
# the 25 folds, one fold at a time:
#   webb   ADDITIVE alpha = 1, sum of joints, no frequency limit
#   weka   M_ESTIMATE m = 1 and the defaults: the A2DE of Weka
#
#   cd <clone of BayesNet> && sbatch -o level2_out/har-%j.txt tests/level2/job_har.sh
#   for n012: sbatch -p cpu-2025.1 -w n012 -c 64 -o level2_out/har-%j.txt tests/level2/job_har.sh
#
# It asks for the memory it needs and 96 CPUs, not for the node in exclusive
# (decision of 2026-12-20: the node is shared and the job would wait for it to
# be empty). The accuracy and the peak of memory, which is what the gate
# checks, do not depend on that; the times do, and are not comparable with
# those of the audit (job 294010, the whole of n013). To have the node alone:
# sbatch --exclusive -c 384 ...
#
# It builds the library and tests/level2/protocol inside the job, in this clone.
set -uo pipefail
cd "${SLURM_SUBMIT_DIR:-$PWD}" || exit 1
export MAMBA_EXE=${MAMBA_EXE:-$HOME/bin/micromamba} MAMBA_ROOT_PREFIX=$HOME/micromamba
set +u; eval "$("$MAMBA_EXE" shell hook --shell bash --root-prefix "$MAMBA_ROOT_PREFIX")"; micromamba activate cpp; set -u
export CC=$CONDA_PREFIX/bin/x86_64-conda-linux-gnu-cc CXX=$CONDA_PREFIX/bin/x86_64-conda-linux-gnu-c++
export JOBS=${JOBS:-32} OUT=${OUT:-level2_out}
DATASETS=${DATASETS:-$HOME/experiments/boosta2de/datasets/}
mkdir -p "$OUT"
echo "$(date '+%F %T') node $(hostname -s) job ${SLURM_JOB_ID:-local} cpus ${SLURM_CPUS_PER_TASK:-?}; $($CXX --version | head -1)"
free -g | head -2
if [ ! -x build_Level2/protocol ]; then
    make release JOBS=$JOBS > "$OUT/release.log" 2>&1 || { tail -30 "$OUT/release.log"; echo "FAILED make release"; exit 1; }
    PLATFORM_SOURCE=${PLATFORM_SOURCE:-$HOME/Code/Platform} tests/level2/build.sh || { echo "FAILED build.sh"; exit 1; }
fi
run() { # variant hyperparameters smoothing
    mkdir -p "$OUT/$1"
    [ -s "$OUT/$1/har.json" ] && return
    echo "$(date '+%F %T') start $1 har"
    build_Level2/protocol "$DATASETS" har XA2DE "$2" "$3" 1 "$OUT/$1/har.json" 1 2>> "$OUT/$1/progress-har.txt" &
    pid=$!
    # The peak of resident memory (VmHWM), sampled: the nodes have no /usr/bin/time
    while kill -0 $pid 2>/dev/null; do
        grep VmHWM /proc/$pid/status > "$OUT/$1/peak-har.tmp" 2>/dev/null && mv "$OUT/$1/peak-har.tmp" "$OUT/$1/peak-har.txt"
        sleep 10
    done
    if wait $pid; then result=end; else result=FAILED; fi
    echo "$(date '+%F %T') $result $1 har $(cat "$OUT/$1/peak-har.txt" 2>/dev/null)"
}
run webb '{"min_frequency": 0}' ADDITIVE
run weka '{}' M_ESTIMATE
echo "$(date '+%F %T') done"
