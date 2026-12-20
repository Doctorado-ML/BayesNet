#!/bin/bash
#SBATCH --partition=cpu-2023.1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=56
#SBATCH --mem=115000M
#SBATCH --time=08:00:00
#SBATCH -J l2-boost
# Level 2 on the WareWulf cluster: the boosting series of the BoostA2DE
# experiment (S3 to S6 and S8; S7 cannot be reproduced since 2.0.0) with the
# library of this tree, on the sample of 12 datasets of the gate of phase 1,
# the cheapest of every band. It builds the library and tests/level2/protocol
# inside the job, in this clone.
#
#   cd <clone of BayesNet> && sbatch -o level2_out/slurm-%j.txt tests/level2/job_boosting.sh
#
# The outputs are compared afterwards with tests/level2/compare.py, where the
# results of the experiment are.
set -uo pipefail
cd "${SLURM_SUBMIT_DIR:-$PWD}" || exit 1
export MAMBA_EXE=${MAMBA_EXE:-$HOME/bin/micromamba} MAMBA_ROOT_PREFIX=$HOME/micromamba
set +u; eval "$("$MAMBA_EXE" shell hook --shell bash --root-prefix "$MAMBA_ROOT_PREFIX")"; micromamba activate cpp; set -u
export CC=$CONDA_PREFIX/bin/x86_64-conda-linux-gnu-cc CXX=$CONDA_PREFIX/bin/x86_64-conda-linux-gnu-c++
export JOBS=${SLURM_CPUS_PER_TASK:-8} OUT=${OUT:-level2_out}
DATASETS=${DATASETS:-$HOME/experiments/boosta2de/datasets/}
mkdir -p "$OUT"
echo "$(date '+%F %T') node $(hostname -s) job ${SLURM_JOB_ID:-local} cpus $JOBS; $($CXX --version | head -1); commit $(cat .git/HEAD | sed 's#ref: ##')"
free -g | head -2
if [ ! -x build_Level2/protocol ]; then
    make release JOBS=$JOBS > "$OUT/release.log" 2>&1 || { tail -30 "$OUT/release.log"; echo "FAILED make release"; exit 1; }
    PLATFORM_SOURCE=${PLATFORM_SOURCE:-$HOME/Code/Platform} tests/level2/build.sh || { echo "FAILED build.sh"; exit 1; }
fi
DATASETS=$DATASETS OUT=$OUT THREADS=${THREADS:-25} tests/level2/run_boosting.sh ${LIST:-qsar-biodeg kr-vs-kp steel-plates-fault \
    cardiotocography spambase splice texture satimage hill-valley jasmine semeion scene}
