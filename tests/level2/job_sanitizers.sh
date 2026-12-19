#!/bin/bash
#SBATCH --job-name=bn-asan
#SBATCH --partition=cpu-2023.1
#SBATCH --cpus-per-task=32
#SBATCH --mem=100000M
#SBATCH --time=04:00:00
# Builds and runs the tests of BayesNet with sanitizers on the cluster.
# WHAT=asan (default) or tsan; OPT is passed to the tests, as opt= of make.
export MAMBA_EXE=~/bin/micromamba MAMBA_ROOT_PREFIX=~/micromamba
eval "$($MAMBA_EXE shell hook -s bash)"
micromamba activate cpp
export CC=x86_64-conda-linux-gnu-gcc CXX=x86_64-conda-linux-gnu-g++
cd "${SLURM_SUBMIT_DIR}"
WHAT=${WHAT:-asan}
echo "$(date '+%F %T') node $(hostname) job ${SLURM_JOB_ID} cpus ${SLURM_CPUS_PER_TASK}; $($CXX --version | head -1)"
start=$(date +%s)
if [ "${WHAT}" = tsan ]; then
    # The OpenMP runtime of the libtorch of conda is not built for
    # ThreadSanitizer: see tests/level2/tsan-libomp.supp
    make test-tsan JOBS=${JOBS:-16} opt="${OPT:-}" tsan_options="halt_on_error=1 suppressions=${PWD}/tests/level2/tsan-libomp.supp"
else
    make test-${WHAT} JOBS=${JOBS:-16} opt="${OPT:-}"
fi
status=$?
echo "$(date '+%F %T') make test-${WHAT} exit ${status} in $(( $(date +%s) - start )) s"
exit ${status}
