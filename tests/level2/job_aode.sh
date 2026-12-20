#!/bin/bash
#SBATCH --partition=cpu-2023.1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=56
#SBATCH --mem=115000M
#SBATCH --time=08:00:00
#SBATCH -J l2-aode
# Level 2 on the WareWulf cluster: XA1DE in the three ways of the gate of phase
# 2 (tests/level2/run_aode.sh) on the 40 datasets of the second execution, with
# the library of this tree. It builds the library and tests/level2/protocol
# inside the job, in this clone. The models of isolet and har take GiB per
# fold: 10 folds at once.
#
#   cd <clone of BayesNet> && sbatch -o level2_out/slurm-%j.txt tests/level2/job_aode.sh
#
# The outputs are compared afterwards with tests/level2/compare_aode.py, where
# the results of the experiment are.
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
DATASETS=$DATASETS OUT=$OUT THREADS=${THREADS:-10} tests/level2/run_aode.sh ${LIST:-cardiotocography connect-4 dota2 \
    first-order-theorem-proving gesture-phase hill-valley jannis jasmine kr-vs-kp meta_stream_intervals miniboone naticusdroid nomao \
    optdigits otto phishing-websites qsar-biodeg satimage semeion spambase splice steel-plates-fault texture waveform-5000 musk \
    bioresponse dna mfeat-karhunen gas-drift madeline scene volkert philippine mfeat-factors cnae-9 indian-pines usps madelon isolet har}
