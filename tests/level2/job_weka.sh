#!/bin/bash
#SBATCH --partition=cpu-2023.1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=115000M
#SBATCH --time=24:00:00
#SBATCH -J l2-weka
# Level 2 on the WareWulf cluster: XA2DE against the A2DE of Weka, with
# tests/level2/weka_ande.py, on the 24 datasets of the experiment on which the
# A2DE of Weka does not overflow nor run out of memory in the audit (225,287
# test instances in two folds of each); or, with MODEL=XA1DE, XA1DE against
# the A1DE of Weka on the 40 datasets (298,323 instances). It builds the library and tests/level2/protocol inside the
# job, in this clone.
#
#   cd <clone of BayesNet> && sbatch -o level2_out/weka-%j.txt tests/level2/job_weka.sh
#
# The compute nodes have no Java. WEKA_HOME (~/bayesnet2-level2 by default)
# holds what the job needs:
#   jre8/            a Java runtime (a copy of /usr/lib/jvm/jre-1.8.0 of the login node)
#   weka/*.jar       weka-dev-3.9.3.jar, AnDE.jar and bounce-0.18.jar
#   weka/classes/    WekaAnDE.class, compiled elsewhere with javac --release 8
set -uo pipefail
cd "${SLURM_SUBMIT_DIR:-$PWD}" || exit 1
export MAMBA_EXE=${MAMBA_EXE:-$HOME/bin/micromamba} MAMBA_ROOT_PREFIX=$HOME/micromamba
set +u; eval "$("$MAMBA_EXE" shell hook --shell bash --root-prefix "$MAMBA_ROOT_PREFIX")"; micromamba activate cpp; set -u
export CC=$CONDA_PREFIX/bin/x86_64-conda-linux-gnu-cc CXX=$CONDA_PREFIX/bin/x86_64-conda-linux-gnu-c++
export JOBS=${SLURM_CPUS_PER_TASK:-8} OUT=${OUT:-level2_out}
WEKA_HOME=${WEKA_HOME:-$HOME/bayesnet2-level2}
export JAVA=$WEKA_HOME/jre8/bin/java WEKA_JAR=$WEKA_HOME/weka/weka-dev-3.9.3.jar ANDE_JAR=$WEKA_HOME/weka/AnDE.jar \
    BOUNCE_JAR=$WEKA_HOME/weka/bounce-0.18.jar WEKA_CLASSES=$WEKA_HOME/weka/classes XMX=${XMX:-90g}
export DATASETS=${DATASETS:-$HOME/experiments/boosta2de/datasets/} MODEL=${MODEL:-XA2DE}
mkdir -p "$OUT"
echo "$(date '+%F %T') node $(hostname -s) job ${SLURM_JOB_ID:-local} cpus $JOBS; $($CXX --version | head -1); $($JAVA -version 2>&1 | head -1); $MODEL"
if [ ! -x build_Level2/protocol ]; then
    make release JOBS=$JOBS > "$OUT/release.log" 2>&1 || { tail -30 "$OUT/release.log"; echo "FAILED make release"; exit 1; }
    PLATFORM_SOURCE=${PLATFORM_SOURCE:-$HOME/Code/Platform} tests/level2/build.sh || { echo "FAILED build.sh"; exit 1; }
fi
# The A2DE of Weka overflows or runs out of memory on some datasets: 24 are
# left. Its A1DE answers on the 40
if [ "$MODEL" = XA1DE ]; then
    default_list="kr-vs-kp phishing-websites steel-plates-fault satimage texture spambase waveform-5000 splice mfeat-karhunen optdigits \
gesture-phase first-order-theorem-proving qsar-biodeg cardiotocography naticusdroid connect-4 jannis miniboone otto hill-valley dota2 nomao \
jasmine dna meta_stream_intervals gas-drift musk semeion bioresponse madeline scene volkert philippine mfeat-factors cnae-9 indian-pines \
usps madelon isolet har"
else
    default_list="kr-vs-kp phishing-websites steel-plates-fault satimage texture spambase waveform-5000 splice mfeat-karhunen optdigits \
gesture-phase first-order-theorem-proving qsar-biodeg cardiotocography naticusdroid connect-4 jannis miniboone otto hill-valley dota2 nomao \
jasmine dna"
fi
python3 tests/level2/weka_ande.py "$OUT/weka-$MODEL.json" "${FOLDS:-42,0;1024,4}" ${LIST:-$default_list}
status=$?
echo "$(date '+%F %T') weka_ande.py exit $status"
exit $status
