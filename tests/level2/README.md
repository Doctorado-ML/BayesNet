# Level 2 tests

Heavy checks of the 2.0.0 development. They need the datasets and the results of the BoostA2DE experiment, so they are not part of the suite: they are run when a phase is closed, and their output goes in the record of the phase (`docs/actas`).

## What there is

| File | What it does |
|---|---|
| `protocol.cc` | Repeats the protocol of the experiment with a model of this tree: 5 seeds (42, 123, 456, 789, 1024) by 5 stratified folds, `pkilog` discretization fitted on the train of every fold. Writes the accuracy of every fold |
| `CMakeLists.txt`, `build.sh` | Build `build_Level2/protocol` in Release, with the library compiled from this tree |
| `run_boosting.sh` | Runs the boosting series (S3 to S8) on the given datasets with `ADDITIVE` alpha = 1. S7 (`order: "rand"`) is left out: since 2.0.0 it needs a seed and cannot give what the second execution gave (R4) |
| `compare.py` | Compares every fold with the second execution of the experiment. It ends with an error if any fold differs |
| `run_aode.sh` | Runs `XA1DE` on the given datasets in three ways: `legacy` (`ADDITIVE` with alpha = 1 / N of the fold, no frequency limit: the 1.5.1), `norm` (alpha = 1, no limit) and `default` (alpha = 1, limit of 1) |
| `compare_aode.py` | Compares `legacy` with series S1 of the second execution and `norm` with the AODE with normalized weights of the audit (`tests/data/audit/contrafactual-aode.json`), and counts the folds that the default limit changes |
| `run_a2de.sh` | Runs `XA2DE` with `ADDITIVE` alpha = 1 on the given datasets, in the way that `VARIANT` says: `posterior` (the default: `aggregation: "posterior"` and `min_frequency: 0`, which is what 1.5.1 did, series S2), `webb` (sum of joints, no frequency limit) or `default` (sum of joints, limit of 1). `HYPER` gives other hyperparameters. It runs fewer folds at once on the datasets whose model takes GiB, and leaves the peak of resident memory of every dataset. `compare.py` compares `posterior` with the second execution (gate of phase 3) |
| `job_a2de.sh` | The same on the WareWulf cluster, as a Slurm job: it builds the library and `protocol` inside the job, in a clone of its own, and runs the 38 datasets of S2. `VARIANT` reaches `run_a2de.sh` (`sbatch --export=ALL,VARIANT=webb ...`); every variant needs a clone of its own |
| `compare_a2de.py` | Gate of phase 4. Compares `posterior` with series S2 of the second execution and `webb` with the A2DE of Webb of the audit (`tests/data/audit/contrafactual-a2de.json`), and counts the folds that the default limit changes. One folder of outputs per variant |
| `job_sanitizers.sh` | `make test-asan` (or `make test-tsan` with `WHAT=tsan`) on the WareWulf cluster, as a Slurm job, in a clone of its own: `sbatch -o san_out/asan-%j.txt tests/level2/job_sanitizers.sh`. `OPT` is the `opt` of make. It asks for 100 GB because the compilation of the tests with sanitizers, 16 files at once, takes about 25 GB. Two jobs must not share a clone: they would write in the same build folder. With `WHAT=tsan` it passes `tsan-libomp.supp`, the suppressions for the OpenMP runtime of the libtorch of conda, which is not built for ThreadSanitizer |
| `memory.cc` | Test M (step 3.5). Fits the A2DE engine (`Xa2de`) on synthetic data of a given shape and prints the memory it estimated before fitting against the growth of the resident memory of the process. Built as `build_Level2/memory` |
| `weka_ande.py` | Writes folds in ARFF, fits the A1DE or the A2DE of Weka on them (`tests/weka/WekaAnDE.java`) and compares it with `XA1DE` or `XA2DE` (`MODEL`) instance by instance. It needs Java, Weka and the AnDE package |
| `job_boosting.sh` | `run_boosting.sh` on the WareWulf cluster, on the sample of 12 datasets of the gate of phase 1 |
| `job_aode.sh` | `run_aode.sh` on the WareWulf cluster, on the 40 datasets |
| `job_weka.sh` | `weka_ande.py` on the WareWulf cluster: for `XA2DE`, on the 24 datasets on which the A2DE of Weka neither overflows nor runs out of memory; with `MODEL=XA1DE`, for `XA1DE` on the 40. The compute nodes have no Java: the job takes a runtime, the jars and `WekaAnDE.class` from a folder (`WEKA_HOME`), as its header says |
| `job_har.sh` | `XA2DE` on `har` (561 features, about 233 GiB), on `n013` or `n012`: sum of joints with `ADDITIVE`, and the defaults with `M_ESTIMATE`, 25 folds each, one at a time, with the peak of resident memory. It asks for its memory, not for the node in exclusive |
| `compare_har.py` | Compares those 50 folds with the ones of the audit (`tests/data/audit/har-a2de.json`, Slurm job 294010) |

The load, the partition and the discretization are not written again: `Dataset.cpp` and `Discretization.cpp` of Platform are compiled into the program, with the same `folding` and `fimdlp` that the library uses. `src/common` of Platform is the same in the commit of the second execution (`948693d`, 1.1.8) and in its `main` of 2026-12-18 (`5527037`).

The accuracy is computed as Platform does: the class of the largest probability of `predict_proba`, and the hits as `float` over the number of test instances. The comparison is of equal numbers, not within a tolerance.

## Series

| Series | Model | Hyperparameters |
|---|---|---|
| S3 | `XBAODE` | none |
| S4 | `XBA2DE` | none |
| S5 | `XBA2DE` | `{"beta": 0}` |
| S6 | `XBA2DE` | `{"beta": 5}` |
| S7 | `XBA2DE` | `{"order": "rand"}` |
| S8 | `XBA2DE` | `{"weightless": true}` |

`protocol` also takes `XA1DE` and `XA2DE` (S1 and S2), and the smoothing `LEGACY_1_OVER_N`: `ADDITIVE` with alpha = value / N, with N the training instances of the fold. With value 1 it is what `XA1DE` gave in 1.5.1.

## How to run it

```bash
make release                                   # the Release dependencies of Conan
PLATFORM_SOURCE=~/Code/cpp/Platform tests/level2/build.sh
DATASETS=~/Code/experiments/boosta2de/experiment/datasets/ OUT=level2_out THREADS=25 \
    tests/level2/run_boosting.sh qsar-biodeg kr-vs-kp
tests/level2/compare.py level2_out ~/Code/experiments/boosta2de/experiment
```

For `XA1DE` (gate of phase 2):

```bash
OUT=level2_out THREADS=25 tests/level2/run_aode.sh qsar-biodeg kr-vs-kp
tests/level2/compare_aode.py level2_out
tests/level2/weka_ande.py level2_out/weka.json "42,0;1024,4" qsar-biodeg kr-vs-kp
```

For `XA2DE` (gate of phase 3), on the cluster. The compute nodes have no git, so the clone is made in the login node; the outputs are copied to where the results of the experiment are, and compared there:

```bash
ssh warewulf
git clone https://gitea.rmontanana.es/rmontanana/BayesNet ~/bayesnet2-level2/BayesNet && cd ~/bayesnet2-level2/BayesNet
mkdir -p level2_out && sbatch -o level2_out/slurm-%j.txt tests/level2/job_a2de.sh
# and, once finished, where the experiment is:
rsync -a warewulf:bayesnet2-level2/BayesNet/level2_out/ level2_out/
tests/level2/compare.py level2_out ~/Code/experiments/boosta2de/experiment
```

For the gate of phase 4, three clones, one per variant, the comparison with Weka and `har`:

```bash
for v in posterior webb default; do (cd ~/bayesnet2-level2/gate4-$v && sbatch --export=ALL,VARIANT=$v -o level2_out/slurm-%j.txt tests/level2/job_a2de.sh); done
(cd ~/bayesnet2-level2/gate4-weka && sbatch -o level2_out/weka-%j.txt tests/level2/job_weka.sh)
(cd ~/bayesnet2-level2/gate4-har && sbatch -o level2_out/har-%j.txt tests/level2/job_har.sh)
# and, with the outputs of every clone copied to out/<variant>:
tests/level2/compare_a2de.py out/posterior out/webb out/default
```

The datasets with hundreds of features take several GB per fold: run them with fewer threads (`THREADS=5`) and give Weka memory (`XMX=50g`).

`compare.py` reads `analysis/out_e2/datos.tsv` of the experiment to find the result file of every series and dataset, and `results/` for the 25 accuracies.

For the memory of the A2DE engine (step 3.5; features, instances, values per feature, classes and threads):

```bash
build_Level2/memory 500 2080 7 2 12      # the size of madelon: 26.7 GiB
```

It prints what the engine estimates that it will hold (`Xa2de::estimateBytes`), what it holds (`bytes()`), and how much the resident memory grew once fitted; and the estimate of the fit (`estimateFitBytes`) against the growth of the peak. Measured on Linux x86-64 (GCC, 12 threads), 2026-12-19:

| Features | Instances | Values | Classes | Estimate | Resident | Estimate / resident |
|---|---|---|---|---|---|---|
| 60 | 20,000 | 5 | 2 | 0.0172 GiB | 0.0180 GiB | 0.9568 |
| 100 | 70,000 (32 bits) | 3 | 2 | 0.0353 GiB | 0.0368 GiB | 0.9599 |
| 120 | 3,000 | 4 | 3 | 0.1058 GiB | 0.1066 GiB | 0.9927 |
| 200 | 2,000 | 3 | 2 | 0.1454 GiB | 0.1462 GiB | 0.9944 |
| 300 | 5,000 | 4 | 2 | 1.1091 GiB | 1.1100 GiB | 0.9992 |
| 500 | 2,000 | 4 | 2 | 5.1297 GiB | 5.1306 GiB | 0.9998 |
| 500 | 2,080 | 7 | 2 | 26.7299 GiB | 26.7308 GiB | 1.0000 |

The difference is about 1 MiB whatever the size (the data of the program are made before the first measure), which is what weighs in the two smallest ones.

## Every gate at once (step 7.5)

The gates of phases 1 to 4 on one commit, on the cluster: a copy of the tree per job (two jobs must not share a build folder), and the comparisons where the results of the experiment are.

```bash
for d in boost aode weka1 weka2 posterior webb default har; do rsync -a --delete --exclude '/build_*' --exclude '/.git' ./ warewulf:bayesnet2-level2/final-$d/; done
ssh warewulf
cd ~/bayesnet2-level2
(cd final-boost && sbatch -o level2_out/slurm-%j.txt tests/level2/job_boosting.sh)
(cd final-aode && sbatch -o level2_out/slurm-%j.txt tests/level2/job_aode.sh)
(cd final-weka1 && sbatch --export=ALL,MODEL=XA1DE -J l2-weka1 -o level2_out/weka-%j.txt tests/level2/job_weka.sh)
(cd final-weka2 && sbatch -o level2_out/weka-%j.txt tests/level2/job_weka.sh)
for v in posterior webb default; do (cd final-$v && sbatch --export=ALL,VARIANT=$v -o level2_out/slurm-%j.txt tests/level2/job_a2de.sh); done
(cd final-har && sbatch -o level2_out/har-%j.txt tests/level2/job_har.sh)
# and, with the outputs of every copy in out/<name>:
tests/level2/compare.py out/boost ~/Code/experiments/boosta2de/experiment
tests/level2/compare_aode.py out/aode
tests/level2/compare_a2de.py out/posterior out/webb out/default
tests/level2/compare_har.py out/har
```

Measured on `947a213` (2026-12-20): the eight jobs take about three hours, the one of `har` being the longest (`docs/actas/fase-7.md`).
