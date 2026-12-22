# BayesNet tests

The suite uses [Catch2](https://github.com/catchorg/Catch2). The executable is `TestBayesNet`, in `build_Debug/tests/`.

```bash
make debug                                  # configure
make test                                   # build and run the whole suite
make test opt="-s"                          # verbose
build_Debug/tests/TestBayesNet "[Models]"   # one category
```

Categories: `[A2DE] [BoostA2DE] [BoostAODE] [XSPODE] [XSPnDE] [XBAODE] [XBA2DE] [XA1DE] [XA2DE] [Classifier] [Ensemble] [FeatureSelection] [Metrics] [Models] [Modules] [Network] [Node] [MST] [Threads] [Golden] [Oracle] [Smoothing] [Refit] [Counts] [Hyperparameters] [Fingerprint] [Seed] [Sizes]`.

## Sanitizers

```bash
make test-asan                    # AddressSanitizer and UndefinedBehaviorSanitizer, in build_Asan
make test-tsan                    # ThreadSanitizer, in build_Tsan
make test-tsan opt="[Counts]"     # one category
```

Each target configures its build the first time (`ENABLE_SANITIZERS` and `ENABLE_TSAN` of CMake, which cannot be combined). Only the code of the library and of the tests is instrumented; libtorch and the other dependencies are the binaries of the Conan cache.

They need the sanitizer runtimes of the compiler. With GCC on Fedora and RHEL they are packages of their own, and without them the tests do not link (`cannot find /usr/lib64/libtsan.so`):

```bash
sudo dnf install libasan libubsan libtsan
```

On Debian and Ubuntu they are installed with `g++`; on macOS they come with Apple clang, where LeakSanitizer does not exist and `make test-asan` runs with `detect_leaks=0`.

## Golden regression net (`[Golden]`, `TestGolden.cc`)

The net answers one question: **has anything changed since BayesNet 1.5.1?** It does not say that a value is right. Whether a value is right is the job of the other tests and of the independent oracles (hand computed cases, brute force, Weka).

Every model is fitted with its default hyperparameters on the datasets of `tests/data`, predicts the same data, and this is compared with the stored reference:

| Field | What it is | Comparison |
|---|---|---|
| `samples`, `hits` | Instances and correct predictions (the score is `hits / samples`) | Exact |
| `predict`, `predict_hash` | First 20 predictions, and FNV-1a (64 bits) of all of them | Exact |
| `predict_proba` | First 10 rows of `predict_proba`, with all their digits | 1e-9 (1e-6 when the model returns float32) |
| `nodes`, `edges`, `states`, `class_states` | Size counters | Exact |
| `graph_hash` | FNV-1a of the lines of `graph()`: every edge of every model | Exact |
| `notes`, `status` | Notes and status left by `fit` | Exact |

There are three test cases:

- **Default hyperparameters**: the 18 models on the datasets each one can afford in a Debug build:

  | Models | Datasets |
  |---|---|
  | All | iris, glass, ecoli, diabetes, heart-statlog, liver-disorders |
  | `TAN`, `KDB`, `SPODE`, `SPnDE`, `XA2DE` | and spambase (57 features) |
  | `XA1DE` | and spambase, mfeat-factors (216 features) |
  | `XBAODE` | and spambase, letter (20,000 samples, 26 classes) |
  | `XSPODE`, `XSP2DE` | and spambase, mfeat-factors, letter |
  | `AODE`, `A2DE`, `BoostAODE`, `BoostA2DE`, `XBA2DE`, `TANLd`, `KDBLd`, `SPODELd`, `AODELd` | only the six light ones: a fit on spambase takes minutes in a Debug build (more than five for `AODE` and `BoostA2DE`) |

  kdd_JapaneseVowels is not used: its class is not the last attribute and `RawDatasets` takes a continuous attribute as the class.
- **Boosting hyperparameters**: `select_features` with CFS, IWSS and FCBF, `block_update`, `alpha_block`, `weightless`, `convergence`, `convergence_best`, `bisection`, `order` (`asc` and `rand`), `predict_voting`, `adaboost` and `weight_update`, for `BoostAODE` and `XBAODE` on diabetes and for `BoostA2DE` and `XBA2DE` on glass. `XBA2DE` fixes `select_features`, `bisection`, `block_update` and `alpha_block` and rejects them, so it has 9 variants, with its own `beta`; the other three have 14.
- **Other hyperparameters**: `k` and `theta` of `KDB`, `parent` of `TAN`, `predict_voting` of `AODE` and `A2DE`, `joint_parents` of `XSP2DE` and `XA2DE`.

The three cases take 75 s on a Debug build without coverage (32 hardware threads); the rest of the suite takes about 30 s.

Two things the net does not see:

- `AODELd` returns the share of its models that vote for each class, not an average of probabilities, so a small change in the estimates does not move its `predict_proba`. Its base models are covered by `SPODELd`.
- A change that leaves predictions, the first 10 rows of probabilities, sizes, graph and notes untouched.

The net was seen failing before it was trusted: multiplying the pseudocount of `Network` by 1.001 turns red the 11 models built on `Network` whose probabilities are averages (all but `AODELd`) and leaves green the X models, which do not use it.

### Reference files

`tests/data/golden/golden_<model>.json`, generated with BayesNet 1.5.1 (commit `0fb155b`) on Linux x86-64 with GCC. Each file records the version and the platform that wrote it. Generating twice gives the same files byte for byte.

### Other platforms

The reference is the Linux one everywhere. A platform where some entry differs has its own file, `golden_<model>.<platform>.json` (for example `golden_KDBLd.darwin-arm64.json`), **with only the entries that differ there**: those replace the reference ones on that platform, and the file is the list of known differences between platforms. `make golden` on a platform other than Linux x86-64 writes these files, and removes the ones that are no longer needed.

A difference between platforms is not a defect by itself (floating point ties in the mutual information rankings are broken differently by each libtorch build), but each one is listed in the table below with its cause. Measured with 1.5.1 on macOS 27.2 arm64 with Apple clang 21: of the 180 entries of the net, 2 differ, both in the local discretization of glass.

| Model | Entry | Platform | Difference | Cause |
|---|---|---|---|---|
| `KDBLd` | glass | darwin-arm64 | `states` 63 → 59; `hits` 185 → 186; one prediction; the 60 stored probabilities, by up to 3.9e-02. Same graph, nodes, edges and notes | The local discretization of glass ends with 4 intervals fewer on arm64. It is the difference already studied in `analisis_portabilidad_tests.md` (section 7.quinquies), where no decision near a boundary was found |
| `AODELd` | glass | darwin-arm64 | `states` 469 → 467. Predictions, probabilities, graph, nodes, edges and notes are the same | The same local discretization, in its SPODELd models: 2 intervals fewer. It does not reach the votes |

### Regenerating

```bash
make golden    # GOLDEN_GENERATE=1 ./TestBayesNet "[Golden]"
```

**Only when a change of behaviour is intended**, in a commit of its own that explains the change. During the 2.0.0 development that explanation is a row of the register of intended numerical changes of the development plan; any other difference is a defect. No pull request is merged with the net in red.

### Values of 1.5.1 that are kept

`tests/data/golden/v151_XA2DE.json` holds the values that `XA2DE` gave in 1.5.1, as `golden_XA2DE.json` had them before `XA2DE` began to add up joints (line R2 of the register). `XA2DE` with `aggregation: "posterior"` and `min_frequency: 0` has to go on giving them. `make golden` does not write that file.

## Reference of the AnDE family (`[Oracle]`, `TestAnDEOracle.cc`)

`AnDEOracle.h` is the definition of SPODE, SP2DE, AODE and A2DE (Webb et al. 2005, 2012) written without any optimization: one model per set of superparents, counts in maps, a loop over the models to predict. It is for the tests only and shares no code with the engines of the library. It has both estimates (`ADDITIVE` and `M_ESTIMATE`, with every pseudocount in instances and scaled by the sum of the weights over the number of instances), both aggregations (sum of joints, as Webb, and mean of posteriors, as BayesNet 1.5.1), weights, and the frequency limit of Weka with its fall back (A2DE to AODE to naive Bayes). It is a port of `referencia/ande.py` of the BoostA2DE experiment audit.

The oracle is trusted because it agrees with three things that do not depend on it:

| Test case | Against | Tolerance |
|---|---|---|
| SPODE, AODE and weights computed by hand | The arithmetic written in the comments of the test, on a dataset of 5 instances: both estimates, two values of each parameter, weights that are not uniform, a value never seen in train, the frequency limit and the fall back to naive Bayes | 1e-12 |
| Properties of the algorithm | Probabilities that add up to 1; the order of the instances and of the features does not matter; with two features A2DE is its only SP2DE; the result does not depend on what the weights add up to | 1e-12 |
| The A1DE and the A2DE of Weka | The folds of `tests/data/weka`, with `M_ESTIMATE` m = 1, sum of joints and frequency limit 1 (the default options of Weka, `-F 1 -M 1.0`). A1DE on the seven folds; A2DE on six (the 1,596 pairs of spambase take minutes with the maps of the oracle) | Same predictions, 1e-9 |

And it is used on the library: `XSpode`, `XSp2de` and `XA2DE` of 1.5.1 with the `ORIGINAL` smoothing give, to 1e-9, what the oracle gives with `ADDITIVE` alpha = 1 (and the mean of posteriors, for `XA2DE`). Since 2.0.0 (`[Oracle][Smoothing]`), with weights of any scale: the four engines (`XSpode`, `XSp2de`, `Xaode`, and `Xaode2de`, the A2DE engine of 1.5.1, which since step 3.4 is not in the library but in `tests/Xaode2de.hpp`, as a reference) agree with the oracle to 1e-9 with `ADDITIVE` and with `M_ESTIMATE`, whose root is the joint of the class and the superparents; they give the values computed by hand for the m-estimate (1e-12); and with `M_ESTIMATE` m = 1 `Xaode` gives what the A1DE of Weka gives and `XSpode` and `XSp2de` what Weka gives for a single superparent (1e-9). The library has no frequency limit yet, so the test instances with a value (or a pair of values, for `sp2de_root`) that does not appear in train are not compared with Weka. `XA1DE` trains with weights of 1 and is the AODE of the oracle; what it gave in 1.5.1 is alpha = 1/N.

The engine of `XA1DE` in logarithms (`[Oracle][XA1DE]`): the same answers as the oracle where the joints are out of the range of a double; a distribution without smoothing; a value never seen in train, a feature with a single state, a fold without one of the classes and an exact tie (which goes to the first class); the invariants of the algorithm; and every SPODE of the engine against the `XSpode` with that superparent. The engine of `XA2DE` on integer counts (`[Oracle][XA2DE]`): the same answers as the engine of 1.5.1 (`Xaode2de`) and as the oracle with the mean of posteriors, values by hand with two and three features, border cases and the invariants of the algorithm. The frequency limit (`min_frequency`): by hand, against the oracle with several limits and weights that are not uniform, and the oracle, the engine and `XA1DE` against the A1DE of Weka with limits of 1, 30 and 1,000,000.

## Reference data

### Folds and answers of Weka (`tests/data/weka`)

One file per dataset: a discretized train and test, and the class distribution that the A1DE and the A2DE of Weka 3.9.3 (package AnDE 1.2.1, by N. Zaidi; default options) give for every test instance. Also what Weka gives for a single superparent without children, which is the root of the model alone: its A1DE on the first feature (`spode_root`) and its A2DE on the first two (`sp2de_root`). And its A1DE with two other frequency limits: 30 instances (`a1de_f30`), which leaves some superparents out, and 1,000,000 (`a1de_nb`), which leaves none and is naive Bayes for every instance. And its A2DE with three: 30 (`a2de_f30`), which leaves pairs out; 150 (`a2de_f150`), which leaves some instances without pairs (the whole test of glass, ten instances of diabetes), answered by its A1DE with the same limit; and 1,000,000 (`a2de_nb`), naive Bayes. The fold is fold 0 of `folding::StratifiedKFold(5, y, 271)` of the dataset of `tests/data`, discretized with mdlp on the whole dataset by `RawDatasets`. The data is stored, and not computed again by the tests, so that the reference does not depend on the discretization giving the same cut points on every platform. `tests/weka/generate.sh` writes the files (it needs Java, Weka and the AnDE package; it is not part of the suite) with `tests/weka/WekaAnDE.java`.

| File | Train / test | Features | Classes | SHA-256 |
|---|---|---|---|---|
| `weka/diabetes.json` | 614 / 154 | 8 | 2 | `2511a8882806cfbcc72326fa7c6d04171575873cd630fae837c81c0e8924f30e` |
| `weka/ecoli.json` | 268 / 68 | 7 | 8 | `5bf4c3fc7935f2d797465961d70cf993506badcc78b6289febda2728b1183edc` |
| `weka/glass.json` | 172 / 42 | 9 | 6 | `ffd8128fb06fbd314f4df5b546e15b0f8400e2f4821dd2436afd35d6acbcacf5` |
| `weka/heart-statlog.json` | 216 / 54 | 13 | 2 | `7bc54be4278d90bd605e08a531611002faeabccae6607ed2c629ded44a74dd9a` |
| `weka/iris.json` | 120 / 30 | 4 | 3 | `0e2055d505e714563b0e6cd65ac3a8104a9e0ec0d627b2640514c78e965232a5` |
| `weka/liver-disorders.json` | 276 / 69 | 6 | 2 | `b7910086a461d4bf7b869713105d0556815c0df75a26bd72eb41a1fcd7f8aa2a` |
| `weka/spambase.json` | 3680 / 921 | 57 | 2 | `3ef19e3381a053173dd853edeb247375935107f8a1522f98d91b92f094c3e046` |

### Measures of the BoostA2DE experiment audit (`tests/data/audit`)

References of the heavy tests of the 2.0.0 development, which need the datasets and the folds of the experiment and are not part of the suite. Copied from `evidencia/` of the audit (branch `auditoria`, commit `56488d1`), with the JSON written without spaces and nothing else changed.

| File | What it holds | SHA-256 |
|---|---|---|
| `audit/contrafactual-aode.json` | AODE of 1.5.1 (`XA1DE`) and AODE with normalized weights (`XA1DE_norm`): accuracy of each of the 25 folds (5 seeds x 5 folds) of the 40 datasets of the experiment | `a290386abb761c1fc64288e49216e00f50b5d596836b89fb62882f1a19e716ea` |
| `audit/contrafactual-a2de.json` | A2DE with the mean of posteriors (1.5.1), with the sum of joints (Webb) and with the sum of joints and frequency limit 1: accuracy of each of the 25 folds of 38 datasets | `dd335bd5a98013e51629e179977c077d84cb4894bdaec8b6df8fb3eaa6395530` |
| `audit/weka-a1de.json` | Engine of the audit against the A1DE of Weka: 80 folds of 40 datasets, 298,323 instances, no different prediction, largest difference of probability 2.9e-12 | `70500d8ddfd9dadd9fd8dcd198c58ff0bce2f5ea54bd40a934e0914de2792794` |
| `audit/weka-a2de.json` | Engine of the audit against the A2DE of Weka: 2 folds of each dataset, with the ones where Weka fails (out of memory, sum zero, NaN in semeion) | `0a7e2fdd89b090e9e1db8ba874f53ba4861704a4696d357fa75ccf27b639b265` |

## Level 2 tests (`tests/level2`)

Heavy checks that need the datasets and the results of the BoostA2DE experiment. They are not part of the suite: they are run when a phase of the 2.0.0 development is closed. See `tests/level2/README.md`.
