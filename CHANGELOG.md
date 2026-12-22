# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [2.1.0] - 2026-12-22

### Added

- **`getHyperparameters()`: the hyperparameters a classifier is using** (Platform#18). `BaseClassifier` gains `virtual nlohmann::json getHyperparameters() const`, which returns a JSON object with every hyperparameter that `setHyperparameters` takes and its value, those by default included. Until now `setHyperparameters` consumed them and there was no way to read them: a result run with `{}` did not say what the model had used, and since 2.0.0 the same `{}` is another model in `XA1DE` and `XA2DE`.
  - **What it returns can be set**: given to `setHyperparameters` of another object of the same class, that object answers the same. The fit does not change it.
  - **Two hyperparameters are left out while they have no value**, both in the boosting ensembles: `seed` without `order: "rand"`, where `setHyperparameters` rejects it, and `select_features` when no feature selection is asked for.
  - **Only what the class takes**: `XBA2DE` does not report the hyperparameters of `Boost` that it fixes (`select_features`, `threshold`, `bisection`, `block_update`, `alpha_block`), and `XA1DE` reports `min_frequency` alone.
  - **The Ld classifiers** report those of the local discretization and those of their model: `parent` in `TANLd` and `SPODELd`, `k` and `theta` in `KDBLd`. `AODELd` reports the defaults of the local discretization and, over them, what its last `setHyperparameters` received.
  - **`TAN` reports `parent: -1`** while the root is the feature with the most mutual information with the class, which is the default.
  - **The float hyperparameters** (`theta`, `ld_proposed_cuts`) are reported with the shortest decimal form that gives the float back: `0.03`, not `0.029999999329447746` (`bayesnet/utils/JsonFloat.h`).
  - **It is not pure**: a classifier written outside the library that derives from `BaseClassifier` goes on compiling and answers `{}`, as `SPnDE` does, which has no hyperparameters.
  - No result changes. New test category `[Hyperparameters]`; `sample/` prints the hyperparameters of the model.

### Fixed

- **`getValidHyperparameters()` of `TANLd` and `SPODELd` includes `parent`**, which their `setHyperparameters` has always taken.

## [2.0.1] - 2026-12-22

### Fixed

- **`XA1DE`, `XA2DE`, `XBAODE` and `XBA2DE` answer `getVersion()` with the version of the library.** Each one kept a number of its own, which 2.0.0 left as it was: `1.0.1` in `XA1DE` and `XA2DE`, `0.9.9` in `XBAODE` and `0.9.11` in `XBA2DE`. They now inherit `getVersion()` from `Classifier`, as every other classifier does, and answer `2.0.1`. Their tests compare with the version CMake configures, not with a literal. No result changes.

## [2.0.0] - 2026-12-21

### Breaking changes of 2.0.0, at a glance

2.0.0 changes numbers, not the shape of the API. [`docs/MIGRATION_2.0.md`](docs/MIGRATION_2.0.md) says what to change in the code that uses the library and how to get back what 1.5.1 gave. The lines R1 to R10 are those of the register of intended numerical changes of the development: nothing else moves a result.

| | What breaks | How 1.5.1 is recovered |
|---|---|---|
| R5 | **`Smoothing_t` is removed.** `fit` takes a `bayesnet::Smoothing` object. `ORIGINAL` is `Smoothing::additive()`; `LAPLACE` and `CESTNIK` are gone | `additive(N)` and `mEstimate(N)`, with `N` the training instances; `CESTNIK` only on the models built on `Network` |
| R1 | **`XA1DE` smooths with one instance per cell by default**, where it used 1/N of an instance | `Smoothing::additive(1.0 / N)` |
| R9 | **`XA1DE` has a frequency limit**, `min_frequency`, 1 by default | `{"min_frequency": 0}` |
| R2 | **`XA2DE` adds up joints**, where it averaged posteriors | `{"aggregation": "posterior"}` |
| R10 | **`XA2DE` has a frequency limit**, `min_frequency`, 1 by default | `{"min_frequency": 0}` |
| R4 | **`order: "rand"` needs `seed`** in the four boosting ensembles, and shuffles differently on every training set | It cannot be recovered |
| R8 | **With the m-estimate the AnDE models of the X family estimate the root as a joint.** Their `CESTNIK` of 1.5.1 has no equivalent | It cannot be recovered |
| R6 | `Network::fit` scales the pseudocount by the sum of the weights. Only for code that calls it with weights that do not add up to 1; the classifiers do not | With weights of 1, `additive(1.0 / N)` |
| R3, R7 | Probabilities of `XA2DE`, and of `TAN`, `KDB`, `SPODE`, `SPnDE`, `TANLd`, `KDBLd` and `SPODELd`, may move in their last bit (up to 2.8e-16). No prediction changes | A tolerance of 1e-9 instead of equality |
| — | `bayesnet/ensembles/Xaode2de.hpp` leaves the library | `XA2DE`, or its engine `Xa2de.hpp` |
| — | `XA1DE` rejects the hyperparameters it does not have, which it took and ignored | Remove them |
| — | **`XSPODE`, `XSP2DE` and `XA1DE` refuse to fit a model that needs more than the physical memory of the machine**: `fit` throws `std::runtime_error` before reserving anything. `XBAODE` and `XBA2DE` fit those models one by one, so it reaches them too | It cannot be turned off. A model that only fitted in swap no longer fits |

### Changed

- **Breaking: `order: "rand"` needs `seed`** in `BoostAODE`, `BoostA2DE`, `XBAODE` and `XBA2DE` (step 6.2 of the 2.0.0 development; line R4 of the register of intended numerical changes). In 1.5.1 the random order was shuffled with a seed fixed in the code, 173, so every fit of a cross validation used the same permutation: it measured one arbitrary order, not the random selection on average.
  - **New hyperparameter `seed`**: an integer, 0 or greater. `setHyperparameters` throws `std::invalid_argument` if `order` is `"rand"` and there is no `seed`, and if there is a `seed` with any other order, where it would have no effect. A call that is rejected changes neither the order nor the seed.
  - **Every training set has its own permutation.** The order is shuffled with the combination of `seed` and the fingerprint of the data that `fit` receives (`bayesnet::randomOrderSeed`, before the validation split of `convergence`): the same data and the same seed give the same permutation, on every platform; another training set or another seed, another one.
  - **The seed used is in the notes**: `Random order: seed <seed>, fingerprint of the training data <16 hexadecimal digits>, shuffled with <number>`.
  - **1.5.1 cannot be recovered**: `seed: 173` does not give its order. The golden values of the `order_rand` variant of the four models are regenerated in a commit of their own (`seed: 1`); every other entry of the net is the same. The seed 271 of the validation split of `convergence` does not change.
- **Fixed: the notes of the boosting ensembles piled up from one fit to the next.** A model fitted twice reported the notes of both fits (`Number of models` twice, for instance). `Boost` now starts every fit without notes and with the status `NORMAL`.
- **Fingerprint of a training set** (step 6.1 of the 2.0.0 development; `bayesnet/utils/Fingerprint.h`). `bayesnet::fingerprint(X, y)` and `bayesnet::fingerprint(dataset)` give a number of 64 bits that is the same for the same data on every platform and with every compiler, and another one as soon as a value, a label, the order of the instances or the shape changes: FNV-1a over the dimensions, `X` and `y`, byte by byte in a fixed order, not `std::hash`. Nothing uses it yet: the boosting ensembles will combine it with `seed` to shuffle with `order: "rand"`, so that every fold has its own permutation. No result changes.
- **`XA2DE` has the frequency limit of Webb and of Weka, and is the A2DE of Weka** (step 4.2 of the 2.0.0 development; line R10 of the register of intended numerical changes). A SP2DE takes part in the prediction of an instance only if the values the instance gives to its two superparents appear together in at least `min_frequency` training instances. With no SP2DE left the answer is that of AODE with the same limit and, with no superparent left either, naive Bayes: what the A2DE of Weka does.
  - **New hyperparameter of `XA2DE`: `min_frequency`**, an integer, 0 or greater; **1 by default**, as in Weka and in `XA1DE`. **0 is no limit and gives what `XA2DE` gave before.** It can be changed in a fitted model. In the engine it is `Xa2de::setMinFrequency`, whose default is 0.
  - **What changes with the default**: the answer for the instances with a pair of values that no training instance has. On its own training data nothing changes, so the regression net does not move. With one feature, where there are no pairs, the answer is that of AODE instead of the uniform distribution.
  - **Against Weka** (AnDE 1.2.1): `XA2DE` with its defaults and `Smoothing::mEstimate()` gives the predictions of the A2DE of Weka with its default options on the seven saved folds, with probabilities within 1e-9; and so it does with limits of 30, of 150 (which leaves the whole test of glass and ten instances of diabetes to AODE) and of 1,000,000 (naive Bayes), for which `tests/data/weka` gains the answers of Weka (`a2de_f30`, `a2de_f150`, `a2de_nb`).
  - The engine keeps the counts of every feature with the class, which AODE and naive Bayes need: a few kilobytes, counted in `bytes()` and in `estimateBytes`.
  - 1.5.1 is `aggregation: "posterior"` with `min_frequency: 0`; `run_a2de.sh` of level 2 asks for both.
- **Breaking: `XA2DE` adds up the joints of its SP2DE, as the A2DE of Webb and of Weka** (step 4.1 of the 2.0.0 development; line R2 of the register of intended numerical changes). The answer was the mean of the posteriors of the pairs of features; it is now the sum of their joint probabilities, normalized once: `P(c | x) = sum_pq P_pq(c, x) / sum_c' sum_pq P_pq(c', x)`.
  - **New hyperparameter of `XA2DE`: `aggregation`**, `"joint"` (default) or `"posterior"`. **`"posterior"` gives what 1.5.1 gave**: the values of the regression net as they were are kept in `tests/data/golden/v151_XA2DE.json` and `XA2DE` with `"posterior"` reproduces them. Any other value throws `std::invalid_argument`. Nothing of the fit depends on it, so it can be changed in a fitted model. In the engine it is `Xa2de::setAggregation`.
  - The joints are added up from their logarithms, with the largest taken out first: with many features every joint is far below the smallest double, and the answer is still a distribution.
  - The golden values of `XA2DE` are regenerated in a commit of their own. On the training data it gets 676 hits instead of 681 on diabetes, 301 instead of 302 on ecoli, 173 instead of 177 on glass and 4367 instead of 4237 on spambase; heart-statlog, iris and liver-disorders keep theirs.
  - `XBA2DE` does not change: it has always combined the posteriors of its models with their significances.
  - Level 2: `run_a2de.sh` asks for `"posterior"`, which is what series S2 was run with.
- **The A2DE engine works out its memory before reserving it, and `XA2DE` has a memory limit** (step 3.5 of the 2.0.0 development).
  - `Xa2de::estimateBytes(cardinalities, classes, instances)` gives what the fitted engine holds (counts, offsets of their blocks and tables of logarithms): it is `bytes()` once fitted, to the byte. `Xa2de::estimateFitBytes` adds what the fit takes for a while. Against the resident memory of the process (`tests/level2/memory.cc`), the estimate is within 0.1 % from 1 GiB up (26.73 GiB for a dataset of the size of `madelon`) and within 5 % down to 18 MiB.
  - **New hyperparameter of `XA2DE`: `max_memory_gb`**, as in `XBA2DE` (1 GB = 2^30 bytes; 0, the default, is the physical memory of the machine). If the fit needs more than the limit, `fit` throws `std::runtime_error` before reserving anything, with the shape of the data, the memory needed and the limit. Before, a model that did not fit ended in a `std::bad_alloc` without context or with the process killed by the system. A `std::bad_alloc` while reserving is reported in the same way.
  - `Xa2de::bytes()` counts the offsets of the blocks too. A fit that fails leaves the engine without a model.
  - No result changes.
- **Breaking: `Xaode2de` leaves the library** (step 3.4 of the 2.0.0 development, retired). `bayesnet/ensembles/Xaode2de.hpp`, the A2DE engine of 1.5.1 with tables of doubles, is no longer installed: nothing in the library used it since `XA2DE` runs on `Xa2de`. It is kept in `tests/Xaode2de.hpp` as the reference of 1.5.1 for the tests. The step planned a path with doubles in the new engine so that `XA2DE` went on accepting weights, but `XA2DE` never used them: in 1.5.1 it already fitted with uniform weights whatever `fit` received, as `XA1DE` does, and it is now stated in both headers. No result changes.
- **The `fit` of the A2DE engine counts in parallel** (step 3.3 of the 2.0.0 development). `TripleCounts::fit` shares the counting out among threads by pairs of features: the task of the pair `j < k` fills its block of pairs and the blocks of the triples `(i, j, k)`, `i < j`, and no other task writes there, so there is nothing to lock. The threads take their turn in the semaphore of the process, as the rest of the library does, so `BAYESNET_MAX_THREADS` and the affinity of the process limit them. `TripleCounts::fit` and `Xa2de::fit` take a last argument, `threads`, with the number of threads; 0, the default, is the limit of the semaphore.
  - **Same result with any number of threads.** The counts are integers and each cell is written by one thread: the tables are the same with 1, 4 and 12 threads, value by value, and `Xa2de` gives the same doubles. The golden values of `XA2DE` do not change.
  - **Time.** Counting 200 features of 3 values in 3,000 instances takes 1.83 s with 1 thread, 0.50 s with 4, 0.22 s with 12 and 0.18 s with 30 (Linux x86-64, 32 CPUs, `-O2`).
- **`make test-tsan`** builds the tests with ThreadSanitizer in `build_Tsan` (new CMake option `ENABLE_TSAN`, which cannot be combined with `ENABLE_SANITIZERS`) and runs them; `opt="[Counts]"` runs a category. The sanitizer runtimes that `make test-asan` and `make test-tsan` need (`libasan`, `libubsan` and `libtsan` with GCC on Fedora) are now documented in `README.md` and `tests/README.md`.
- **`XA2DE` runs on a new engine, `Xa2de`, on integer counts** (step 3.2 of the 2.0.0 development; `bayesnet/ensembles/Xa2de.hpp`). It keeps the counts of `TripleCounts`, once per triple of features, and tables of logarithms indexed by the count: there are no tables of probabilities, and to predict is to look up and add. Every cell of a triple is read once and feeds the three SP2DE that share it. The answer is still the mean of the posteriors of the pairs, as in 1.5.1; the aggregation of Webb comes in phase 4.
  - **Same predictions.** The golden values of `XA2DE` come out the same, value by value, without regenerating them, and the engine agrees with `Xaode2de` and with the brute force reference to 1e-9. The denominator of a child is now the count of the pair, where `Xaode2de` adds up the cells of the child: the same quantity with another rounding in the last bit (line R3 of the register of intended numerical changes).
  - **Memory.** The counts take 1/12 of what the tables of `Xaode2de` take (1/6 over 65,535 training instances).
  - `XA2DE` has always fitted with uniform weights, whatever it received, and still does. `Xaode2de` left the library in step 3.4.
- **`TripleCounts`, the counts of the new A2DE engine** (step 3.1 of the 2.0.0 development; `bayesnet/ensembles/TripleCounts.hpp`). `N(x_i, x_j, x_k, c)` is kept once per triple of features `i < j < k`, where `Xaode2de` keeps it three times, one per feature that is the child, and as an integer of 16 bits (up to 65,535 training instances) or of 32, where `Xaode2de` has doubles: 1/12 of the memory, or 1/6. The pairs `N(x_i, x_j, c)` are kept too. `estimateBytes` gives the memory before reserving it. Nothing uses it yet: `XA2DE` stays on `Xaode2de` until step 3.2, and no result changes.
- **Breaking: `fit` takes a `bayesnet::Smoothing` object instead of the `Smoothing_t` enumeration** (step 1.1 of the 2.0.0 development; line R5 of the register of intended numerical changes). `Smoothing` is a concrete class that is passed by value: it carries the kind of smoothing and its parameter, and it holds the formula. The `fit` signatures keep the same number of arguments; only the type of the last one changes.
  - `Smoothing::additive(alpha = 1)` adds `alpha` instances to every cell of a table; `Smoothing::mEstimate(m = 1)` adds `m` instances to a table, shared among its cells; `Smoothing::none()` is `additive(0)`. `Smoothing::fromString(kind, value)` builds it from `ADDITIVE`, `M_ESTIMATE` or `NONE`, for Platform and PyClassifiers. A default constructed `Smoothing` is `additive(1)`. Negative, infinite or NaN values throw `std::invalid_argument`.
  - `cell(cardinality, W, N)` gives the pseudocount of a cell and `total(cardinality, W, N)` the mass added to the denominator, with `W` the sum of the weights and `N` the number of instances. `kind()`, `value()`, `toString()` and `jointRoot()` describe it.
  - **`Smoothing_t` is removed**: code that uses `Smoothing_t::ORIGINAL`, `LAPLACE`, `CESTNIK` or `NONE` no longer compiles, and `fromString` with one of the old labels throws with what replaces it. `ORIGINAL` is `Smoothing::additive()`. `LAPLACE` and `CESTNIK` were, with weights that add up to 1, `additive(N)` and `mEstimate(N)`, with `N` the number of instances.
  - **No result changes**: with `Smoothing::additive()` every model gives what it gave with `ORIGINAL`, and the golden regression net passes without regenerating any value. The formula was repeated in a `switch` in `Network`, `Xaode`, `Xaode2de`, `XSpode` and `XSp2de`; the five now ask the object. They still take the weights to add up to 1, as 1.5.1 did: the scale by the sum of the weights comes in the next steps.
  - `XA1DE` with `mEstimate` smooths every table with its own cardinality. In 1.5.1 its engine had no case for `CESTNIK` and did not smooth at all, which on a dataset with empty cells (glass) ends in `Can't normalize array. Sum is NaN`. New test in `TestXA1DE.cc`.
- **The smoothing of `Network` follows the scale of the weights** (step 1.2 of the 2.0.0 development; lines R6 and R7 of the register of intended numerical changes). `Network::fit` states the pseudocount in instances and applies it in units of weight: an instance is worth the sum of the weights over the number of instances. In 1.5.1 the pseudocount was 1/N in units of weight whatever the weights added up to.
  - The same weights multiplied by any constant give the same tables: adding up to 1, to the number of instances or to anything else.
  - `mEstimate` works table by table: every table gets `m` instances, shared among the values of its variable.
  - **The classifiers do not change**: they fit their network with weights that add up to 1, where the rule gives what 1.5.1 gave, and the golden regression net passes without regenerating any value. The sum of those weights is 1 only up to rounding, so a probability may move in its last bits.
  - **Changes for whoever calls `Network::fit` with weights that do not add up to 1.** With weights of 1, `Smoothing::additive()` is now one instance per cell (the `LAPLACE` of 1.5.1) and what 1.5.1 gave with `ORIGINAL` is `additive(1.0 / N)`.
- **The smoothing of the X engines follows the scale of the weights** (step 1.3 of the 2.0.0 development). `Xaode`, `Xaode2de`, `XSpode` and `XSp2de` apply the rule that `Network` applies since step 1.2: the pseudocount is stated in instances and an instance is worth the sum of the weights over the number of instances. The same weights multiplied by any constant give the same model.
  - `XSPODE`, `XSP2DE`, `XA2DE`, `XBAODE` and `XBA2DE` train with weights that add up to 1 and do not change: their golden files come out byte for byte the same.
  - **`XA1DE` changes** (line R1 of the register of intended numerical changes). It trains with weights of 1, so in 1.5.1 its default pseudocount was 1/N of an instance per cell, almost none; it is now one instance per cell, as in every other model, and `XA1DE` is the AODE of the brute force reference: the sum of the joints of every SPODE. `Smoothing::additive(1.0 / N)` gives what 1.5.1 gave. Its golden values are regenerated in a commit of their own: on the training data it gets 630 hits instead of 642 on diabetes, 299 instead of 303 on ecoli, 171 instead of 176 on glass, 230 instead of 232 on heart-statlog, 1997 instead of 2000 on mfeat-factors and 4335 instead of 4388 on spambase; iris and liver-disorders keep theirs.
- **With the m-estimate the AnDE family estimates the root as a joint** (step 1.4 of the 2.0.0 development; line R8 of the register of intended numerical changes). `XSPODE`, `XSP2DE`, `XA1DE`, `XA2DE`, `XBAODE` and `XBA2DE` (engines `XSpode`, `XSp2de`, `Xaode` and `Xaode2de`) fitted with `Smoothing::mEstimate(m)` estimate the root of every model as the joint of the class and the superparents, `P(c, x_S) = (n + M / (K |S|)) / (W + M)`, as Webb and Weka do, instead of the product `P(c) P(x_S | c)` with a table each. `M = m W / N`, so the estimate adds up to 1 and does not depend on the scale of the weights. The children do not change: `(n + M / |X|) / (n_parents + M)`.
  - With `mEstimate()` and uniform weights, `Xaode` gives what the A1DE of Weka gives and `XSpode` and `XSp2de` what Weka gives for a single superparent (1e-9).
  - `Smoothing::additive` does not change, and the golden regression net passes without regenerating any value.
  - `Network` has no such joint: there the m-estimate stays table by table. So does `XSP2DE` with `joint_parents` false, whose superparents are independent given the class.
  - **`mEstimate(N)` is no longer the `CESTNIK` of 1.5.1 in these models**: that one had the factorized root. It still is in the models on `Network`.
- **The engine of `XA1DE` computes in logarithms** (step 2.3 of the 2.0.0 development). `Xaode` multiplied probabilities in linear space, starting from `DBL_MAX / n²` to delay the underflow; with enough features every class got 0 and the first class was predicted. It now keeps the logarithms of its tables, adds them per superparent and normalizes the sum of the joints once (log-sum-exp).
  - **No result changes** where the product did not underflow: the golden values of `XA1DE` come out the same without regenerating them, and the engine still agrees with the brute force reference to 1e-9.
  - Without smoothing, an empty table (0 / 0) is a probability of 0 and not NaN. If every class gets 0 the answer is the uniform distribution, and the prediction the first class. `XA1DE` with `Smoothing::none()` no longer ends in `Can't normalize array. Sum is NaN` on glass.
  - The counts are still kept as `double`, once per pair of features, so the engine keeps taking weights of any kind. The integer counts of the plan are left for the engine of `XA2DE`, where they save memory.
- **`XA1DE` has the frequency limit of Webb and of Weka: hyperparameter `min_frequency`** (step 2.4 of the 2.0.0 development; line R9 of the register of intended numerical changes). A SPODE takes part in the prediction of an instance only if the value the instance gives to its superparent appears in at least `min_frequency` training instances. If none does, the prediction is naive Bayes. It counts instances, not weights.
  - **1 by default**, as the A1DE of Weka (`-F 1`): a superparent whose value was never seen in train is left out. This changes the answers for the test instances that have such a value; `{"min_frequency": 0}` takes the limit away and gives what `XA1DE` gave before. The golden values, computed on training data, do not change.
  - With `Smoothing::mEstimate()` and its default hyperparameters, `XA1DE` is the A1DE of Weka: same predictions and probabilities within 1e-9 on every test instance of the seven folds of `tests/data/weka`, also with a limit of 30 and with one that leaves naive Bayes alone.
  - The value must be an integer, 0 or greater; anything else throws `std::invalid_argument`.
  - The engine `Xaode` has `setMinFrequency` and `getMinFrequency`; it starts without a limit.

### Fixed

- **`Xaode`, `XSpode` and `XSp2de` computed the sizes and the positions of their tables with `int` of 32 bits** (BayesNet#60). A table of more than 2^31 - 1 cells overflowed the product, which is undefined behaviour: in practice a wrong size reserved and reads and writes out of range. They are now 64 bits (`size_t` in `Xaode`, `long` in the other two, whose offsets keep -1 for the superparents).
  - **No result changes**: no model of the tests or of the BoostA2DE experiment came near the limit (the largest `XA1DE`, on isolet, has 2.8·10^8 cells per table), and the golden regression net passes without regenerating any value.
  - **New behaviour: a model that does not fit says so before reserving anything.** `XSPODE`, `XSP2DE` and `XA1DE` compare what their tables need at the peak of the fit (the counts and the probabilities of the children in the first two, the two tables of pairs in `XA1DE`) with the physical memory of the machine, and `fit` throws `std::runtime_error` with both figures, as the engine of `XA2DE` does. Before, they reserved whatever the size was. The limit is the physical memory and cannot be set: a model that only fitted in swap no longer fits. `XBAODE` and `XBA2DE` fit these models one by one, so the check is on every model; the budget of the ensemble is still `max_memory_gb` of `XBA2DE`. Code that caught `std::bad_alloc` around `fit` has to catch `std::runtime_error` too. It is in `README.md` and in `docs/MIGRATION_2.0.md`.
  - `Xaode::tableCells(states, classes)` gives the cells of each of its two tables of pairs.
  - New `TestTableSizes.cc` (`[Sizes]`): the sizes of tables of more than 2^31 cells, the error of the three models when they are asked for terabytes (before the fix `XA1DE` ended the process), and the same answers with declared states that the data does not reach.
- **An exception thrown while a model fits or predicts in threads reaches the caller** (BayesNet#62). It was thrown inside a `std::thread` where nobody caught it, and the process ended with `std::terminate`: a value out of range in the data to predict was enough (`std::out_of_range` from the `X` engines), and the caller could not catch it. The thread that failed did not give its slot back to the semaphore either. The eight loops in threads of the library (`ExpClf::predict_spode` and `predict_proba`, `XA2DE::predict_proba`, `XSpode::predict_proba`, `XSp2de::predict_proba` and the fit and the three predictions of `Network`) were copies of the same code and are now one function, `parallelChunks` (`bayesnet/utils/Parallel.h`): it keeps the first exception, skips the chunks that had not started, waits for every thread, gives every slot back and throws the exception again in the thread of the caller. No result changes.
- **`XA1DE` and `XA2DE` answer `predict_proba` with vectors through a pointer to `BaseClassifier`** (BayesNet#73). They declared `predict_proba(const std::vector<std::vector<int>>&)`, which hid the virtual of the base, without `const`, instead of overriding it: through `BaseClassifier`, `Classifier`, `Ensemble` or `Boost` the call reached `Ensemble::predict_proba` and threw `Ensemble has no models to predict with`. The two classes now override the signature of the base; the one with `const` stays as an overload. `XBAODE` and `XBA2DE` were not affected. `XA1DE::predict_proba` with vectors on a model that has not been fitted now throws `Classifier has not been fitted`, as `XA2DE` and `predict` do.
- **`XA1DE` rejects the hyperparameters it does not have** (step 2.1 of the 2.0.0 development). `ExpClf::setHyperparameters` had an empty body, so `XA1DE` took any hyperparameter, known or not, and did nothing with it: a misspelt name or a hyperparameter of another model went unnoticed. It now throws `std::invalid_argument` for anything but the empty object, as the rest of the library does. **Code that passed hyperparameters to `XA1DE` stops working**; they never had any effect. Results do not change and the golden regression net passes without regenerating any value. New test in `TestXA1DE.cc`, written before the change and seen failing.
- **`XSpode`, `XSp2de` and `XA1DE` kept the counts of their previous fit.** A model of these three that was fitted a second time added the new counts to the old ones: the tables were sized with `resize(n, 0.0)`, which only zeroes the new elements, and the engine of `XA1DE` also kept its probabilities and its list of active parents. They now forget the previous fit, as `XA2DE` and the models on `Network` already did.
  - The ensembles create a new model for every iteration, so their results do not change and the golden regression net passes without regenerating any value.
  - `TestBayesModels` fits the same `XSpode` on glass, iris, ecoli and diabetes and had the wrong scores as expected values (iris 0.8533, ecoli 0.6964, diabetes 0.6315). They are now those of `SPODE`, the same model on `Network` (0.9733, 0.8810, 0.8021).
  - New `TestRefit.cc` (`[Refit]`): `SPODE`, `XSpode`, `XSp2de`, `XA1DE` and `XA2DE` fitted twice, and after other datasets, answer exactly as a new model. Written before the fix and seen failing for the three models.

### Tests

- Tests for the lines of the new code that the suite did not reach (step 7.3, the candidate): `Xa2de` predicting from counts of 32 bits (70,000 instances) against the brute force reference; `TripleCounts` without classes; `XA2DE` before fitting and its empty `show`, `topological_order` and `dump_cpt`. Coverage of the lines: 96.9 % (4248 of 4384).
- `TestAnDEOracle.cc` (`[Oracle][XA2DE]`), step 3.2, written before the engine: `Xa2de` against `Xaode2de` with the weights of `XA2DE` on six folds and five smoothings, none included (1e-9, and the same size counters); against the brute force reference with the mean of posteriors (1e-9); values by hand with two and three features; a feature with a single state, a fold without a class, no smoothing and a single feature; integer counts make the answers independent of the order of the instances to the last bit, and of the order of the features to 1e-12; a second fit; and 40 features with joints out of the range of a double, without NaN or null vectors.
- New `TestTripleCounts.cc` (`[Counts]`), written before the class: every cell of every pair and of every triple of iris, glass, ecoli and diabetes against the counts made instance by instance in maps, read in any order of the features; the change from 16 to 32 bits at 65,534, 65,535, 65,536 and 70,000 instances, with a cell that holds them all; two features and one; a second fit; values out of range.
- **`tests/level2/job_sanitizers.sh`** runs `make test-asan`, or `make test-tsan` with `WHAT=tsan`, on the WareWulf cluster as a Slurm job. With ASan and UBSan the whole suite passes there with GCC 14.3.0, building from nothing, in 33 minutes. With ThreadSanitizer it passes in 17 minutes with `tests/level2/tsan-libomp.supp`, which silences the races that the sanitizer reports inside the OpenMP runtime of the libtorch of conda (`libomp`, not built for ThreadSanitizer). `make test-tsan` takes `tsan_options`, to add a list of suppressions.
- **Level 2, every gate on the candidate** (`tests/level2`, `docs/actas/fase-7.md`), on the WareWulf cluster, on `947a213`: the boosting series (1500 of 1500 folds identical to the second execution), `XA1DE` (1000 of 1000 against series S1 and against the audit; 298,323 instances against the A1DE of Weka with no different prediction), `XA2DE` (950 of 950 as 1.5.1 against series S2 and as the A2DE of Webb against the audit; 225,287 instances against the A2DE of Weka with no different prediction) and `har` (50 of 50 folds, peak of 233.2 GiB). New `job_boosting.sh` and `job_aode.sh`, the Slurm jobs of the gates of phases 1 and 2; `job_weka.sh` takes `MODEL=XA1DE`, on the 40 datasets.
- **Level 2, gate of phase 4** (`tests/level2`, `docs/actas/fase-4.md`), on the WareWulf cluster: `XA2DE` against the A2DE of Webb of the audit (950 of 950 folds identical) and against the A2DE of Weka (48 folds of 24 datasets, 225,287 instances, no different prediction, largest difference of probability 2.3e-13); as 1.5.1, with `aggregation: "posterior"` and `min_frequency: 0`, against series S2 (950 of 950); and on `har`, 561 features, the 50 folds of the two runs identical to those of the audit, with a peak of 233.2 GiB. The default frequency limit changes no fold. `run_a2de.sh` runs three variants and `compare_a2de.py` compares them; `weka_a1de.py` becomes `weka_ande.py` and takes `XA2DE` too; `job_weka.sh` and `job_har.sh` are the Slurm jobs, and `compare_har.py` compares `har` with `tests/data/audit/har-a2de.json`.
- **Level 2, gate of phase 3** (`tests/level2`, `docs/actas/fase-3.md`): `XA2DE` on the new engine against series S2 of the second execution, on the WareWulf cluster: 950 of 950 folds identical, in 38 datasets, and `madelon` fitted with a peak of 26.0 GiB of resident memory. `run_a2de.sh` runs the series with fewer folds at once on the datasets whose model takes GiB and writes down the peak of memory; `job_a2de.sh` is the Slurm job. `build.sh` works on macOS too (it asked for `nproc`).
- **Level 2, gate of phase 2** (`tests/level2`, `docs/actas/fase-2.md`): `XA1DE` with the m-estimate against the A1DE of Weka on 80 folds of the 40 datasets of the experiment (298,323 instances, no different prediction, largest difference of probability 9.7e-13); with `ADDITIVE` alpha = 1 and no frequency limit, the 1000 folds of the AODE with normalized weights of the audit; with alpha = 1 / N, the 1000 folds of series S1 of the second execution. `protocol` writes a fold for Weka; new `run_aode.sh`, `compare_aode.py` and `weka_a1de.py`.
- `TestAnDEOracle.cc` (`[Oracle][XA1DE]`), step 2.4, written before the change: the frequency limit of `Xaode` by hand (the limit met exactly, one superparent left, none left and naive Bayes) and against the brute force reference with limits from 1 to more than the instances, both smoothings and weights that are not uniform (1e-9); the reference, the engine and `XA1DE` against the A1DE of Weka with limits of 30 and of 1,000,000 (naive Bayes); `XA1DE` with its defaults against the A1DE of Weka on every test instance. `TestXA1DE.cc`: the hyperparameter and the values it rejects.
  - `tests/data/weka` gains, in every fold, the answers of the A1DE of Weka with those two limits (`a1de_f30`, `a1de_nb`). The answers that were there are the same. With the default limit of 1 no stored fold has a test value that is not in train, so that limit alone did not exercise the code.
  - The brute force reference took naive Bayes out as well when the limit was above the number of instances; naive Bayes has no superparents and is now always valid.
- `TestAnDEOracle.cc` (`[Oracle][XA1DE]`), step 2.3, written before the change: `Xaode` gives what the brute force reference gives when the joint of every SPODE is out of the range of a double (seen failing: every class got 0); it answers a distribution without smoothing (seen failing: NaN); border cases against the reference and by hand (a value never seen in train, a feature with a single state, a fold without one of the classes, an exact tie); the probabilities add up to 1 and do not depend on the order of the instances or of the features; and every SPODE of the engine is the `XSpode` with that superparent (1e-9). `TestXA1DE.cc`: `XA1DE` without smoothing on glass.
- **Level 2 tests** (`tests/level2`, not part of the suite): `protocol` repeats the protocol of the BoostA2DE experiment (5 seeds by 5 stratified folds, `pkilog` fitted on the train of every fold) with the library of this tree and the dataset code of Platform, and `compare.py` requires every fold to be the accuracy of the second execution. At the gate of phase 1, with `ADDITIVE` alpha = 1, the six boosting series on 12 datasets give 1800 of 1800 identical folds (`docs/actas/fase-1.md`).
- `TestAnDEOracle.cc` (`[Oracle][Smoothing]`), step 1.4, written before the change and seen failing: with the m-estimate (m = 1 and 3; weights of 1/N, of 1 and not uniform) `XSpode`, `XSp2de`, `Xaode` and `Xaode2de` agree with the brute force reference to 1e-9; the four give the values computed by hand on the dataset of 5 instances (1e-12), with weights too; `Xaode` gives what the A1DE of Weka gives, and `XSpode` and `XSp2de` what Weka gives for a single superparent without children, on the seven folds (1e-9; the test instances that the frequency limit of Weka treats apart are not compared).
  - `tests/data/weka` gains, in every fold, the answers of Weka for a single superparent: its A1DE on the first feature (`spode_root`) and its A2DE on the first two (`sp2de_root`). The answers that were there are the same.
  - `TestXSPODE.cc` and `TestXSPnDE.cc` used `mEstimate(N)` as the `CESTNIK` of 1.5.1 and have new expected values (R8).
- `TestAnDEOracle.cc` (`[Oracle][Smoothing]`), written before the change and seen failing: the answers of the four engines do not depend on the scale of the weights (additive and m estimate); with weights that are not uniform and do not add up to 1, `XSpode`, `XSp2de`, `Xaode` and `Xaode2de` agree with the brute force reference to 1e-9; `XA1DE` agrees with the AODE of the reference with alpha = 1, and with alpha = 1/N it is what 1.5.1 gave.
- `TestBayesNetwork.cc`: a network built by hand with `addNode` and `addEdge` (a node with two parents included) is fitted with the additive smoothing, the m estimate and no smoothing, with uniform and non uniform weights, and compared with values computed on paper (1e-12); its tables do not depend on the scale of the weights. Written before the change and seen failing. `Test Smoothing A` and `Test Smoothing B`, which use weights of 1, keep their expected values with `additive()`, `mEstimate()` and `additive(1.0 / N)`.
- New `TestSmoothing.cc` (`[Smoothing]`), written before the class: `cell` and `total` against values computed by hand, the exact equivalents of the `LAPLACE` and `CESTNIK` of 1.5.1, the scale rule, degenerate tables, validation, `fromString` and its errors with the old labels. The existing tests that used `LAPLACE` and `CESTNIK` use those equivalents and keep their expected values.
- **Golden regression net** (`TestGolden.cc`, `[Golden]`), the safety net of the 2.0.0 development. The 18 models are fitted on the datasets of `tests/data` and their hits, predictions, first rows of `predict_proba`, size counters, graph, notes and status are compared with reference values generated with 1.5.1 and stored in `tests/data/golden/`; the hyperparameters of the boosted ensembles and of `KDB`, `TAN`, `AODE`, `A2DE`, `XSP2DE` and `XA2DE` have their own entries. The net says that nothing has changed, not that a value is right.
  - The reference is the Linux x86-64 one. Another platform keeps, in `golden_<model>.<platform>.json`, only the entries that differ there.
  - `make golden` regenerates the files (`GOLDEN_MODEL=<model>` limits it to one model). Only when a change of behaviour is intended, in a commit of its own.
  - `tests/README.md` describes the suite and the net. The library is unchanged.
- **Brute force reference of the AnDE family** (`AnDEOracle.h`, `TestAnDEOracle.cc`, `[Oracle]`): SPODE, SP2DE, AODE and A2DE written without any optimization and without code of the engines, with the additive and the m estimates, the two aggregations, weights and the frequency limit of Weka. It agrees with cases computed by hand (1e-12) and with the A1DE and the A2DE of Weka 3.9.3 (package AnDE 1.2.1) on the folds of `tests/data/weka` (same predictions, 1e-9), and `XSpode`, `XSp2de` and `XA2DE` of 1.5.1 agree with it (1e-9).
  - `tests/weka/generate.sh` writes the folds and the answers of Weka. It is not part of the suite.
  - `tests/data/audit` holds the measures of the BoostA2DE experiment audit that the heavy tests of the 2.0.0 development are compared with.
- **`make test-asan`** builds the tests with AddressSanitizer and UndefinedBehaviorSanitizer in `build_Asan` (new CMake option `ENABLE_SANITIZERS`) and runs them. The suite is clean on Linux x86-64 with GCC: no report in 194 test cases.

### Build

- **`make coverage`, `make test-asan` and `make test-tsan` set their build folder up again when it is no longer valid.** They only did it when the folder did not exist, so a folder left from before a change of the dependencies was reused with the configuration that Conan had written then, and the build failed to configure (`Library 'torch' not found in package`). The folder is now set up again if `conanfile.py` is newer than the toolchain that Conan wrote in it; otherwise it is reused and only what changed is compiled. Development tooling only.
- **The Conan option `enable_coverage` did nothing.** `conanfile.py` passed it to CMake as `CODE_COVERAGE`, a variable that nothing reads; the option of `CMakeLists.txt` is `ENABLE_COVERAGE`. It now sets that one (step 7.2 of the 2.0.0 development). `make coverage` did not depend on it: it passes `-DENABLE_COVERAGE=ON` itself. Packaging only: the library is unchanged.
- `make conan-upload` uploads `bayesnet/<version>` to the Cimmeria remote, as in mdlp, folding, ArffFiles and PyClassifiers. The README already listed the target, but the Makefile did not have it. Development tooling only: the library and the recipe revision do not change.

## [1.5.1] - 2026-11-28

### Fixed

- **The prediction threads are limited by the CPUs of the process, not of the node.** `CountingSemaphore` allowed 95% of `std::thread::hardware_concurrency()` threads at once, which counts every CPU of the machine and ignores the CPUs the process may use (Slurm cgroups, `taskset`, `mpirun --bind-to`) and `OMP_NUM_THREADS`.
  - **Why it matters.** Every `predict_proba` of every base model splits the test set into chunks of `min(150, m / limit + 1)` instances and starts a thread for each chunk. With a limit of 364 (a 384 CPU node) and some 1000 instances the chunks hold 3 or 4 instances. The boosted ensembles predict with the whole ensemble in every iteration, so a fold created hundreds of thousands of threads.
  - **Measured** in the BoostA2DE experiments: one process with 8 logical CPUs, where only the number of CPUs the process believes the node has changes from 8 to 384. `fit` per fold takes 3.2 to 5.7 times longer in `XBAODE` and 1.8 to 3.3 times longer in `XBA2DE`, all of it system time; `XBAODE` on qsar-biodeg goes from 28,476 to 766,184 threads in 10 folds. `XA1DE` and `XA2DE`, which predict once per fold, do not change.
  - **Now** the limit is 95% of the CPUs the process may run on: the affinity mask on Linux (`sched_getaffinity`), `hardware_concurrency()` elsewhere. On a machine without restrictions it is the same number as before.
  - **`BAYESNET_MAX_THREADS`**: a positive integer in this environment variable sets the limit; any other value is ignored. It is read once, when the first model is created.
  - Predictions do not depend on the limit: the models, their probabilities and their sizes are those of 1.5.0.
  - New `TestThreadLimit.cc` (`[Threads]`): the available CPUs follow the affinity mask (Linux), the default limit, and the accepted and ignored values of `BAYESNET_MAX_THREADS`.
- **`XSpode::fitx` and `XSp2de::fitx` read past the end of an empty vector.** These entry points train without feature names, and since 1.4.2 `buildModel` looked up the cardinality of each feature with `features[f]` on that empty vector: undefined behaviour, caught as an abort by a hardened libstdc++ (GCC 15 on Fedora) in the tests `Check rest` and `Test to_string and fitx`. `bayesnet::cardinality` gains an overload that takes the list of names and a position and falls back to the training maximum + 1 when there is no name. The ensembles train their models with `fit`, which always has the names, so no result changes.

### Tests

- **`SAMME threshold and amount of say` no longer depends on the compiler.** The case at the threshold used ten instances of weight 0.1 with ten classes: the weighted error of nine misclassified instances is 0.9 or 0.8999999999999999 depending on how the sum is vectorized, so with GCC 15 on x86_64 the model at the threshold was accepted and the test failed. It now uses eight classes and eight instances of weight 1/8, where the errors and the threshold 1 - 1/8 are exact, and checks the error at, above and below the threshold. The two-class case at 0.5 uses four of eight instances for the same reason. The library is unchanged.

### Build

- Version 1.5.1; `sample/` consumes `bayesnet/1.5.1`. No public signature changes and the models, their versions and their predictions are those of 1.5.0. `CountingSemaphore.h` and `bayesnetUtils.h` change inline code, so code built against the headers has to be rebuilt (PyClassifiers, Platform), with no source change.

## [1.5.0] - 2026-11-12

### Added

- **`adaboost` hyperparameter for the four boosted ensembles** ([#50](https://gitea.rmontanana.es/rmontanana/BayesNet/issues/50)), with values `"M1"` (default) and `"SAMME"`.
  - **Why.** AdaBoost.M1 rejects a model when `epsilon_t >= 0.5`. With K classes random guessing has error 1 - 1/K, so in multiclass problems M1 rejects models that are clearly useful, sometimes the very first one. In the BoostA2DE experiments, on volkert (10 classes) the first SPODE had `epsilon_t` = 0.511, the best of the 180 had 0.462 and even the whole AODE had 0.510 on its training data.
  - **`"SAMME"`** (Zhu, Zou, Rosset & Hastie 2009) rejects only when `epsilon_t >= 1 - 1/K` and gives `alpha_t = 0.5 * (ln((1 - epsilon_t) / epsilon_t) + ln(K - 1))`. The factor 1/2 of this implementation is kept, so with two classes SAMME and M1 are the same model. The instance weights are updated as with M1 (see [#51](https://gitea.rmontanana.es/rmontanana/BayesNet/issues/51)).
  - **`"M1"`** keeps the published BoostAODE algorithm; nothing changes unless `"SAMME"` is asked for.
  - **Evidence.** An exploratory comparison on the 23 multiclass datasets of the BoostA2DE experiments, run on XBAODE and XBA2DE with 5 × 5 folds. When M1 stops early, SAMME wins in all 25 folds: volkert +14.2 points with XBAODE, connect-4 +4.8 with XBA2DE. Elsewhere it loses a few tenths. With XBA2DE it is neutral on average (+0.04 points), so the default does not change. See `docs/BoostAODE.md`.
  - New `TestBoostSamme.cc` (`[Boost50]`): accepted and invalid values; threshold and amount of say against the formulas with ten classes; with two classes SAMME gives the same `alpha_t`, rejections and fitted model as M1 (diabetes, four ensembles); on glass (six classes) SAMME rejects no model.

- **`weight_update` hyperparameter for the four boosted ensembles** ([#51](https://gitea.rmontanana.es/rmontanana/BayesNet/issues/51)), with values `"BoostAODE"` (default) and `"AdaBoost"`.
  - **`"BoostAODE"`** keeps the published update: misclassified instances x (1 + e^alpha_t), the rest x (1 + e^-alpha_t). The ratio between them is e^alpha_t, so the model just added keeps a weighted error below 0.5 (sqrt(e) / (sqrt(e) + sqrt(1 - e)), 0.396 for e = 0.3).
  - **`"AdaBoost"`** (Zhou 2012) multiplies them by e^alpha_t and e^-alpha_t, a ratio of e^(2 alpha_t). The model just added ends with a weighted error of 0.5 with `"M1"` and of 1 - 1/K with `"SAMME"`; with `"SAMME"` it is exactly the algorithm of Zhu et al. (2009).
  - **Evidence.** In the same comparison, `"SAMME"` with `"AdaBoost"` did worse than with `"BoostAODE"` on both models. With XBA2DE it was 1.32 points below M1 on average, so the default stays `"BoostAODE"`.
  - New cases in `TestBoostSamme.cc` (`[Boost51]`): accepted and invalid values; the ratio and the weighted error after the update for both rules, with M1 and with SAMME; on glass the first significance is the same with both rules and the ensembles differ afterwards.

## [1.4.3] - 2026-11-08

### Fixed

- **The boosted ensembles kept the model AdaBoost rejects** ([#48](https://gitea.rmontanana.es/rmontanana/BayesNet/issues/48)).
  - **The 1.4.2 behaviour.** When `update_weights` finds `epsilon_t > 0.5`, it returns `alpha_t = 0` and asks to stop. `BoostAODE`, `BoostA2DE`, `XBAODE` and `XBA2DE` added that model to the ensemble anyway, with significance 0. The reference algorithm (Zhou 2012) leaves it out.
  - **When it was the first model.** Every significance was 0, so `predict_average_proba` divided 0 by 0. `predict_proba` returned NaN for every class and `predict` returned class 0 for every instance, with no error. In the BoostA2DE experiments this turned `XBAODE` and `XBA2DE` with `order=rand` into constant predictors on volkert in all 25 folds (10 classes; the first SPODE had `epsilon_t` = 0.51), and `XBAODE` on 5 folds of first-order-theorem-proving.
  - **Now the first rejected model is kept with significance 1.** With a single model, any positive significance gives that model's predictions. The note `First model rejected (alpha_t <= 0): kept with significance 1 as the only model` is added.
  - **Seeding and block updates.** When the rejected unit is the whole ensemble, it is kept with significance 1 and the note `First models rejected (alpha_t <= 0): kept with significance 1` is added. This covers the models seeded by `select_features` and, with `block_update`, the first block.
  - **When a rejected model is not the first.** It is no longer added. Its feature or pair still counts as used, as before, and the note `Models rejected (alpha_t <= 0) and not added: <n>` reports how many were left out. These models had no say in the prediction, so probabilities and predictions do not change. What changes is the number of models, nodes, edges and cells, which counted them, and `XBA2DE`'s memory budget, which charged them.
  - **More frequent than the final stop.** With `bisection` (always on in `XBA2DE`, the default elsewhere), a pack of k models carries on after a rejection. A later model of the same pack resets the stop flag, so rejected models also sat in the middle of ensembles. `XBA2DE` on glass with default settings held 7 of its 25 models with significance 0, 6 of them before the last pack. This release does not change that continuation: it would change the predictions, so it is left as a separate decision.
- **A model with `epsilon_t` exactly 0.5 is rejected too.** It got `alpha_t` = 0.5·ln(1) = 0, a model with no say in the prediction, and was accepted. `update_weights` now rejects `epsilon_t >= 0.5`, that is `alpha_t <= 0`, so no model enters an ensemble with significance 0. The notes say `alpha_t <= 0` for that reason.
- **`Ensemble` throws `std::logic_error` instead of returning NaN** when its significances sum to 0 or it has no models. This applies to the average of probabilities, both overloads, and to voting. No boosted ensemble reaches that state any more; the check guards against future changes.

### Tests

- New `TestBoostRejected.cc` (`[Boost48]`):
  - **The 1.4.2 failure.** On 10 random classes with 6 random features, no model gets below `epsilon_t` = 0.5. For the four ensembles, the first model is now kept with significance 1, the probabilities are finite and add up to 1, and the ensemble predicts what its only model predicts. The same holds for the first block with `block_update` and for the `select_features` seed.
  - **The other rejections.** Six cases on glass and ecoli check that the rejected models are not added and that the probabilities match those of 1.4.2 to 1e-9, as do the correct predictions: `XBA2DE` glass (25 → 18 models), `XBA2DE` ecoli without convergence, `BoostA2DE` ecoli with a rejection in the middle of a pack, `BoostA2DE` glass, `BoostAODE` glass and `XBAODE` glass.
  - **The `Ensemble` guard.** A zero sum of significances and an empty ensemble throw on both `predict_proba` overloads, in probability and in voting mode.
  - **`epsilon_t` = 0.5.** `update_weights` rejects it and leaves the weights as they were; just below 0.5 the model is accepted with a positive significance.
- **Updated expectations.**
  - `Dump CPT` (`BoostAODE` on glass) expects 37592 characters instead of 39929: the ensemble has 8 SPODEs instead of 9, the ninth having been a rejected one.
  - The model versions move so results computed with the fix can be told apart: `XBAODE` 0.9.8 -> 0.9.9 and `XBA2DE` 0.9.10 -> 0.9.11. `BoostAODE` and `BoostA2DE` report the library version.

### Build

- Version 1.4.3; `sample/` consumes `bayesnet/1.4.3`.
- `Boost` gains a protected counter and two helpers (`keepRejectedModel`, `noteRejectedModels`), and `Ensemble` gains `significanceSum`. Code that derives from them has to be rebuilt (Platform), but needs no source change.

## [1.4.2] - 2026-11-07

### Fixed

- **The X family read its probability tables out of range for a value unseen in training** ([#47](https://gitea.rmontanana.es/rmontanana/BayesNet/issues/47)). The four engines (`Xaode` behind `XA1DE`, `Xaode2de` behind `XA2DE`, `XSpode` behind `XBAODE` and `XSp2de` behind `XBA2DE`) sized every feature with its largest *training* value + 1 and ignored the `states` map that `fit` receives, which lists every value of the variable in training and in test (Platform builds it from both partitions). A value present only at prediction time, with a code above every training value, was then indexed past its feature's block: `predict_proba` read another feature's cells or past the end of the table — undefined behaviour that showed up as a segfault in Platform's `b_grid` (`XA1DE` on `splice`, whose rare nucleotide codes D/N/R/S appear once in the whole dataset and always carry the highest codes) and as silent garbage elsewhere. The boosted ensembles were exposed more widely: `Boost` trains each model on 80 % of the training data and validates on the rest, so a value missing from that 80 % also reached the validation predictions that drive the weights and the convergence check. The engines now take each cardinality from the `states` map, with the training maximum + 1 as a lower bound when the map lacks the variable or lists fewer values (`bayesnet::cardinality`), so the unseen value has its own smoothed cell; and `predict_proba` of the four engines checks every value against its cardinality and throws `std::out_of_range` naming the feature instead of reading out of range (`bayesnet::checkInstanceRange`). Results change only where the defect fired — where some feature's map size exceeds its training maximum + 1 — since otherwise both sizes coincide. Model versions move so results computed with the fix can be told apart: `XA1DE` and `XA2DE` 1.0.0 -> 1.0.1, `XBAODE` 0.9.7 -> 0.9.8, `XBA2DE` 0.9.9 -> 0.9.10. `XBA2DE`'s memory estimate already used the `states` map and is now exact rather than an upper bound.
- `Xaode::fit` appended to `states_` without clearing it, so refitting the same object grew the cardinality vector; it is now rebuilt on every fit.

### Tests

- New `TestXUnseenValues.cc`: a synthetic dataset whose feature 0 is trained on codes {0, 1} with a states map of 3, predicted on the unseen code 2, against the same data with the codes of feature 0 rotated so the unseen value becomes 0 (which the old sizing covered). A relabelling of codes cannot change a model, so both must give the same number of cells and the same posteriors; checked for the four engines (`XSpode` with the unseen value in the superparent and in a child, `XSp2de` on two pairs) and the four classifiers. All six cases fail on 1.4.1 (`XA1DE` reports 262 cells against 304). A value outside the map now throws `std::out_of_range`.
- `XSpode`'s `Test instance predict` and `XSp2de`'s `Check rest` predicted the iris instance `{1,2,3,4}`, which lies outside the states of iris (`petalwidth` has 3), and asserted whatever the out-of-range read returned; they now expect `std::out_of_range` for it and predict the in-range `{1,2,2,2}` (class 2 for `XSpode(0)`, 1 for `XSp2de(0,1)`).

### Build

- Version 1.4.2; `sample/` consumes `bayesnet/1.4.2`. No public signature changes; `bayesnet/utils/bayesnetUtils.h` gains two inline helpers and the header-only `Xaode`/`Xaode2de` a private member (the feature names), which changes the size of `XA1DE` and `XA2DE`: code that embeds them has to be rebuilt against 1.4.2, but needs no source change (Platform), and code that does not use the X family is unaffected (PyClassifiers).

## [1.4.1] - 2026-10-31

### Added

- **XBA2DE** and **BoostA2DE** honour the `weightless` hyperparameter, which `Boost::setHyperparameters` has always accepted but only `XBAODE` and `BoostAODE` read. It was silently ignored by the pair-based ensembles, so a weights ablation run of `XBA2DE` was a plain boosted run. With `weightless = true` there is no AdaBoost step at all: the instance weights stay uniform (so the pair ranking from `SelectKPairs` is static and the model never calls `update_weights`, nor predicts on the training set to do so), every model is added with significance 1.0, and the `epsilon_t > 0.5` exit never fires; training stops on convergence, on pair exhaustion or on `max_memory_gb`. `BoostA2DE` also skips the block weight update in this mode, as `BoostAODE` does. `XBA2DE::getVersion` moves from 0.9.8 to 0.9.9. Six new cases in `[XBA2DE]` and `[BoostA2DE]` pin the behaviour: every significance is 1.0 (iris and glass; with `select_features` and with `block_update` for `BoostA2DE`), the weighted run is not uniform and differs from the weightless one, the memory budget and the convergence pruning still stop a weightless run, and a weightless `XBA2DE` with no convergence check on glass uses the 36 pairs and reproduces the size and the score of `XA2DE`.

### Changed

- **`getNumberOfStates()` is the number of cells of the probability tables** for the X family. `XSpode`, `XSp2de`, `Xaode` (`XA1DE`) and `Xaode2de` (`XA2DE`) returned a placeholder (`sum of the feature cardinalities * nFeatures`, marked "purely an example" in `XSp2de`) that measured nothing, and Platform records the value as `depth`. Per SPODE with superparent `s` the size is now `C + C k_s + C k_s sum_{l != s} k_l`; per SP2DE with superparents `i, j` it is `C + C k_i + C k_j + C k_i k_j + C k_i k_j sum_{l != i,j} k_l` (the last term dominates: about `C k^3 (n - 2)` cells with `k` states per feature), with `C` the class cardinality and `k` the cardinalities the engines derive from the training data; `Xaode` sums over its active parents, `Xaode2de` over its `C(n,2)` pairs and `Ensemble` over its models, so `XBAODE`/`XBA2DE` report the tables they keep after pruning. Stored as doubles the model takes `8 * getNumberOfStates()` bytes; this is a size of the model, independent of the implementation, not the resident footprint `XSp2de::memoryFootprint()` reports (counts and probabilities both alive). The formulas are exposed as the static `XSpode::cellsOfSpode(states, statesClass, sp)` and `XSp2de::cellsOfSp2de(states, statesClass, sp1, sp2)`. The `Network` based classifiers are unchanged and keep returning the sum of the node cardinalities.
- `BaseClassifier::getNumberOfStates()` returns `long` instead of `int`, in every override (`Classifier`, `Ensemble`, `ExpClf`, `XA2DE`, `XSpode`, `XSp2de`). A2DE on a few hundred features holds more than 2^31 cells (`philippine`, 308 features, is about 1.5e10), which an `int` cannot represent. Consumers that override the method (Platform's `ExpEnsemble`) have to change the signature.
- Expected values the new metric moves: `XSpode` on iris with superparent 0 is 129 cells (was 64), `XBAODE` on iris 618 (was 256), `XA1DE` on glass 4008 (was 297), `XBA2DE` on iris 2547 (was 384) and on kdd_JapaneseVowels 209313 (was 16968); the `mfeat-factors` case of `XSpode` computes its expectation from the formula. New cross-checks tie the four engines together: `XA1DE` equals the sum of its `XSpode`s, `XA2DE` the sum of its `XSp2de`s, `XBAODE` on iris equals `XA1DE` and `XBA2DE` on iris equals `XA2DE`, and `8 * cells <= memoryFootprint()` for a fitted `XSp2de`.

### Build

- Version 1.4.1; `sample/` consumes `bayesnet/1.4.1` and `fimdlp/3.0.1`, the version the library itself requires since 1.4.0.

## [1.4.0] - 2026-10-14

### Added

- **XBA2DE**: `max_memory_gb` hyperparameter, a working-memory budget for the ensemble in gigabytes (1 GB = 2^30 bytes; default 0.0 = unlimited). The boosting loop now estimates what the next `XSp2de` will hold before building it and stops when it no longer fits, which makes memory a first-class exit condition alongside pair exhaustion and convergence. The budget covers the tables of the accumulated `XSp2de` models only — not the dataset, the metrics or the pair ranking — and the check bounds the *peak* of the candidate (counts and probabilities both alive during `fit`) against the *resident* total of the models already kept, so the ensemble never exceeds the budget at any instant. Stopping this way pushes a `Memory limit reached: N models built, X MiB used of Y MiB budget` note and sets `status = WARNING`, mirroring how `Pairs not used in train` reports an ensemble that did not use every model available to it. A budget too small for even the first model throws `std::runtime_error` rather than returning an empty ensemble.
- **XSP2DE**: `memoryFootprint()` reports the bytes a fitted model holds, and the static `estimateFootprint(states, statesClass, sp1, sp2)` predicts the peak for a pair without building it. Fed the ensemble's `states` map, the estimate is a guaranteed upper bound: the model derives its own cardinalities from the training fold, whose per-feature maxima can only be smaller.
- `benchmark/xba2de_profile`, a stage-by-stage profiler of `XBA2DE` training built behind `ENABLE_BENCHMARK`. `run.sh` records a labelled sweep over synthetic data with a fixed seed and `compare.py` prints per-stage speedups against a recorded baseline, failing if accuracy or the model count move, so "no semantic change" is something the harness checks rather than something a commit claims.

### Fixed

- `BoostA2DE`'s training loop could run forever. It had no "run out of pairs" exit despite claiming one: `pairSelection` is rebuilt in full by `SelectKPairs` at the top of every iteration and nothing ever shrank it, because `featuresUsed` is only ever read (set once by `initializeModels`) and there was no record of pairs already consumed — unlike `BoostAODE`, which pushes each used feature and stops at `featuresUsed.size() == features.size()`, and unlike `XBA2DE`, which keeps a `pairsUsed` set and filters against it. So `pairSelection.size() == 0` was unreachable and the only exits left were `epsilon_t > 0.5` from `update_weights` and, when convergence checking is on, `tolerance > maxTolerance`. With `convergence = false` and `bisection = false` the tolerance never increments, which leaves the weighted error as the sole exit: on macOS, once the conditional-mutual-information fix changed the pair ranking, it stopped being reached and the suite hung in `Order asc, desc & random` until interrupted. The same defect also let the loop re-pick a pair it had already used — on diabetes, 8 features give 28 pairs and it reported 42 models. `BoostA2DE` now keeps a `pairsUsed` set the way `XBA2DE` does, so the accounting closes: with convergence off, diabetes consumes all 28 of its pairs, and glass stops on the weighted error at 20, 10 and 8 models with 16, 26 and 28 pairs unused, 36 either way. Expected values move, three scores up and three down: basic 0.9180 -> 0.9023, voting 0.9667 -> 0.9600, `asc` 0.8131 -> 0.8551, `desc` 0.7804 -> 0.8271, `rand` 0.8505 -> 0.8458, bisection 0.9708 -> 0.9917; `Feature_select FCBF` drops a note, since it no longer eliminates models on convergence.
- `Metrics::conditionalMutualInformation` was not symmetric, and `I(X;Y|C)` is symmetric by definition: all 6 pairs of iris and all 36 of glass disagreed when the arguments were swapped, by up to 1.32. The four-argument `conditionalEntropy` keyed its marginal on `(first, labels)` while the variable being measured was `second`, so it returned `H(Y|X,C)` rather than the `H(X|Y,C)` its own comment describes — and both `conditionalMutualInformation` and `SelectKPairs` subtract it from `H(X|C)`. The two valid forms of the identity are `H(X|C) - H(X|Y,C)` and `H(Y|C) - H(Y|X,C)`; pairing `H(X|C)` with `H(Y|X,C)` mixes one of each, so the result was not a mutual information at all. On glass it was plain to see: `I(0;4|C)` came out as 0.81, which is just `H(X0|C)`, because feature 4 is constant and `H(Si|X0,C) = 0`. The marginal is now keyed on `(second, labels)` and the joint tuple reordered to `(first, second, labels)` so the destructuring reads in the same order as the identity. Two independent checks: the result is now symmetric to ~3e-15, and it agrees to 8 significant digits with `conditionalEdge`, which computes the same quantity by a completely unrelated path (`sum_c p(c) I(Xi;Xj|C=c)`) and disagreed wildly before. The same two degenerate identities the two-argument overload states are stated here too, for the same reason: blocks of pairs tie at exactly zero — 15 of the 36 on glass — and `SelectKPairs`' ranking is decided by the tie-break, so those zeros have to be exact on every platform rather than whatever two implementations of `H(X|C)` happen to differ by.
- `mutualInformation` returned a tiny non-zero value on arm64 for a feature that carries no information. `MI(X, Y) = H(X) - H(X|Y)`, and when `Y` has a single state `H(X|Y)` has to come out as *exactly* `H(X)` — but `entropy()` sums through ATen's `bincount` while `conditionalEntropy()` sums a dense table in a sequential loop, two implementations of the same quantity that are subtracted from one another. Their agreement was an accident of the build: bit-identical on x86_64/libstdc++, not on arm64, where a ~1e-18 residue survived the `std::max(..., 0.0)` clamp. That is decisive rather than negligible, because every edge of a single-state feature ties at exactly zero and the tie-break then defines the result: it is why glass's maximum spanning tree still differed between platforms after the tie-break was made total. `conditionalEntropy` now states the two degenerate identities outright — `H(X|Y) = 0` for constant `X`, `H(X|Y) = H(X)` for constant `Y`, the latter returning the very call that will be subtracted — so the difference is zero by construction on any platform. No value moves on Linux, and the cost is not measurable (`[XBA2DE]` runs in 31.45 s with the change against 31.46 s without).
- Make the test suite platform independent. Verified: 2120 assertions in 139 test cases, green on both Linux x86_64/libstdc++ and macOS arm64/libc++, with the same assertion count on each. Nine assertions failed on Linux/libstdc++ with the values the suite carries, which were generated on macOS/libc++, and the cause was `std::shuffle` in the test helper `ShuffleArffFiles`: the standard does not specify the algorithm, so libstdc++ and libc++ build different permutations from the same `mt19937{173}` seed (verified side by side on one machine — first indices 609 547 894 399 … against 229 782 610 828 …). Every test that subsamples with `shuffle=true` was therefore training on a *different set of rows* per platform, which is all seven `Bisection Best` / `Bisection Best vs Last` cases of `BoostAODE`, `XBAODE`, `BoostA2DE` and `XBA2DE`. It now uses the same specified Fisher-Yates that `folding` 2.0.0 adopted to fix the identical problem for the folds. The same `std::shuffle` was in the library itself, behind `order = "rand"` in all four Boost ensembles, and is replaced by the new `bayesnet::deterministicShuffle`.
- `Mst::kruskal_algorithm` ordered equal-weight edges by `stable_sort` alone, which made the spanning tree depend on the order `addEdge` happened to be called in rather than on the data. On glass, feature `Si` is left with a single state by MDLP, so its eight edges all score exactly 0 and whichever came first entered the tree. The comparator is now a total order (weight descending, then the `(u, v)` endpoints).
- `TAN::buildModel` picked the root with a `sort` that compared mutual information only, so a tie at the maximum was resolved by the standard library. Equal values are now broken by feature index.
- `KDB::add_m_edges` chose the next parent with `torch::argmax`, which is documented to return the first maximal index but decides that through its reduction strategy; rows of the conditional-mutual-information matrix tie in whole blocks at 0 for the same single-state reason. Replaced by an explicit first-maximum scan.
- `Proposal::prepareX` read the **training** matrix instead of the samples being predicted for the features it does not discretize. Only datasets with mixed numeric/nominal features reach that branch, so it affected every `Proposal` user (`TANLd`, `KDBLd`, `SPODELd`, `AODELd`) on such data, in `predict`, `predict_proba` and `score`. Predicting on a set whose sample count differs from the training one threw from torch; predicting on a same-sized set silently substituted the training values into the categorical columns and returned wrong answers. `heart-statlog` is the only dataset in `tests/data` that exercises this, and its cases in `tests/TestBayesModels.cc` are commented out, which is why it went unnoticed.
- `argsort`, `SelectKBestWeighted`, `SelectKPairs` and `L1FS` sorted with comparators that only look at the score, which is not a total order, so libstdc++ and libc++ ranked tied features and pairs differently — and exact ties are common: 15 of 36 pairs on glass, 51 of 78 on heart-statlog, and all 15 on liver-disorders. Ties are now broken by index. `conditionalEntropy` also iterated an `unordered_map` while summing, so the last bits of every mutual information depended on the standard library; it now accumulates in a fixed order. Two numeric defects found on the way are fixed as well: `entropy()` computed through float32 while everything it is combined with is double, and `conditionalEntropy` read the same weight as double on one line and as float on the next. `BoostA2DE` on glass is the only case this moved (`asc` 0.7897 -> 0.7991, `rand` 0.8458 -> 0.8551).
- Qualify `std` names (`map`, `vector`, `pair`, `string`, `ifstream`) in the `Ld` family, `Proposal.h` and the test suite. They only compiled because `<fimdlp/typesFImdlp.h>` leaked a namespace-scope `using namespace std;`, and the republished `fimdlp/3.0.0` dropped it, which broke the release build with 59 errors.
- **XA2DE**: `getVersion` is marked `override`, so the build is free of `-Winconsistent-missing-override` warnings.

### Changed

- Regenerate the expected values the conditional-mutual-information fix moves. Only the pair-based ensembles are affected, since the four-argument `conditionalEntropy` is used by nothing else: `BoostA2DE` and `XBA2DE`, plus the `[Metrics]` cases that pin the quantity itself. `BoostAODE`, `XBAODE`, `A2DE`, `AODE`, `TAN`, `KDB` and the `Ld` variants rank single features or go through `conditionalEdge`, and are untouched. Scores move in both directions and more up than down — `BoostA2DE` basic 0.9115 -> 0.9180, voting 0.9600 -> 0.9667, `asc` 0.7991 -> 0.8131, bisection 0.9833 -> 0.9708; `XBA2DE` `asc` 0.8084 -> 0.8178, `rand` 0.8271 -> 0.8318, bisection 0.9875 -> 0.9958, best 0.9800 -> 0.9833, last 0.9800 -> 0.9900. These are single splits on small datasets, so the individual moves are not evidence either way; what matters is that the ranking is now a mutual information. The `[Metrics]` values move most: the conditional mutual informations on iris drop from the 0-1.32 range to 0.02-0.10, which is the right scale, and the pair ranking reorders completely.
- `KDBLd` on glass is the one score in the suite that is not reproducible across platforms to 1e-5 (x86_64 gets 185 of 214 samples right, arm64 186), so it is asserted within one sample instead of to five decimals. Nothing on that path is near a boundary: the MDLP margins of the local discretization (320 decisions, minimum 9.9e-05 relative against float32's 6e-8), the mutual-information ranking that orders KDB's nodes (minimum relative gap 1.2e-03), the 357 comparisons against `theta` (minimum 5.9e-03), and the score does not move under input perturbations up to 1e-3. Unlike the spanning-tree tie there is no canonical value to impose — local discretization is a fixed-point iteration and two models differing by one sample are equally valid — so the assertion now states what can actually be claimed. It is the only special-cased value in the suite.
- Two new cases pin the invariants the platform divergences broke, instead of pinning a value: `[Metrics]` "A constant feature has exactly zero mutual information" checks that `entropy`, `mutualInformation` in both argument orders, `conditionalMutualInformation` and the `conditionalEdge` entries of a single-state feature are exactly zero — compared with `==`, not `Approx` — and `[MST]` "The maximum spanning tree breaks weight ties by endpoints" checks that an all-equal weight matrix yields the canonical tree and that the result does not depend on the order edges are added in. Either would have caught the arm64 divergence without a golden value.
- Regenerate the expected values the determinism fixes above move, on Linux. The seven subsampling cases change because the subsample is now a different (and platform independent) set of rows: `BoostAODE` and `XBAODE` bisection reach 14 models instead of 5 (210 nodes), `BoostA2DE` 38 instead of 31 (570 nodes), `XBA2DE` 13 instead of 16 (195 nodes). The `rand` order of all four ensembles moves because the shuffle changed, and glass's maximum spanning tree now contains `{0, 4}` instead of `{3, 4}` — both are valid maximum spanning trees, the new one is the canonical pick under the total order. `KDBLd` on glass goes back to 0.864486 (185 of 214), the value the suite carried before it was regenerated on macOS; this is the one divergence left unexplained, see `analisis_portabilidad_tests.md` §7.ter.
- `BoostAODE`'s "weightless vs weighted" test now compares the two ensembles' predictions instead of their accuracies. On the new folds both reach 0.727 on diabetes, so the old `score_weightless != score_weighted` assertion no longer held even though the models genuinely differ — they disagree on 12 of the test samples, with a max probability difference of 0.31.
- `BoostA2DE`'s FCBF case no longer eliminates models on convergence, so it emits 3 notes instead of 4; the case asserts the note count explicitly now.
- Regenerate the nine expected values the `folding` 2.0.0 pass left behind, all in tests that ride on the new folds: the "Bisection Best" and "Bisection Best vs Last" cases of `BoostAODE`, `XBAODE`, `BoostA2DE` and `XBA2DE`, the `asc`/`rand` orders of `BoostA2DE`, and `KDBLd` on glass. The boosting loop now keeps more models before converging (`BoostAODE` 2 -> 5, `XBA2DE` 9 -> 16, `BoostA2DE` 4 -> 31), which is what moves the node and edge counts; the scores move within the same range and mostly up (`BoostAODE` bisection 0.9875 -> 0.9958, `BoostA2DE` bisection 0.9583 -> 0.9833, `BoostA2DE` asc 0.7523 -> 0.7897). These nine failed identically before and after the `arff-files` upgrade, so they are fold churn, not a regression from it.
- **XSP2DE**: `childCounts_` is released at the end of `computeProbabilities()`. It is the dominant block of the model (`states[sp1] * states[sp2] * statesClass * sum of the children cardinalities`) and nothing downstream reads it — every consumer goes through `childProbs_` — so a fitted model now holds roughly half of what it did, which is what lets `max_memory_gb` fit about twice as many models in the same budget. `to_string()` dumps `childProbs_` where it used to dump the counts; that also gives `TestXSPnDE`'s joint-vs-independent comparison real content, since the count tables are identical under both settings and the assertion rested on the printed `jointParents_` flag alone.
- `Metrics::conditionalEntropy` (two-argument overload) no longer reads its inputs value by value through `item<int>()`, four ATen dispatches per sample; counts go into a dense `(X, Y)` table read through accessors. `SelectKPairs` calls it O(n^2) times per boosting round, which made it ~99% of the pair ranking and the pair ranking ~98% of `XBA2DE` training: one ranking at n=40/m=20000 drops from 72.0 s to 0.32 s. Results are unchanged.
- **XSPODE** and **XSP2DE**: `trainModel` reads the dataset through a 2-D accessor instead of `dataset[f][i].item<int>()` m*n times per fit, which takes a single fit at n=80/m=5000 from 0.245 s to 0.0006 s. Batch prediction passed `test_data` to `std::thread` by value, so every 150-sample chunk copied the whole test matrix (some 26 GB of memcpy per prediction at m=100000, n=100); it now goes by `std::cref`, and so do the three remaining ensemble call sites.
- **XBA2DE**: `trainModel` no longer builds `X_train_`, `y_train_`, `X_test_` and `y_test_` with `TensorUtils::to_matrix` on every fit; the boosting loop works on the tensors directly and never read them.

### Build

- Coverage instrumentation is now opt-in, behind the new `ENABLE_COVERAGE` CMake option (default OFF), and `make coverage` builds it in its own `build_Coverage` directory. `make test` builds without it. This is about run time, not build time: with GCC, `-fprofile-arcs -ftest-coverage` makes the suite **16x slower** — 31s against 508s for the same 2120 assertions on an x86_64 Debug build — which is the difference between a test loop you run on every edit and one you avoid. Clang's instrumentation is far cheaper, which is why this only surfaced when the same suite took about 2 minutes on macOS and eight and a half on Linux; the flag that *is* conditioned on the platform, `-fno-default-inline`, turns out to account for 2% of it, and libtorch's 16 OpenMP threads for another 21%. The two flags that accompany the instrumentation (`-fno-elide-constructors`, and `-fno-default-inline` off Darwin) exist to serve gcov's line attribution, so they move under the same option; the suite passes identically without them. Separate directories mean neither configuration forces the other to recompile, so switching between a fast test run and a coverage report costs nothing. `make coverage` is self-contained now — it sets up its directory if missing, builds, runs the instrumented tests and captures the report, where before it depended on `make test` having been run first — and `viewcoverage` and `updatebadge` read from the new directory. `clean-test` takes the build directory to clear, so `make test` and `make coverage` never invalidate each other's binary — they are separate trees, and forcing a relink of the build you did not ask for is pure waste on a machine without ccache; the bare `clean-test` target still clears both. It also removes the stale `.gcda` that otherwise make the next run print "cannot merge previous GCDA file" for every object and bury the test output. `setup_target` now takes its `-D` flags verbatim rather than the bare names, because a target needs to pass two of them. Coverage is now reported with `gcovr` instead of `lcov`/`genhtml`, on both Linux and macOS. `make coverage` runs a single `gcovr` over `build_Coverage`, limited to `bayesnet/` (with `bayesnet/utils/loguru.*` excluded), and writes the HTML report to `build_Coverage/tests/coverage/` plus an lcov-format `coverage.info` for `updatebadge`. `viewcoverage` copies that HTML into `docs/manual/coverage` instead of regenerating it, and `make setup` installs `gcovr`. The gcov it drives is `gcov` on Linux and `xcrun llvm-cov gcov` on macOS, overridable through the `gcovr_gcov` variable. lcov 2.x could not read llvm-cov's output without workarounds. Apple's llvm-cov emulates gcov 4.2, which reports no function end lines, so lcov has to derive them. That derivation failed inside a libtorch header (`end line 109 less than start line 248`). Clang's static initialisers (`__cxx_global_var_init`) come out at line 0, which lcov rejects as a format error. And without end lines a few lines were attributed to the wrong function, which lcov then refused to read back as inconsistent. Getting the capture through took capture-time exclusions, erasing functions, disabling end-line derivation and a repair pass, each one inert under gcc. `gcovr` reads gcov's output directly and derives nothing, so all of that is gone and both platforms run the same command. `gcovr` runs with `--merge-lines`: without it, gcovr 8 emits one record per function for a line shared by several template instances or header inlines, so the same line was counted up to three times (`Proposal.cc` alone had 48 such duplicates on Linux) and the Linux figure fell from lcov's 94.1% to 93.7% with no change in what was covered. With GCC, `ENABLE_COVERAGE` also adds `-fprofile-filter-files=<source>/bayesnet/`, so only the library is instrumented. Without it every out-of-line copy of a libstdc++ or libtorch helper (`string::size`, `map<string,int>` lookups, tensor plumbing) had its own global counters, and the prediction thread pool -- one thread per core, 30 on a 32-thread box -- spent its time bouncing their cache lines between cores: `perf` put the samples on the instruction after each `lock addq` to a `__gcov0` counter. `-fprofile-update=single` is no cure (just as slow, and the racy counters go negative). The instrumented suite drops from 353s to 44s on Linux (36s uninstrumented), `[BoostAODE]` from 177s to 13s, and `make coverage` takes 46s end to end. The report only loses 8 covered lines: the `graph()` default arguments in the classifier headers, whose `std::string` temporary is built in the calling test code. Figures: Linux x86_64/gcc gives 94.1% of lines (3542 of 3765) and 92.5% of functions (405 of 438); macOS arm64/clang gives 93.8% of lines (3969 of 4233) and 91.6% of functions (416 of 454), in 2 minutes. The totals differ because clang instruments closing braces of blocks and loops that gcc does not, so the badge reflects whichever machine last ran `make coverage`.
- Bump `fimdlp` to 3.0.1 and track it in `tests/TestModulesVersions.cc`. Discretization is unchanged: cut points are identical to 3.0.0 on all ten datasets in `tests/data`, so no expected value moves.
- Upgrade `arff-files` from 1.2.1 to 2.0.0, which `fimdlp/3.0.0` now requires — the two cannot coexist in the graph, so this was forced rather than optional. 2.0.0 moves the header to `ArffFiles/ArffFiles.hpp`, puts everything in `namespace ArffFiles` (`ArffFiles::ArffFiles` is the reader), makes the class move-only and keeps all its storage private. The last point is what actually needed work: `ShuffleArffFiles` in `tests/TestUtils.cc` used to subset the data by assigning to the protected `X`, `y` and `attributes` members, and now goes through the non-const `getX()`/`getY()`/`getAttributes()` getters. Parsing is unaffected: the feature matrix and labels 2.0.0 produces are byte-identical to 1.2.1 on all ten datasets in `tests/data`, so no expected value in the suite moves because of this.
- Bring `sample/` onto the same dependency set: `fimdlp/3.0.0`, `folding/2.0.0`, `arff-files/2.0.0`, plus `libtorch/2.7.1` and `bayesnet/1.4.0`. It had been left on `fimdlp/2.1.0`, `folding/1.1.1`, `arff-files/1.2.0`, `libtorch/2.7.0` and `bayesnet/1.2.0`, which no longer resolve together now that `fimdlp/3.0.0` requires `arff-files/2.0.0`. `sample.cc` and `sample_xspode.cc` move to the 2.0 header and namespace. Note that consuming the new set needs a `bayesnet/1.4.0` package built from this release (`make conan-create`), since the previously cached one still declares the old dependencies.
- `benchmark/mdlp_compare` now selects its `arff-files` pin from the `mdlp_version` option, because each `fimdlp` version pins its own and they conflict. `mdlp_bench.cc` supports both APIs behind `ARFF_V2`, which `CMakeLists.txt` defines from the resolved package version, so the harness still compiles the same source against both `fimdlp` versions.
- Upgrade `folding` from 1.1.2 to 2.0.0. The API is source compatible — BayesNet compiles unchanged — but the folds a seed produces are different, which is the whole point of the release: 1.1.x shuffled with `std::shuffle`, which the standard only requires to be uniform, not to pick a particular permutation, so libstdc++ and libc++ built different folds out of the same seed and a cross-validation result was only reproducible on the platform that generated it. 2.0.0 does its own Fisher-Yates, so a seed now identifies the same fold everywhere. Two consequences for us: `folding.hpp` no longer includes `<torch/torch.h>` (its tensor constructor is a template constrained on `numel()`/`data_ptr<int>()`, and `libtorch` moved to `test_requires` in the recipe — harmless here, BayesNet requires `libtorch` directly); and `Boost::buildModel`'s internal validation split plus `RawDatasets`' train/test split both changed, so every expected value in the test suite that rides on those folds was regenerated. Scores move in both directions and stay in the same range — this is a different split, not a worse one. Pin `folding/1.1.3` to reproduce results generated with the 1.1.x folds.
- Upgrade `fimdlp` from 2.1.3 to 3.0.0. 3.0.0 keeps the 2.1.3 API (`fit(samples_t&, labels_t&)`, `transform`, `getCutPoints`) and only adds to it — config structs, move overloads, static `discretize` helpers, typed exceptions — so BayesNet compiles unchanged. Verified with `benchmark/mdlp_compare` over the 10 datasets in `tests/data` with TAN and TANLd: accuracies, MDLP cut points (342 features, max abs diff 0.0) and learnt networks are identical, while discretization time drops 89.5% overall (3516 ms to 368 ms), from -51% on iris to -93% on kdd_JapaneseVowels. End to end the gain is ~2%, since discretization is a small fraction of the total next to `fit`.
- Remove `conandata.yml`. Every entry in it was fictional: the `sha256` fields were the literal string `placeholder_sha256`, and the `github.com/rmontanana/BayesNet` archive URLs all return 404 (including `1.1.2`, a version that was never tagged). It was first repaired with Gitea URLs and verified hashes, then dropped altogether, because nothing reads it: `conanfile.py` packages from `exports_sources` and has no `source()` method, so `conan create` never fetched any of those archives.

### Internal

- `tests/TestBayesModels.cc` reads `ACTUAL_VERSION` from the version CMake writes into `bayesnet/config.h` instead of repeating it as a literal, which went stale at the 1.2.3 -> 1.3.0 bump and failed for every classifier.
- Add `analisis_portabilidad_tests.md`, the measurements behind the platform-independence fixes: the tie census per dataset, the numeric noise from summation order against the narrowest decision margin, and the perturbation sweep.

## [1.3.0] - 2026-08-02

### Added

- **XA1DE**: optimized AODE ensemble built on the new header-only `Xaode` engine, which materializes every SPODE submodel as flat count arrays filled in a single pass instead of going through the `Network` representation.
- **XA2DE**: optimized A2DE ensemble built on the new header-only `Xaode2de` engine. It materializes all C(n,2) pair-superparent SP2DE submodels as flat count arrays and averages their per-pair posteriors in log-space with uniform significance. Its single-pair posterior matches `XSp2de` exactly, and the full model matches the average of `XSp2de` over all pairs.
- `ExpClf`, a shared base for the flat-table experimental ensembles.
- **XSP2DE**: joint superparent model `P(sp1,sp2|c)` (classic A2DE) as the default, behind the new `joint_parents` hyperparameter. The legacy independent factorization `P(sp1|c)*P(sp2|c)` remains available for ablation. `getNumberOfEdges` is mode-aware: 3n-4 independent, 3n-3 joint.
- **XBA2DE**: joint-relevance pair-selection criterion `I(Xi,Xj;C) = I(Xi;C) + I(Xj;C) + beta * (I(Xi;Xj|C) - I(Xi;Xj))`, exposed through the new `beta` hyperparameter (default 1.0). `beta` is the ablation axis: 0 = marginal-relevance sum, 1 = joint relevance, large = pure synergy.
- `BayesMetrics::SelectKPairs` gains a `beta` parameter. A negative `beta` (the default) keeps the legacy CMI-only ranking, so BoostA2DE is untouched. All four mutual-information terms come from the same 3-way (Xi,Xj,C) table, so the new criterion costs nothing extra.
- Add the `weightless` hyperparameter to BoostAODE and XBAODE. When enabled, the Boost ensemble never updates instance weights and every SPODE votes with the same significance (1.0), effectively disabling the AdaBoost reweighting.
- Local discretization implementation review reports.
- Conda and Conan setup in the devcontainer Dockerfile.

### Changed

- **XSPODE** and **XSP2DE**: `predict_proba` now works in log-space, summing log-probabilities and normalizing with log-sum-exp instead of multiplying probabilities and rescaling by a `DBL_MAX / nFeatures^2` constant. This removes the underflow that the old `initializer_` member papered over — relevant because SP2DE's 4-way child tables `p(x|c,sp1,sp2)` are very sparse — and makes both flat-count base classifiers numerically identical. ORIGINAL, LAPLACE and NONE are numerically unchanged.
- **XBA2DE**: feature-selection seeding (CFS/IWSS/FCBF) removed; the ensemble always starts empty and grows only through the boosting loop. This was the sole source of the C(k,2) base-model explosion on high-dimensional datasets. `select_features` and `threshold` are now rejected by `setHyperparameters`.
- **XBA2DE**: bisection is always on, and `block_update` / `alpha_block` are gone. `bisection`, `block_update` and `alpha_block` are now rejected by `setHyperparameters`. The remaining valid hyperparameters are `order`, `convergence`, `convergence_best`, `maxTolerance`, `predict_voting`, `weightless` and `beta`.

### Fixed

- **XSPODE** and **XSP2DE**: `CESTNIK` smoothing was a silent no-op — neither class had a `CESTNIK` case in its smoothing switch, so selecting it fell through to no smoothing at all. It is now a proper m-estimate (m=1, uniform prior) with a per-cell pseudocount of 1/K, where K is the cardinality of the distributed variable, matching the `Network` path. `ORIGINAL` and `LAPLACE` are byte-for-byte unchanged.
- **XBA2DE**: boost without replacement of pairs. The boosting unit in XBA2DE is the pair, not a single superparent, so used *pairs* are now tracked and excluded from future selection (a used pair (A,B) is excluded, but A and B may still pair with other variables). Previously no pairs were tracked at all, so a pair could be re-selected across packs and `SelectKPairs` never emptied, leaving convergence as the only stop condition. Pair exhaustion is now a natural termination criterion.
- Correct the model significance update in BoostAODE when feature selection was used.
- Improve the stopping criterion in the CFS feature selection algorithm.

### Build

- Install `*.hpp` headers as well as `*.h`. `XA1DE.h` and `XA2DE.h` include the header-only flat engines (`Xaode.hpp`, `Xaode2de.hpp`), and the install rule only matched `*.h`, so consumers of the packaged library could not find them.

### Internal

- Add AI agent definitions.
- Add a v2.0 diagnostic report and execution plan.
- Ignore Node/npm artifacts, coverage artifacts and local editor state; stop tracking `.claude/settings.local.json`.

## [1.2.3] - 2025-10-20

### Fixed

- Fix issue in joining the local discretization values of the label and the fathers of a node, not using a separator caused issues when the states of the features contained the same values as the label. i.e. (1,23) and (12,3) both resulted in (123) when joined without a separator.

## [1.2.2] - 2025-08-29

### Fixed

- Fixed an issue with local discretization that was discretizing all features wether they were numeric or categorical.
- Fix testutils to return states for all features:
  - An empty vector is now returned for numeric features.
  - Categorical features now return their unique states.

## [1.2.1] - 2025-07-19

### Internal

- Update Libtorch to version 2.7.1
- Update libraries versions:
  - mdlp: 2.1.1
  - Folding: 1.1.2
  - ArffFiles: 1.2.1

## [1.2.0] - 2025-07-08

### Internal

- Add docs generation to CMakeLists.txt.
- Add new hyperparameters to the Ld classifiers:
  - *ld_algorithm*: algorithm to use for local discretization, with the following options: "MDLP", "BINQ", "BINU".
  - *ld_proposed_cuts*: number of cut points to return.
  - *mdlp_min_length*: minimum length of a partition in MDLP algorithm to be evaluated for partition.
  - *mdlp_max_depth*: maximum level of recursion in MDLP algorithm.
  - *max_iterations*: maximum number of iterations of discretization-build model loop.
  - *verbose_convergence*: display status messages during the convergence process.
- Remove vcpkg as a dependency manager, now the library is built with Conan package manager and CMake.
- Add `build_type` option to the sample target in the Makefile to allow building in *Debug* or *Release* mode. Default is *Debug*.

## [1.1.1] - 2025-05-20

### Internal

- Fix CFS metric expression in the FeatureSelection class.
- Fix the vcpkg configuration in building the library.
- Fix the sample app to use the vcpkg configuration.
- Refactor the computeCPT method in the Node class with libtorch vectorized operations.
- Refactor the sample to use local discretization models.

### Added

- Add predict_proba method to all Ld classifiers.
- Add L1FS feature selection methods to the FeatureSelection class.

## [1.1.0] - 2025-04-27

### Internal

- Add changes to .clang-format to adjust to vscode format style thanks to <https://clang-format-configurator.site/>
- Remove all the dependencies as git submodules and add them as vcpkg dependencies.
- Fix the dependencies versions for this specific BayesNet version.

## [1.0.7] 2025-03-16

### Added

- A new hyperparameter to the BoostAODE class, *alphablock*, to control the way &alpha; is computed, with the last model or with the ensmble built so far. Default value is *false*.
- A new hyperparameter to the SPODE class, *parent*, to set the root node of the model. If no value is set the root parameter of the constructor is used.
- A new hyperparameter to the TAN class, *parent*, to set the root node of the model. If not set the first feature is used as root.
- A new model named XSPODE, an optimized for speed averaged one dependence estimator.
- A new model named XSP2DE, an optimized for speed averaged two dependence estimator.
- A new model named XBAODE, an optimized for speed BoostAODE model.
- A new model named XBA2DE, an optimized for speed BoostA2DE model.

### Internal

- Optimize ComputeCPT method in the Node class.
- Add methods getCount and getMaxCount to the CountingSemaphore class, returning the current count and the maximum count of threads respectively.

### Changed

- Hyperparameter *maxTolerance* in the BoostAODE class is now in [1, 6] range (it was in [1, 4] range before).

## [1.0.6] 2024-11-23

### Fixed

- Prevent existing edges to be added to the network in the `add_edge` method.
- Don't allow to add nodes or edges on already fiited networks.
- Number of threads spawned
- Network class tests

### Added

- Library logo generated with <https://openart.ai> to README.md
- Link to the coverage report in the README.md coverage label.
- *convergence_best* hyperparameter to the BoostAODE class, to control the way the prior accuracy is computed if convergence is set. Default value is *false*.
- SPnDE model.
- A2DE model.
- BoostA2DE model.
- A2DE & SPnDE tests.
- Add tests to reach 99% of coverage.
- Add tests to check the correct version of the mdlp, folding and json libraries.
- Library documentation generated with Doxygen.
- Link to documentation in the README.md.
- Three types of smoothing the Bayesian Network ORIGINAL, LAPLACE and CESTNIK.

### Internal

- Fixed doxygen optional dependency
- Add env parallel variable to Makefile
- Add CountingSemaphore class to manage the number of threads spawned.
- Ignore CUDA language in CMake CodeCoverage module.
- Update mdlp library as a git submodule.
- Create library ShuffleArffFile to limit the number of samples with a parameter and shuffle them.
- Refactor catch2 library location to test/lib
- Refactor loadDataset function in tests.
- Remove conditionalEdgeWeights method in BayesMetrics.
- Refactor Coverage Report generation.
- Add devcontainer to work on apple silicon.
- Change build cmake folder names to Debug & Release.
- Add a Makefile target (doc) to generate the documentation.
- Add a Makefile target (doc-install) to install the documentation.

### Libraries versions

- mdlp: 2.0.1
- Folding: 1.1.0
- json: 3.11
- ArffFiles: 1.1.0

## [1.0.5] 2024-04-20

### Added

- Install command and instructions in README.md
- Prefix to install command to install the package in the any location.
- The 'block_update' hyperparameter to the BoostAODE class, to control the way weights/significances are updated. Default value is false.
- Html report of coverage in the coverage folder. It is created with *make viewcoverage*
- Badges of coverage and code quality (codacy) in README.md. Coverage badge is updated with *make viewcoverage*
- Tests to reach 97% of coverage.
- Copyright header to source files.
- Diagrams to README.md: UML class diagram & dependency diagram
- Action to create diagrams to Makefile: *make diagrams*

### Changed

- Sample app now is a separate target in the Makefile and shows how to use the library with a sample dataset
- The worse model count in BoostAODE is reset to 0 every time a new model produces better accuracy, so the tolerance of the model is meant to be the number of **consecutive** models that produce worse accuracy.
- Default hyperparameter values in BoostAODE: bisection is true, maxTolerance is 3, convergence is true

### Removed

- The 'predict_single' hyperparameter from the BoostAODE class.
- The 'repeatSparent' hyperparameter from the BoostAODE class.

## [1.0.4] 2024-03-06

### Added

- Change *ascending* hyperparameter to *order* with these possible values *{"asc", "desc", "rand"}*, Default is *"desc"*.
- Add the *predict_single* hyperparameter to control if only the last model created is used to predict in boost training or the whole ensemble (all the models built so far). Default is true.
- sample app to show how to use the library (make sample)

### Changed

- Change the library structure adding folders for each group of classes (classifiers, ensembles, etc).
- The significances of the models generated under the feature selection algorithm are now computed after all the models have been generated and an &alpha;<sub>t</sub> value is computed and assigned to each model.

## [1.0.3] 2024-02-25

### Added

- Voting / probability aggregation in Ensemble classes
- predict_proba method in Classifier
- predict_proba method in BoostAODE
- predict_voting parameter in BoostAODE constructor to use voting or probability to predict (default is voting)
- hyperparameter predict_voting to AODE, AODELd and BoostAODE (Ensemble child classes)
- tests to check predict & predict_proba coherence

## [1.0.2] - 2024-02-20

### Fixed

- Fix bug in BoostAODE: do not include the model if epsilon sub t is greater than 0.5
- Fix bug in BoostAODE: compare accuracy with previous accuracy instead of the first of the ensemble if convergence true

## [1.0.1] - 2024-02-12

### Added

- Notes in Classifier class
- BoostAODE: Add note with used features in initialization with feature selection
- BoostAODE: Add note with the number of models
- BoostAODE: Add note with the number of features used to create models if not all features are used
- Test version number in TestBayesModels
- Add tests with feature_select and notes on BoostAODE

### Fixed

- Network predict test
- Network predict_proba test
- Network score test
