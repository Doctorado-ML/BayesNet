# Migrating from BayesNet 1.5.1 to 2.0.0

BayesNet 2.0.0 changes numbers, not the shape of the API: the smoothing, the
AODE and A2DE of the X family, and the random order of the boosting ensembles.
The refactoring of the API that was once planned under the name "2.0" is not
part of it.

This guide lists what stops compiling, what gives other numbers, and how to get
back what 1.5.1 gave where that is possible. The full account of every change
is in [`CHANGELOG.md`](../CHANGELOG.md).

- [At a glance](#at-a-glance)
- [1. The smoothing is an object](#1-the-smoothing-is-an-object)
- [2. `XA1DE`](#2-xa1de)
- [3. `XA2DE`](#3-xa2de)
- [4. `order: "rand"` needs `seed`](#4-order-rand-needs-seed)
- [5. Things that left the library, and a new refusal](#5-things-that-left-the-library)
- [6. Reproducing 1.5.1, model by model](#6-reproducing-151-model-by-model)
- [7. Every intended numerical change](#7-every-intended-numerical-change)
- [8. What is new and breaks nothing](#8-what-is-new-and-breaks-nothing)

## At a glance

| What you have | What happens in 2.0.0 | What to do |
|---|---|---|
| `Smoothing_t::ORIGINAL` (or any other label) in a call to `fit` | It does not compile: `Smoothing_t` is gone | `bayesnet::Smoothing::additive()`. See [section 1](#1-the-smoothing-is-an-object) |
| `"ORIGINAL"`, `"LAPLACE"` or `"CESTNIK"` as text | `Smoothing::fromString` throws, and says what replaces it | `"ADDITIVE"`, `"M_ESTIMATE"` or `"NONE"`, with a value |
| `XA1DE` with its defaults | Other numbers: it smooths with one instance per cell, and has a frequency limit of 1 | Nothing, if you want AODE as published. For 1.5.1, [section 2](#2-xa1de) |
| `XA2DE` with its defaults | Other numbers: it adds up joints, and has a frequency limit of 1 | Nothing, if you want A2DE as published. For 1.5.1, [section 3](#3-xa2de) |
| `{"order": "rand"}` in a boosting ensemble | `setHyperparameters` throws | Add `"seed"`. 1.5.1 cannot be reproduced: [section 4](#4-order-rand-needs-seed) |
| `#include <bayesnet/ensembles/Xaode2de.hpp>` | The header is gone | `XA2DE`, or the engine `Xa2de`. [Section 5](#5-things-that-left-the-library) |
| `CESTNIK` on `XSPODE`, `XSP2DE`, `XBAODE` or `XBA2DE` | No equivalent | [Section 1](#m_estimaten-is-not-always-the-cestnik-of-151) |
| A model of the X family larger than the memory of the machine | `fit` throws `std::runtime_error` before reserving anything, where 1.5.1 tried | [Section 5](#models-that-do-not-fit-in-memory) |
| Anything else: `TAN`, `KDB`, `SPODE`, `SPnDE`, `AODE`, `A2DE`, the `Ld` models, `BoostAODE`, `BoostA2DE`, `XSPODE`, `XSP2DE`, `XBAODE`, `XBA2DE` with their defaults | The same predictions | Change `Smoothing_t::ORIGINAL` for `Smoothing::additive()` and nothing else |

## 1. The smoothing is an object

`fit` took a label of the `Smoothing_t` enumeration as its last argument. It
now takes a `bayesnet::Smoothing` object, passed by value, in the same place:

```cpp
// 1.5.1
clf.fit(X, y, features, className, states, bayesnet::Smoothing_t::ORIGINAL);

// 2.0.0
#include <bayesnet/network/Smoothing.h>
clf.fit(X, y, features, className, states, bayesnet::Smoothing::additive());
```

| 2.0.0 | Text for `fromString` | What it does |
|---|---|---|
| `Smoothing::additive(alpha = 1)` | `"ADDITIVE"` | Adds `alpha` instances to every cell of a table |
| `Smoothing::mEstimate(m = 1)` | `"M_ESTIMATE"` | Adds `m` instances to a table, shared among its cells |
| `Smoothing::none()` | `"NONE"` | No smoothing: it is `additive(0)` |

`Smoothing::fromString(kind, value)` builds the object from text, for programs
that read the smoothing from a configuration. A `Smoothing` built without
arguments is `additive(1)`. A negative, infinite or NaN value throws
`std::invalid_argument`.

### The pseudocounts are instances

In 2.0.0 `alpha` and `m` are numbers of **instances**, whatever the weights add
up to: an instance is worth the sum of the weights over the number of
instances. The same weights multiplied by any constant give the same model. In
1.5.1 the pseudocount was a fixed amount of weight, so its meaning depended on
whether the weights added up to 1 or to the number of instances.

### The labels of 1.5.1

| 1.5.1 | 2.0.0 | Where it holds |
|---|---|---|
| `ORIGINAL` | `Smoothing::additive()` | Every model, except `XA1DE` ([section 2](#2-xa1de)) |
| `NONE` | `Smoothing::none()` | Every model |
| `LAPLACE` | `Smoothing::additive(N)`, with `N` the number of training instances | Every model that fits with weights that add up to 1: all but `XA1DE` |
| `CESTNIK` | `Smoothing::mEstimate(N)` | **Only the models built on `Network`**: `TAN`, `KDB`, `SPODE`, `SPnDE`, `AODE`, `A2DE`, `BoostAODE`, `BoostA2DE` and the `Ld` ones |

`LAPLACE` and `CESTNIK` were written for weights that add up to the number of
instances and were applied to weights that add up to 1, so what they did was
smooth with `N` instances per cell or per table: far more than their names say.
The equivalences above give those same numbers; they are there for whoever has
results to reproduce, not as a recommendation.

### `M_ESTIMATE(N)` is not always the `CESTNIK` of 1.5.1

With the m-estimate, the AnDE models of the X family (`XSPODE`, `XSP2DE`,
`XA1DE`, `XA2DE`, `XBAODE`, `XBA2DE`) estimate the root of every model as a
joint probability, `P(c, x_S) = (n + m / (K |X_S|)) / (W + m)`, as Webb et al.
and Weka do. In 1.5.1 the root was `P(c) P(x_S | c)`, each smoothed on its own.
**The `CESTNIK` of 1.5.1 has no equivalent in these models.** With the additive
smoothing nothing changes in them.

`XSP2DE` with `joint_parents: false` keeps its superparents independent given
the class, and there the m-estimate stays table by table.

### `Network::fit` called directly

Only for code that builds a `bayesnet::Network` by hand and fits it with its own
weights. The classifiers fit their network with weights that add up to 1, and
there nothing changes.

| Weights that | 1.5.1 with `ORIGINAL` is | `Smoothing::additive()` is now |
|---|---|---|
| add up to 1 | `additive()` | The same as in 1.5.1 |
| are 1 each (add up to `N`) | `additive(1.0 / N)` | One instance per cell: what `LAPLACE` was |

## 2. `XA1DE`

Two defaults change, and with them `XA1DE` becomes the AODE of Webb et al.
(2005) and, with `Smoothing::mEstimate()`, the A1DE of Weka.

| | 1.5.1 | 2.0.0 | To get 1.5.1 back |
|---|---|---|---|
| Default smoothing | `ORIGINAL` meant 1/N of an instance per cell: almost none | `additive()` is one instance per cell, as in every other model | `Smoothing::additive(1.0 / N)`, with `N` the number of training instances |
| Frequency limit | None | `min_frequency: 1`: a SPODE takes part in the prediction of an instance only if the value the instance gives to its superparent was seen in training; with none left, naive Bayes | `{"min_frequency": 0}` |
| Hyperparameters it does not have | Accepted and ignored | `std::invalid_argument` | Remove them |

`XA1DE` fits with weights of 1 where every other model uses weights that add up
to 1; that is why the same label, `ORIGINAL`, meant so little smoothing in it.
There is no hyperparameter for the old behaviour: the value of the smoothing is
enough.

```cpp
// XA1DE as in 1.5.1
auto clf = bayesnet::XA1DE();
clf.setHyperparameters({ {"min_frequency", 0} });
clf.fit(X, y, features, className, states, bayesnet::Smoothing::additive(1.0 / y.size()));
```

The frequency limit only matters for test instances with a value that no
training instance has.

## 3. `XA2DE`

Two defaults change, and with them `XA2DE` becomes the A2DE of Webb et al.
(2012) and, with `Smoothing::mEstimate()`, the A2DE of Weka.

| | 1.5.1 | 2.0.0 | To get 1.5.1 back |
|---|---|---|---|
| How the SP2DE are combined | The mean of their posteriors | `aggregation: "joint"`: the sum of their joint probabilities, normalized once | `{"aggregation": "posterior"}` |
| Frequency limit | None | `min_frequency: 1`: a SP2DE takes part only if the two values of its superparents were seen together in training; with none left, AODE with the same limit, and then naive Bayes | `{"min_frequency": 0}` |

```cpp
// XA2DE as in 1.5.1
auto clf = bayesnet::XA2DE();
clf.setHyperparameters({ {"aggregation", "posterior"}, {"min_frequency", 0} });
clf.fit(X, y, features, className, states, bayesnet::Smoothing::additive());
```

Both can be changed in a model that is already fitted: nothing of the fit
depends on them.

With these two hyperparameters the predictions are those of 1.5.1. The
probabilities may differ in their last bit, because the engine is another one:
a tolerance of 1e-9 is enough.

`XA2DE` also has a new hyperparameter that changes no result, `max_memory_gb`:
see [section 8](#8-what-is-new-and-breaks-nothing).

## 4. `order: "rand"` needs `seed`

In `BoostAODE`, `BoostA2DE`, `XBAODE` and `XBA2DE`:

| | 1.5.1 | 2.0.0 |
|---|---|---|
| `{"order": "rand"}` | Shuffled with a seed fixed in the code, 173 | `std::invalid_argument`: `seed` is missing |
| `{"order": "rand", "seed": 5}` | `seed` did not exist | Accepted. `seed` is an integer, 0 or greater |
| `{"order": "desc", "seed": 5}` | — | `std::invalid_argument`: the seed would have no effect |

The order is not shuffled with `seed` alone, but with its combination with a
fingerprint of the training data that `fit` receives. The same seed gives
another permutation on every training set, so the folds of a cross validation
no longer share one; the same data and the same seed always give the same one,
on every platform. The model says what it used in its notes (`getNotes`):

```
Random order: seed 5, fingerprint of the training data eb9a8a8ff58b4149, shuffled with 1699148029
```

**1.5.1 cannot be reproduced here.** `seed: 173` does not give its order: the
seed is now combined with the data. This was a defect of 1.5.1, not a feature:
with one permutation for every fit, a cross validation measured an arbitrary
order and not the random selection on average.

`"asc"` and `"desc"` do not change. Neither does the seed of the validation
split of `convergence`.

## 5. Things that left the library

| What | Instead |
|---|---|
| `bayesnet::Smoothing_t` | `bayesnet::Smoothing` ([section 1](#1-the-smoothing-is-an-object)) |
| `bayesnet/ensembles/Xaode2de.hpp`, the A2DE engine with tables of doubles | The classifier `XA2DE`, or its engine `bayesnet/ensembles/Xa2de.hpp` |
| Weights in `XA1DE` and `XA2DE` | They never used the weights that `fit` received, in 1.5.1 either: every instance weighs the same. It is now written in their headers |

### Models that do not fit in memory

`XSPODE`, `XSP2DE` and `XA1DE` now work out what their tables need before
reserving them and compare it with the physical memory of the machine. If it
is more, `fit` throws `std::runtime_error`, with the memory needed and the
memory there is:

```
XSp2de: the model with the superparents 0 and 1, of 3 features and 2 classes, needs 3725.29 GiB and the physical memory of this machine is 61.92 GiB
```

In 1.5.1 they reserved whatever the size was, and a model larger than the
memory ended in `std::bad_alloc`, in the process killed by the system or,
over 2^31 cells, in a wrong size reserved. What this changes:

- **A model that fitted in swap no longer fits.** The limit is the physical
  memory, not the virtual one, and it cannot be set in these three models.
- **`XBAODE` and `XBA2DE` fit their models one by one**, so the check is on
  every model, not on the ensemble; the budget of the ensemble is still
  `max_memory_gb` of `XBA2DE`.
- **What counts is the peak of the fit**: the counts and the probabilities of a
  `XSPODE` or `XSP2DE`, which are both alive while it fits, and the two tables of
  pairs of `XA1DE`.
- `XA2DE` already had this check, with a limit that can be set
  (`max_memory_gb`).

Code that caught `std::bad_alloc` around `fit` of these models has to catch
`std::runtime_error` as well.

## 6. Reproducing 1.5.1, model by model

With these calls a model gives the predictions of 1.5.1. `N` is the number of
training instances.

| Model | Hyperparameters | Smoothing, where 1.5.1 had `ORIGINAL` |
|---|---|---|
| `TAN`, `KDB`, `SPODE`, `SPnDE`, `AODE`, `A2DE` | The same | `Smoothing::additive()` |
| `TANLd`, `KDBLd`, `SPODELd`, `AODELd` | The same | `Smoothing::additive()` |
| `XSPODE`, `XSP2DE` | The same | `Smoothing::additive()` |
| `XA1DE` | `{"min_frequency": 0}` | `Smoothing::additive(1.0 / N)` |
| `XA2DE` | `{"aggregation": "posterior", "min_frequency": 0}` | `Smoothing::additive()` |
| `BoostAODE`, `BoostA2DE`, `XBAODE`, `XBA2DE`, with `order` `"desc"` or `"asc"` | The same | `Smoothing::additive()` |
| The same four with `order: "rand"` | Cannot be reproduced | — |

Where the predictions are the same, a stored probability may still differ in
its last bits: compare with a tolerance of 1e-9, not for equality.

## 7. Every intended numerical change

These are all the changes of 2.0.0 that move a number. Anything else that
differs from 1.5.1 is a defect: please report it.

| # | What changes | Who notices | How to get 1.5.1 back |
|---|---|---|---|
| R1 | `XA1DE` smooths by default with one instance per cell instead of 1/N of an instance | `XA1DE` with the default smoothing | `Smoothing::additive(1.0 / N)` |
| R2 | `XA2DE` adds up joints instead of averaging posteriors | `XA2DE` with its defaults | `{"aggregation": "posterior"}` |
| R3 | The new engine of `XA2DE` divides by the count of the pair instead of by the sum of the cells of the child: the same quantity, rounded otherwise | Nobody, unless probabilities are compared for equality | It cannot be undone; a tolerance of 1e-9 |
| R4 | `order: "rand"` needs `seed` and shuffles differently on every training set | The four boosting ensembles with `order: "rand"` | It cannot be undone |
| R5 | `LAPLACE` and `CESTNIK` are gone | Code that named them | `additive(N)` and `mEstimate(N)`; `CESTNIK` only on the `Network` models (R8) |
| R6 | `Network::fit` scales the pseudocount by the sum of the weights over `N` | Code that calls `Network::fit` with weights that do not add up to 1. The classifiers do not | With weights of 1, `additive(1.0 / N)` |
| R7 | The same rule moves `predict_proba` in its last bit, up to 2.8e-16, in `TAN`, `KDB`, `SPODE`, `SPnDE`, `TANLd`, `KDBLd` and `SPODELd`: the sum of the weights is 1 only up to rounding. No prediction changes | Nobody, unless probabilities are compared for equality | It cannot be undone; a tolerance of 1e-9 |
| R8 | With the m-estimate the AnDE models of the X family estimate the root as a joint | `XSPODE`, `XSP2DE`, `XA1DE`, `XA2DE`, `XBAODE` and `XBA2DE` with `mEstimate` | It cannot be undone: their `CESTNIK` is gone |
| R9 | `XA1DE` has a frequency limit of 1 by default | `XA1DE`, on test instances with a value not seen in training | `{"min_frequency": 0}` |
| R10 | `XA2DE` has a frequency limit of 1 by default | `XA2DE`, on test instances with a pair of values not seen in training | `{"min_frequency": 0}` |

## 8. What is new and breaks nothing

| What | Where |
|---|---|
| `min_frequency` | `XA1DE`, `XA2DE`: the frequency limit of Webb and of Weka (`-F`) |
| `aggregation` | `XA2DE`: `"joint"` or `"posterior"` |
| `max_memory_gb` | `XA2DE`: the most memory that the fit may take; over it, `fit` throws before reserving anything, with the memory needed and the limit. 0, the default, is the physical memory of the machine |
| `seed` | The four boosting ensembles, with `order: "rand"` |
| `bayesnet::fingerprint` | `bayesnet/utils/Fingerprint.h`: a number of 64 bits for a training set, the same on every platform |
| A much smaller A2DE | `XA2DE` keeps integer counts once per triple of features: 1/12 of the memory of 1.5.1 (1/6 over 65,535 training instances), counted in parallel |
| `XA1DE` with many features | Its engine computes in logarithms: no more null or NaN distributions when the product underflows |

And these defects of 1.5.1 are fixed, with no change for code that did not hit
them:

- An exception inside a thread of a model (a value out of range in the data to
  predict, for instance) ended the process. It now reaches the caller.
- `predict_proba` with vectors through a pointer to `BaseClassifier` threw
  `Ensemble has no models to predict with` in `XA1DE` and `XA2DE`.
- `XSPODE`, `XSP2DE` and `XA1DE` fitted a second time kept the counts of the
  first fit.
- The notes of the boosting ensembles piled up from one fit to the next.
- `XA1DE` with `CESTNIK` did not smooth at all.
- `XA1DE`, `XSPODE` and `XSP2DE` computed the sizes of their tables in 32 bits:
  over 2^31 - 1 cells the size reserved was wrong. A model that does not fit in
  the memory of the machine now says so with a `std::runtime_error`.
