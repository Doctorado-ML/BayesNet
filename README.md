# <img src="logo.png" alt="logo" width="50"/>  BayesNet

![C++](https://img.shields.io/badge/c++-%2300599C.svg?style=flat&logo=c%2B%2B&logoColor=white)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](<https://opensource.org/licenses/MIT>)
![Gitea Release](https://img.shields.io/gitea/v/release/rmontanana/bayesnet?gitea_url=https://gitea.rmontanana.es)
[![Codacy Badge](https://app.codacy.com/project/badge/Grade/cf3e0ac71d764650b1bf4d8d00d303b1)](https://app.codacy.com/gh/Doctorado-ML/BayesNet/dashboard?utm_source=gh&utm_medium=referral&utm_content=&utm_campaign=Badge_grade)
[![Security Rating](https://sonarcloud.io/api/project_badges/measure?project=rmontanana_BayesNet&metric=security_rating)](https://sonarcloud.io/summary/new_code?id=rmontanana_BayesNet)
[![Reliability Rating](https://sonarcloud.io/api/project_badges/measure?project=rmontanana_BayesNet&metric=reliability_rating)](https://sonarcloud.io/summary/new_code?id=rmontanana_BayesNet)
[![zread](https://img.shields.io/badge/Ask_Zread-_.svg?style=flat&color=00b0aa&labelColor=000000&logo=data%3Aimage%2Fsvg%2Bxml%3Bbase64%2CPHN2ZyB3aWR0aD0iMTYiIGhlaWdodD0iMTYiIHZpZXdCb3g9IjAgMCAxNiAxNiIgZmlsbD0ibm9uZSIgeG1sbnM9Imh0dHA6Ly93d3cudzMub3JnLzIwMDAvc3ZnIj4KPHBhdGggZD0iTTQuOTYxNTYgMS42MDAxSDIuMjQxNTZDMS44ODgxIDEuNjAwMSAxLjYwMTU2IDEuODg2NjQgMS42MDE1NiAyLjI0MDFWNC45NjAxQzEuNjAxNTYgNS4zMTM1NiAxLjg4ODEgNS42MDAxIDIuMjQxNTYgNS42MDAxSDQuOTYxNTZDNS4zMTUwMiA1LjYwMDEgNS42MDE1NiA1LjMxMzU2IDUuNjAxNTYgNC45NjAxVjIuMjQwMUM1LjYwMTU2IDEuODg2NjQgNS4zMTUwMiAxLjYwMDEgNC45NjE1NiAxLjYwMDFaIiBmaWxsPSIjZmZmIi8%2BCjxwYXRoIGQ9Ik00Ljk2MTU2IDEwLjM5OTlIMi4yNDE1NkMxLjg4ODEgMTAuMzk5OSAxLjYwMTU2IDEwLjY4NjQgMS42MDE1NiAxMS4wMzk5VjEzLjc1OTlDMS42MDE1NiAxNC4xMTM0IDEuODg4MSAxNC4zOTk5IDIuMjQxNTYgMTQuMzk5OUg0Ljk2MTU2QzUuMzE1MDIgMTQuMzk5OSA1LjYwMTU2IDE0LjExMzQgNS42MDE1NiAxMy43NTk5VjExLjAzOTlDNS42MDE1NiAxMC42ODY0IDUuMzE1MDIgMTAuMzk5OSA0Ljk2MTU2IDEwLjM5OTlaIiBmaWxsPSIjZmZmIi8%2BCjxwYXRoIGQ9Ik0xMy43NTg0IDEuNjAwMUgxMS4wMzg0QzEwLjY4NSAxLjYwMDEgMTAuMzk4NCAxLjg4NjY0IDEwLjM5ODQgMi4yNDAxVjQuOTYwMUMxMC4zOTg0IDUuMzEzNTYgMTAuNjg1IDUuNjAwMSAxMS4wMzg0IDUuNjAwMUgxMy43NTg0QzE0LjExMTkgNS42MDAxIDE0LjM5ODQgNS4zMTM1NiAxNC4zOTg0IDQuOTYwMVYyLjI0MDFDMTQuMzk4NCAxLjg4NjY0IDE0LjExMTkgMS42MDAxIDEzLjc1ODQgMS42MDAxWiIgZmlsbD0iI2ZmZiIvPgo8cGF0aCBkPSJNNCAxMkwxMiA0TDQgMTJaIiBmaWxsPSIjZmZmIi8%2BCjxwYXRoIGQ9Ik00IDEyTDEyIDQiIHN0cm9rZT0iI2ZmZiIgc3Ryb2tlLXdpZHRoPSIxLjUiIHN0cm9rZS1saW5lY2FwPSJyb3VuZCIvPgo8L3N2Zz4K&logoColor=ffffff)](https://zread.ai/Doctorado-ML/BayesNet)
[![Ask DeepWiki](https://deepwiki.com/badge.svg)](https://deepwiki.com/Doctorado-ML/BayesNet)
![Gitea Last Commit](https://img.shields.io/gitea/last-commit/rmontanana/bayesnet?gitea_url=https://gitea.rmontanana.es&logo=gitea)
[![Coverage Badge](https://img.shields.io/badge/Coverage-96,9%25-green)](https://gitea.rmontanana.es/rmontanana/BayesNet)
[![DOI](https://zenodo.org/badge/667782806.svg)](https://doi.org/10.5281/zenodo.14210344)

Bayesian Network Classifiers library

## Using the Library

### Using Conan Package Manager

You can use the library with the [Conan](https://conan.io/) package manager. In your project you need to add the following files:

#### conanfile.txt

```txt
[requires]
bayesnet/2.1.0

[generators]
CMakeDeps
CMakeToolchain
```

#### CMakeLists.txt

Include the following lines in your `CMakeLists.txt` file:

```cmake
find_package(bayesnet REQUIRED)

add_executable(myapp main.cpp)

target_link_libraries(myapp PRIVATE bayesnet::bayesnet)
```

Then install the dependencies and build your project:

```bash
conan install . --output-folder=build --build=missing
cmake -B build -S . -DCMAKE_BUILD_TYPE=Release -DCMAKE_TOOLCHAIN_FILE=build/conan_toolchain.cmake
cmake --build build
```

**Note: In the `sample` folder you can find a sample application that uses the library. You can use it as a reference to create your own application.**

### Coming from 1.5.1

2.0.0 changes the smoothing, `XA1DE`, `XA2DE` and the random order of the
boosting ensembles. [`docs/MIGRATION_2.0.md`](docs/MIGRATION_2.0.md) lists what
stops compiling, what gives other numbers, and how to get back what 1.5.1 gave.

### Smoothing

`fit` takes the smoothing as its last argument, a `bayesnet::Smoothing` object
(`bayesnet/network/Smoothing.h`):

```cpp
clf.fit(X, y, features, className, states, bayesnet::Smoothing::additive());
```

| | Text for `Smoothing::fromString` | What it does |
|---|---|---|
| `Smoothing::additive(alpha = 1)` | `"ADDITIVE"` | Adds `alpha` instances to every cell of a table |
| `Smoothing::mEstimate(m = 1)` | `"M_ESTIMATE"` | Adds `m` instances to a table, shared among its cells. In the AnDE models of the X family the root of every model is then a joint probability, as in Webb et al. and in Weka |
| `Smoothing::none()` | `"NONE"` | No smoothing |

`alpha` and `m` are numbers of instances, whatever the weights add up to.

### Hyperparameters

`setHyperparameters` takes a JSON object and `getHyperparameters` (since 2.1.0)
returns the one the classifier is using, the values by default included:

```cpp
auto clf = bayesnet::XA2DE();
clf.setHyperparameters({ { "min_frequency", 30 } });
std::cout << clf.getHyperparameters().dump() << std::endl;
// {"aggregation":"joint","joint_parents":true,"max_memory_gb":0.0,"min_frequency":30}
```

It has every hyperparameter the classifier takes (`getValidHyperparameters`),
so a result stored with it says what the model used, also when it was run with
`{}`. Given to `setHyperparameters` of another object of the same class, that
object answers the same. Two hyperparameters of the boosting ensembles are left
out while they have no value: `seed` without `order: "rand"` and
`select_features` when no feature selection is asked for.

## Building and Testing

The project uses [Conan](https://conan.io/) for dependency management and provides convenient Makefile targets for common tasks.

### Prerequisites

- [Conan](https://conan.io/) package manager (`pip install conan`)
- CMake 3.27+
- C++17 compatible compiler
- Only for `make test-asan` and `make test-tsan`: the sanitizer runtimes of the compiler. With GCC on Fedora and RHEL they are separate packages (`sudo dnf install libasan libubsan libtsan`); on Debian and Ubuntu they come with `g++`, and on macOS with Apple clang

### Getting the code

```bash
git clone https://github.com/doctorado-ml/bayesnet
cd bayesnet
```

### Build Commands

#### Release Build

```bash
make release        # Configure release build with Conan
make buildr         # Build the release version
```

#### Debug Build & Tests

```bash
make debug          # Configure debug build with Conan
make buildd         # Build the debug version
make test           # Run the tests
```

#### Sanitizers

```bash
make test-asan      # Tests with AddressSanitizer and UndefinedBehaviorSanitizer (build_Asan)
make test-tsan      # Tests with ThreadSanitizer (build_Tsan)
make test-tsan opt="[Counts]"   # One category
```

Each one has a build of its own, configured the first time. They need the sanitizer runtimes of the compiler: see the prerequisites.

#### Coverage Analysis

```bash
make coverage       # Run tests with coverage analysis
make viewcoverage   # View coverage report in browser
```

#### Sample Application

Run the sample application with different datasets and models:

```bash
make sample                                    # Run with default settings
make sample fname=tests/data/glass.arff       # Use glass dataset
make sample fname=tests/data/iris.arff model=AODE  # Use specific model
```

### Available Makefile Targets

- `debug` - Configure debug build using Conan
- `release` - Configure release build using Conan  
- `buildd` - Build debug targets
- `buildr` - Build release targets
- `test` - Run all tests (use `opt="-s"` for verbose output)
- `test-asan` - Run the tests with AddressSanitizer and UndefinedBehaviorSanitizer (needs `libasan` and `libubsan`)
- `test-tsan` - Run the tests with ThreadSanitizer (needs `libtsan`)
- `coverage` - Generate test coverage report
- `viewcoverage` - Open coverage report in browser
- `sample` - Build and run sample application
- `conan-create` - Create Conan package
- `conan-upload` - Upload package to Conan remote
- `conan-clean` - Clean Conan cache and build folders
- `clean` - Clean all build artifacts
- `doc` - Generate documentation
- `diagrams` - Generate UML diagrams
- `help` - Show all available targets

## Models

#### - TAN

#### - KDB

#### - SPODE

#### - SPnDE

#### - AODE

#### - A2DE

#### - XSPODE and XSP2DE

A SPODE and a SP2DE (one or two superparents for every other feature) on
tables of their own, without a `Network`: the models that `XBAODE` and `XBA2DE`
boost.

**They do not fit a model that does not fit in memory.** Before reserving its
tables, the model compares what they need with the physical memory of the
machine, and if it is more `fit` throws `std::runtime_error` with both
figures. The same holds for `XA1DE`, and for `XBAODE` and `XBA2DE`, which fit
these models one by one. Before 2.0.0 they tried, whatever the size. `XA2DE`
has the same check, with a limit that can be set (`max_memory_gb`).

#### - XA1DE

AODE (Webb et al., 2005): the joint probabilities of the SPODE of every feature,
added up and normalized once, computed in logarithms. With
`Smoothing::mEstimate()` and its defaults it is the A1DE of Weka with its
default options.

Accepts `min_frequency`, the frequency limit of Webb and of Weka (`-F`): a
SPODE takes part in the prediction of an instance only if the value the
instance gives to its superparent appears in at least that many training
instances; with none left, the answer is naive Bayes. Default `1`, as in Weka;
`0` is no limit.

`fit` throws `std::runtime_error` if its tables, which grow with the square of
the sum of the states of the features, need more than the physical memory of
the machine (see XSPODE and XSP2DE).

Every instance weighs the same in `XA1DE` and in `XA2DE`: they do not use the
weights that `fit` receives.

#### - XA2DE

A2DE on a single engine of integer counts, kept once per triple of features.

Accepts `aggregation`, how the answers of the SP2DE become one: `"joint"`
(default) adds up their joint probabilities and normalizes once, which is the
A2DE of Webb et al. (2012) and of Weka; `"posterior"` averages their
posteriors, which is what BayesNet 1.5.1 did. It can be changed in a fitted
model.

Accepts `min_frequency`, the frequency limit of Webb and of Weka (`-F`): a
SP2DE takes part in the prediction of an instance only if the values the
instance gives to its two superparents appear together in at least that many
training instances. With no SP2DE left the answer is that of AODE with the same
limit, and with no superparent left either, naive Bayes. Default `1`, as in
Weka; `0` is no limit, as in BayesNet 1.5.1. It can be changed in a fitted
model. `XA2DE` with its defaults and `Smoothing::mEstimate()` is the A2DE of
Weka with its default options.

Accepts `max_memory_gb`, the most memory that the fit may take, in gigabytes
(1 GB = 2^30 bytes; default `0.0` = the physical memory of the machine). The
memory needed is worked out before reserving anything: over the limit, `fit`
throws `std::runtime_error` with the memory needed and the limit.

#### - [BoostAODE](docs/BoostAODE.md)

#### - XBAODE

`BoostAODE`, `XBAODE`, `BoostA2DE` and `XBA2DE` take `order`: `"desc"` (default),
`"asc"` or `"rand"`. **`order: "rand"` needs `seed`**, an integer, 0 or greater,
and `seed` is rejected with any other order. The features (or the pairs) are
shuffled with the combination of `seed` and a fingerprint of the training data
that `fit` receives: the same seed gives another permutation on every training
set, so the folds of a cross validation do not share one, and always the same
on the same data. The seed used is in the notes of the model (`getNotes`).
`seed: 173` does **not** give the order that 1.5.1 used, which was the same for
every training set.

#### - BoostA2DE

Accepts the hyperparameters of `BoostAODE`, including `weightless` (see XBA2DE).

#### - XBA2DE

Accepts `max_memory_gb`, a working-memory budget for the ensemble in gigabytes
(1 GB = 2^30 bytes, default `0.0` = unlimited). It bounds what the accumulated
`XSp2de` models hold, and acts as an exit condition of the boosting loop: when
the next model no longer fits, training stops and the classifier records a
`Memory limit reached` note with `status = WARNING`.

Accepts `weightless` (default `false`), the weights ablation of the boosting
scheme: no AdaBoost step is run, the instance weights stay uniform (so the pair
ranking is static) and every model votes with significance 1.0. The
`epsilon_t > 0.5` exit never fires in this mode; training stops on convergence,
on pair exhaustion or on the memory budget. Since 1.4.1 `XBA2DE` and `BoostA2DE`
honour the flag like `XBAODE` and `BoostAODE` always did.

#### Model size

`getNumberOfStates()` of the X family (`XSpode`, `XSp2de`, `XA1DE`, `XA2DE`,
`XBAODE`, `XBA2DE`) is the number of cells of the probability tables of the
model, so `8 * getNumberOfStates()` bytes is its size stored as doubles. Per
SPODE with superparent `s` it is `C + C k_s + C k_s sum_{l != s} k_l`, per SP2DE
with superparents `i, j` it is `C + C k_i + C k_j + C k_i k_j + C k_i k_j sum_{l
!= i,j} k_l`, with `C` the class cardinality and `k` the cardinalities derived
from the training data; ensembles add up their models. It is returned as a
`long`, because A2DE on a few hundred features exceeds the range of an `int`.
The `Network` based classifiers keep reporting the sum of the node
cardinalities.

### With Local Discretization

#### - TANLd

#### - KDBLd

#### - SPODELd

#### - AODELd

## Documentation

### [Manual](https://rmontanana.github.io/bayesnet/)

### [Coverage report](https://rmontanana.github.io/bayesnet/coverage/index.html)

## Diagrams

### UML Class Diagram

![BayesNet UML Class Diagram](diagrams/BayesNet.svg)

### Dependency Diagram

![BayesNet Dependency Diagram](diagrams/dependency.svg)
