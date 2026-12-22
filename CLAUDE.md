# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

BayesNet is a C++ library implementing Bayesian Network Classifiers. It provides various algorithms for machine learning classification including TAN, KDB, SPODE, SPnDE, AODE, A2DE, and their ensemble variants (Boost, XB). The library also includes local discretization variants (Ld) and feature selection algorithms.

## Build System & Dependencies

### Dependency Management

Dependencies are managed with **Conan**, configured in `conanfile.py`:

- Requires: libtorch, nlohmann_json, folding, fimdlp
- Test requires: arff-files, catch2
- folding, fimdlp and arff-files are custom packages

### Build Commands

```bash
# Install Conan first: pip install conan

# Build debug version (with tests)
make debug
make buildd

# Build release version
make release
make buildr

# Run tests
make test

# Run tests with sanitizers, each in a build of its own. With GCC on Fedora
# they need the packages libasan, libubsan and libtsan
make test-asan      # ASan and UBSan (build_Asan)
make test-tsan      # ThreadSanitizer (build_Tsan)

# Generate coverage report (instrumented build in build_Coverage)
make coverage
make viewcoverage

# Create Conan package
make conan-create

# Clean project
make clean

# Remove bayesnet from the Conan cache and clean builds
make conan-clean
```

### CMake Configuration

- Uses CMake 3.27+ with C++17 standard
- Debug builds enable testing; coverage instrumentation is opt-in via `ENABLE_COVERAGE` (used by `make coverage`)
- Release builds optimize with `-Ofast`
- Supports both static library and package manager installation

## Testing Framework

- **Catch2** testing framework (version 3.8.1)
- Test executable: `TestBayesNet` in `build_Debug/tests/`
- Individual test categories can be run: `./TestBayesNet "[CategoryName]"`
- Coverage reporting with gcovr

### Test Categories

- A2DE, BoostA2DE, BoostAODE, XSPODE, XSPnDE, XBAODE, XBA2DE
- Classifier, Ensemble, FeatureSelection, Metrics, Models
- Network, Node, MST, Modules, Threads, XA1DE, XA2DE
- Oracle: the AnDE family against a brute force reference (`tests/AnDEOracle.h`) and against Weka (`tests/data/weka`)
- Smoothing: the smoothing object passed to `fit` (`bayesnet::Smoothing`)
- Refit: a model fitted again answers as a new one
- Seed: the seed of `order: "rand"` in the boosting ensembles, mandatory and combined with the fingerprint of the training data
- Fingerprint: the fingerprint of a training set, the same on every platform (`bayesnet/utils/Fingerprint.h`)
- Sizes: tables of more than 2^31 cells in `Xaode`, `XSpode` and `XSp2de`, and the error when a model does not fit in memory
- Counts: the integer counts of the A2DE engine, one table per triple of features (`TripleCounts`)
- Hyperparameters: `getHyperparameters`, the hyperparameters a classifier is using, those by default included
- Golden: regression net against stored values, those of 1.5.1 except where 2.0.0 changes a result on purpose (`tests/data/golden`, see `tests/README.md`). Regenerate with `make golden` only when a change of behaviour is intended, in a commit of its own

### Heavy tests

- `tests/level2/` holds the level 2 tests, which are not part of the suite: the protocol of the BoostA2DE experiment with the library of this tree, compared fold by fold with its second execution, with the audit and with Weka (`tests/level2/README.md`)
- They, and the sanitizers of every pull request (`tests/level2/job_sanitizers.sh`), run on the WareWulf cluster, not on the development machine

## Code Architecture

### Core Structure

```
bayesnet/
├── BaseClassifier.h          # Abstract base for all classifiers
├── classifiers/             # Basic Bayesian classifiers (TAN, KDB, SPODE, etc.)
├── ensembles/              # Ensemble methods (AODE, A2DE, Boost variants)
├── feature_selection/      # Feature selection algorithms (CFS, FCBF, IWSS, L1FS)
├── network/               # Bayesian network structure (Network, Node)
└── utils/                 # Utilities (metrics, MST, tensor operations)
```

### Key Design Patterns

- **BaseClassifier** abstract interface for all algorithms
- Template-based design with both std::vector and torch::Tensor support
- Network/Node abstraction for Bayesian network representation
- Feature selection as separate, composable modules

### Data Handling

- Supports both discrete integer data and continuous data with discretization
- ARFF file format support through arff-files library
- Tensor operations via PyTorch C++ (libtorch)
- Local discretization variants use fimdlp library

## Documentation & Tools

- `CHANGELOG.md`: every change, with the breaking ones of 2.0.0 at the top of its section
- `docs/MIGRATION_2.0.md`: what changes from 1.5.1 to 2.0.0 and how to get back what 1.5.1 gave
- `docs/actas/`: the record of every phase of the 2.0.0 development (in Spanish)

- **Doxygen** for API documentation: `make doc`
- **gcovr** for coverage reports: `make coverage`
- **plantuml + clang-uml** for UML diagrams: `make diagrams`
- Man pages available in `docs/man3/`

## Sample Applications

Sample code in `sample/` directory demonstrates library usage:

```bash
make sample fname=tests/data/iris.arff model=TANLd
```

## Package Distribution

### Creating Conan Packages

```bash
# Create the Release and Debug packages in the local Conan cache
make conan-create

# Check that the package can be consumed (builds sample/ against it)
make sample

# Upload bayesnet/<version> to the Cimmeria remote
make conan-upload
```

`make conan-create` skips the test_package step (`-tf ""`); `sample/` is the consumer check.

### Using the Library

With Conan:

```txt
# conanfile.txt
[requires]
bayesnet/2.1.0

[generators]
CMakeDeps
CMakeToolchain
```

## Common Development Tasks

- **Change a result on purpose**: declare it, regenerate the golden values in a commit of its own (`make golden`), and add it to `docs/MIGRATION_2.0.md` and to the table of breaking changes of `CHANGELOG.md`
- **Add new classifier**: Extend BaseClassifier, implement in appropriate subdirectory
- **Add new test**: Update `tests/CMakeLists.txt` and create test in `tests/`
- **Modify build**: Edit main `CMakeLists.txt` or use Makefile targets
- **Update dependencies**: Modify `conanfile.py` and run `make debug` / `make release`
- **Package for distribution**: Use `make conan-create` for Conan packaging
