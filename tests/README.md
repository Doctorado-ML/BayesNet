# BayesNet tests

The suite uses [Catch2](https://github.com/catchorg/Catch2). The executable is `TestBayesNet`, in `build_Debug/tests/`.

```bash
make debug                                  # configure
make test                                   # build and run the whole suite
make test opt="-s"                          # verbose
build_Debug/tests/TestBayesNet "[Models]"   # one category
```

Categories: `[A2DE] [BoostA2DE] [BoostAODE] [XSPODE] [XSPnDE] [XBAODE] [XBA2DE] [XA1DE] [XA2DE] [Classifier] [Ensemble] [FeatureSelection] [Metrics] [Models] [Modules] [Network] [Node] [MST] [Threads] [Golden]`.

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

A difference between platforms is not a defect by itself (floating point ties in the mutual information rankings are broken differently by each libtorch build), but each one is listed in the table below with its cause.

| Model | Entry | Platform | Difference | Cause |
|---|---|---|---|---|
| | | | | |

### Regenerating

```bash
make golden    # GOLDEN_GENERATE=1 ./TestBayesNet "[Golden]"
```

**Only when a change of behaviour is intended**, in a commit of its own that explains the change. During the 2.0.0 development that explanation is a row of the register of intended numerical changes of the development plan; any other difference is a defect. No pull request is merged with the net in red.
