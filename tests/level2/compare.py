#!/usr/bin/env python3
"""Compares the folds written by tests/level2/protocol with the second
execution of the BoostA2DE experiment (E2).

For every output file <folder>/<series>/<dataset>.json it takes the 25
accuracies of the series and dataset from the results of the experiment
(analysis/out_e2/datos.tsv says which file holds them) and requires them to be
the same numbers, fold by fold, in the same order of seed and fold.

usage: compare.py <folder of outputs> [experiment folder]
"""
import csv, glob, json, os, sys

out = sys.argv[1]
exp = sys.argv[2] if len(sys.argv) > 2 else os.path.expanduser("~/Code/experiments/boosta2de/experiment")
rows = {(r["serie"], r["dataset"]): r for r in csv.DictReader(open(exp + "/analysis/out_e2/datos.tsv"), delimiter="\t")}
cache, total, same, bad = {}, 0, 0, []
print(f"{'series':6s} {'dataset':28s} {'model':7s} {'hyperparameters':20s} {'smoothing':16s} folds=  max|dif|  seconds")
for path in sorted(glob.glob(out + "/*/*.json")):
    series = os.path.basename(os.path.dirname(path))
    mine = json.load(open(path))
    row = rows[(series, mine["dataset"])]
    e2 = cache.setdefault(row["json"], json.load(open(exp + "/results/" + row["json"])))
    assert e2["model"] == mine["model"], (e2["model"], mine["model"])
    entry = [x for x in e2["results"] if x["dataset"] == mine["dataset"]][0]
    # XA2DE had no hyperparameters in the second execution: what it did is
    # now aggregation = "posterior" and min_frequency = 0
    as_e2 = [("XA2DE", "aggregation", "posterior"), ("XA2DE", "min_frequency", 0)]
    asked = {k: v for k, v in mine["hyperparameters"].items() if (mine["model"], k, v) not in as_e2}
    assert entry["hyperparameters"] == asked, (entry["hyperparameters"], mine["hyperparameters"])
    expected, actual = entry["scores_test"], [f["acc"] for f in mine["folds"]]
    assert len(expected) == len(actual) == 25
    equal = sum(1 for a, b in zip(actual, expected) if a == b)
    largest = max(abs(a - b) for a, b in zip(actual, expected))
    total += 25
    same += equal
    if equal != 25:
        bad.append((series, mine["dataset"]))
    print(f"{series:6s} {mine['dataset']:28s} {mine['model']:7s} {json.dumps(mine['hyperparameters']):20s} "
          f"{mine['folds'][0]['smoothing']:16s} {equal:2d}/25  {largest:8.1e}  {mine['seconds']:7.1f}")
print(f"\nbayesnet {mine['bayesnet']}: {same} of {total} folds identical to the second execution"
      + ("" if not bad else f"; DIFFERENT: {bad}"))
sys.exit(1 if bad else 0)
