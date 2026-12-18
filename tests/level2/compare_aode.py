#!/usr/bin/env python3
"""Compares the folds that tests/level2/run_aode.sh writes for XA1DE with:

  legacy   series S1 of the second execution of the experiment (E2), which ran
           the XA1DE of 1.5.1
  norm     the AODE with normalized weights that the audit measured
           (tests/data/audit/contrafactual-aode.json, XA1DE_norm)
  default  nothing: it reports how many folds the default frequency limit
           changes with respect to norm

The accuracy of every fold must be the same number. It ends with an error if a
fold of legacy or of norm differs.

usage: compare_aode.py <folder of outputs> [experiment folder]
"""
import csv, glob, json, os, sys

out = sys.argv[1]
exp = sys.argv[2] if len(sys.argv) > 2 else os.path.expanduser("~/Code/experiments/boosta2de/experiment")
here = os.path.dirname(os.path.abspath(__file__))
audit = {e["dataset"]: e for e in json.load(open(here + "/../data/audit/contrafactual-aode.json"))}
s1 = {r["dataset"]: r for r in csv.DictReader(open(exp + "/analysis/out_e2/datos.tsv"), delimiter="\t") if r["serie"] == "S1"}
cache, bad = {}, []
totals = {"legacy": [0, 0], "norm": [0, 0], "default": [0, 0]}
print(f"{'dataset':28s} | legacy = S1 of E2 | norm = audit | default = norm | accuracy legacy  norm    default")
for path in sorted(glob.glob(out + "/norm/*.json")):
    name = os.path.basename(path)[:-5]
    acc = {}
    for variant in ("legacy", "norm", "default"):
        file = f"{out}/{variant}/{name}.json"
        acc[variant] = [f["acc"] for f in json.load(open(file))["folds"]] if os.path.exists(file) else None
    cells = []
    for variant in ("legacy", "norm", "default"):
        if acc[variant] is None:
            cells.append("   -   ")
            continue
        if variant == "legacy":
            row = s1[name]
            e2 = cache.setdefault(row["json"], json.load(open(exp + "/results/" + row["json"])))
            expected = [x for x in e2["results"] if x["dataset"] == name][0]["scores_test"]
        elif variant == "norm":
            expected = audit[name]["folds"]["XA1DE_norm"]
        else:
            expected = acc["norm"]
        assert len(expected) == len(acc[variant]) == 25
        equal = sum(1 for a, b in zip(acc[variant], expected) if a == b)
        totals[variant][0] += equal
        totals[variant][1] += 25
        if equal != 25 and variant != "default":
            bad.append((variant, name))
        cells.append(f"{equal:2d}/25")
    mean = lambda v: f"{sum(v) / len(v):.4f}" if v else "   -  "
    print(f"{name:28s} | {cells[0]:^17s} | {cells[1]:^12s} | {cells[2]:^14s} | {mean(acc['legacy']):>15s} {mean(acc['norm'])} {mean(acc['default'])}")
print()
print(f"legacy:  {totals['legacy'][0]} of {totals['legacy'][1]} folds identical to S1 of the second execution")
print(f"norm:    {totals['norm'][0]} of {totals['norm'][1]} folds identical to the AODE with normalized weights of the audit")
print(f"default: {totals['default'][0]} of {totals['default'][1]} folds keep the accuracy of norm with the frequency limit of 1")
if bad:
    print("DIFFERENT:", bad)
sys.exit(1 if bad else 0)
