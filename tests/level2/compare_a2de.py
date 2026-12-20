#!/usr/bin/env python3
"""Compares the folds that tests/level2/run_a2de.sh writes for XA2DE, one
folder of outputs per variant, with:

  posterior  series S2 of the second execution of the experiment (E2), which
             ran the XA2DE of 1.5.1
  webb       the A2DE of Webb that the audit measured: the sum of joints
             (tests/data/audit/contrafactual-a2de.json, suma_conjuntas)
  default    nothing: it reports how many folds the default frequency limit
             changes with respect to webb

The accuracy of every fold must be the same number. It ends with an error if a
fold of posterior or of webb differs.

usage: compare_a2de.py <folder of posterior> <folder of webb> <folder of default> [experiment folder]
       ("-" for a variant that was not run)
"""
import csv, glob, json, os, sys

folders = dict(zip(("posterior", "webb", "default"), sys.argv[1:4]))
exp = sys.argv[4] if len(sys.argv) > 4 else os.path.expanduser("~/Code/experiments/boosta2de/experiment")
here = os.path.dirname(os.path.abspath(__file__))
audit = {e["dataset"]: e for e in json.load(open(here + "/../data/audit/contrafactual-a2de.json"))}
s2 = {r["dataset"]: r for r in csv.DictReader(open(exp + "/analysis/out_e2/datos.tsv"), delimiter="\t") if r["serie"] == "S2"}
hyper = {"posterior": {"aggregation": "posterior", "min_frequency": 0}, "webb": {"min_frequency": 0}, "default": {}}
names = sorted({os.path.basename(p)[:-5] for f in folders.values() if f != "-" for p in glob.glob(f + "/S2/*.json")})
cache, bad = {}, []
totals = {v: [0, 0] for v in folders}
print(f"{'dataset':28s} | posterior = S2 of E2 | webb = audit | default = webb | accuracy posterior webb   default")
for name in names:
    acc = {}
    for variant, folder in folders.items():
        file = f"{folder}/S2/{name}.json"
        acc[variant] = None
        if folder != "-" and os.path.exists(file):
            mine = json.load(open(file))
            assert mine["model"] == "XA2DE" and mine["hyperparameters"] == hyper[variant], (variant, mine["hyperparameters"])
            assert mine["folds"][0]["smoothing"] == "ADDITIVE(1)", mine["folds"][0]["smoothing"]
            acc[variant] = [f["acc"] for f in mine["folds"]]
    cells = []
    for variant in folders:
        if acc[variant] is None or (variant == "default" and acc["webb"] is None):
            cells.append("   -   ")
            continue
        if variant == "posterior":
            row = s2[name]
            e2 = cache.setdefault(row["json"], json.load(open(exp + "/results/" + row["json"])))
            expected = [x for x in e2["results"] if x["dataset"] == name][0]["scores_test"]
        elif variant == "webb":
            expected = audit[name]["folds"]["suma_conjuntas"]
        else:
            expected = acc["webb"]
        assert len(expected) == len(acc[variant]) == 25
        equal = sum(1 for a, b in zip(acc[variant], expected) if a == b)
        totals[variant][0] += equal
        totals[variant][1] += 25
        if equal != 25 and variant != "default":
            bad.append((variant, name))
        cells.append(f"{equal:2d}/25")
    mean = lambda v: f"{sum(v) / len(v):.4f}" if v else "   -  "
    print(f"{name:28s} | {cells[0]:^20s} | {cells[1]:^12s} | {cells[2]:^14s} | {mean(acc['posterior']):>18s} {mean(acc['webb'])} {mean(acc['default'])}")
print()
print(f"posterior: {totals['posterior'][0]} of {totals['posterior'][1]} folds identical to S2 of the second execution")
print(f"webb:      {totals['webb'][0]} of {totals['webb'][1]} folds identical to the A2DE of Webb of the audit")
print(f"default:   {totals['default'][0]} of {totals['default'][1]} folds keep the accuracy of webb with the frequency limit of 1")
if bad:
    print("DIFFERENT:", bad)
sys.exit(1 if bad else 0)
