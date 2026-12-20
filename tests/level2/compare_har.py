#!/usr/bin/env python3
"""Compares the folds that tests/level2/job_har.sh writes for XA2DE on har with
those of the BoostA2DE experiment audit (tests/data/audit/har-a2de.json, Slurm
job 294010):

  webb   ADDITIVE alpha = 1, sum of joints, no frequency limit: the A2DE of
         Webb of the audit (additive_sum_of_joints)
  weka   M_ESTIMATE m = 1 and the defaults of XA2DE: the A2DE of Weka as the
         audit computed it (weka_a2de)

The accuracy of every fold must be the same number. It also prints the peak of
resident memory of every run.

usage: compare_har.py <folder of outputs>
"""
import json, os, sys

out = sys.argv[1]
here = os.path.dirname(os.path.abspath(__file__))
audit = json.load(open(here + "/../data/audit/har-a2de.json"))
expected = {"webb": ("additive_sum_of_joints", {"min_frequency": 0}, "ADDITIVE(1)"), "weka": ("weka_a2de", {}, "M_ESTIMATE(1)")}
bad = False
for variant, (key, hyper, smoothing) in expected.items():
    mine = json.load(open(f"{out}/{variant}/har.json"))
    assert mine["model"] == "XA2DE" and mine["dataset"] == "har" and mine["hyperparameters"] == hyper, mine["hyperparameters"]
    assert mine["folds"][0]["smoothing"] == smoothing, mine["folds"][0]["smoothing"]
    folds = [(f["seed"], f["fold"], f["acc"]) for f in mine["folds"]]
    reference = [(f["seed"], f["fold"], f[key]) for f in audit["folds"]]
    assert len(folds) == len(reference) == 25
    equal = sum(1 for a, b in zip(folds, reference) if a == b)
    peak = open(f"{out}/{variant}/peak-har.txt").read().split()[1] if os.path.exists(f"{out}/{variant}/peak-har.txt") else "0"
    print(f"{variant:5s} {smoothing:14s} {json.dumps(hyper):22s} folds= {equal:2d}/25  accuracy {sum(a[2] for a in folds) / 25:.4f} "
          f"(audit {sum(b[2] for b in reference) / 25:.4f})  peak {int(peak) / 2**20:.1f} GiB  {mine['seconds']:.0f} s")
    bad = bad or equal != 25
print("har: " + ("DIFFERENT from the audit" if bad else "50 of 50 folds identical to the audit"))
sys.exit(1 if bad else 0)
