#!/usr/bin/env python3
"""Compares XA1DE or XA2DE of this tree (m-estimate with m = 1 and their
default hyperparameters: sum of joints and a frequency limit of 1) with the
A1DE or the A2DE of Weka (package AnDE 1.2.1, default options) on folds of the
experiment, instance by instance.

For every dataset and fold tests/level2/protocol writes the discretized fold in
ARFF and the class distributions of the model; tests/weka/WekaAnDE.java fits
Weka on those ARFF. It ends with an error if a prediction differs or a
probability differs in more than 1e-9.

usage: weka_ande.py <out.json> <seed,fold;seed,fold...> dataset [dataset...]
Environment: MODEL (XA1DE, the default, or XA2DE), DATASETS, WEKA_JAR, ANDE_JAR,
BOUNCE_JAR, XMX (24g), JAVA (java) and WEKA_CLASSES: a folder with
WekaAnDE.class already compiled, for a machine without javac.
"""
import json, os, subprocess, sys, tempfile

root = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")
E = os.environ.get
home = os.path.expanduser("~")
datasets = E("DATASETS", home + "/Code/experiments/boosta2de/experiment/datasets/")
cp = ":".join([E("WEKA_JAR", home + "/wekafiles/packages/PBC4cip/lib/weka-dev-3.9.3.jar"),
               E("BOUNCE_JAR", home + "/.m2/repository/nz/ac/waikato/cms/weka/thirdparty/bounce/0.18/bounce-0.18.jar"),
               E("ANDE_JAR", home + "/wekafiles/packages/AnDE/AnDE.jar")])
MODEL = E("MODEL", "XA1DE")
assert MODEL in ("XA1DE", "XA2DE"), MODEL
weka_model = MODEL[1:].lower()
folds = [tuple(map(int, x.split(","))) for x in sys.argv[2].split(";")]
results, bad = [], False
print(f"{'dataset':28s} seed fold n_test | max|dP|   pred!= | accuracy {MODEL}  Weka", flush=True)
with tempfile.TemporaryDirectory() as tmp:
    classes = E("WEKA_CLASSES") or tmp
    if not E("WEKA_CLASSES"):
        subprocess.run(["javac", "-cp", cp, "-d", tmp, root + "/tests/weka/WekaAnDE.java"], check=True)
    for name in sys.argv[3:]:
        for seed, fold in folds:
            prefix = os.path.join(tmp, "f")
            subprocess.run([root + "/build_Level2/protocol", datasets, name, MODEL, "{}", "M_ESTIMATE", "1", "unused", "1", prefix, str(seed), str(fold)],
                           check=True, stderr=subprocess.DEVNULL)
            r = subprocess.run([E("JAVA", "java"), "-Xmx" + E("XMX", "24g"), "-cp", cp + ":" + classes, "WekaAnDE", weka_model, prefix + "_train.arff", prefix + "_test.arff",
                                prefix + "_weka.json"], stdout=subprocess.PIPE, stderr=subprocess.PIPE, universal_newlines=True)
            mine = json.load(open(prefix + "_model.json"))
            if r.returncode:
                error = (r.stderr.strip().splitlines() or ["?"])[-1][:90]
                print(f"{name:28s} {seed:4d} {fold:4d} Weka fails: {error}", flush=True)
                results.append({"dataset": name, "seed": seed, "fold": fold, "error": error})
                bad = True
                continue
            weka = json.load(open(prefix + "_weka.json"))
            assert weka["options"] == "-F 1 -M 1.0" and len(weka["proba"]) == len(mine["proba"])
            argmax = lambda p: max(range(len(p)), key=lambda c: (p[c], -c))
            nan = sum(1 for p in weka["proba"] if any(x is None for x in p))
            pairs = [(a, b) for a, b in zip(mine["proba"], weka["proba"]) if all(x is not None for x in b)]
            largest = max(max(abs(x - y) for x, y in zip(a, b)) for a, b in pairs)
            different = sum(1 for a, b in pairs if argmax(a) != argmax(b))
            y = mine["y_test"]
            acc_mine = sum(1 for p, c in zip(mine["proba"], y) if argmax(p) == c) / len(y)
            acc_weka = sum(1 for p, c in zip(weka["proba"], y) if all(x is not None for x in p) and argmax(p) == c) / len(y)
            print(f"{name:28s} {seed:4d} {fold:4d} {len(y):6d} | {largest:8.1e} {different:6d} | {acc_mine:14.4f} {acc_weka:.4f}" + (f"  NaN in Weka: {nan}" if nan else ""), flush=True)
            results.append({"dataset": name, "seed": seed, "fold": fold, "n_test": len(y), "max_dP": largest, "different_predictions": different,
                            "nan_weka": nan, "acc_model": acc_mine, "model": MODEL, "acc_weka": acc_weka})
            bad = bad or different > 0 or largest > 1e-9 or nan > 0
ok = [r for r in results if "error" not in r]
print(f"\n{len(ok)} folds of {len(set(r['dataset'] for r in ok))} datasets, {sum(r['n_test'] for r in ok)} instances: "
      f"{sum(r['different_predictions'] for r in ok)} different predictions, largest difference of probability {max(r['max_dP'] for r in ok):.1e}")
json.dump(results, open(sys.argv[1], "w"), indent=1)
sys.exit(1 if bad else 0)
