#!/bin/bash
# Writes tests/data/weka/<dataset>.json: a discretized fold of each dataset and
# the class distributions that the A1DE and the A2DE of Weka (package AnDE 1.2.1,
# default options) give for its test part, with every feature and with a single
# superparent and no children (spode_root: the first feature; sp2de_root: the
# first two). They are the external reference of
# the AnDE family in the test suite (tests/README.md).
#
# Not part of the suite: run it only to add a dataset or to regenerate the
# references. It needs Java, Weka 3.9.3 (and the bounce library it loads) and the
# AnDE package:
#
#   WEKA_JAR=/path/to/weka-dev-3.9.3.jar BOUNCE_JAR=/path/to/bounce-0.18.jar \
#   ANDE_JAR=/path/to/AnDE.jar tests/weka/generate.sh
#
# and the test executable built (make debug && make buildt).
set -euo pipefail
cd "$(dirname "$0")/../.."
WEKA_JAR=${WEKA_JAR:-$HOME/wekafiles/packages/PBC4cip/lib/weka-dev-3.9.3.jar}
ANDE_JAR=${ANDE_JAR:-$HOME/wekafiles/packages/AnDE/AnDE.jar}
BOUNCE_JAR=${BOUNCE_JAR:-$HOME/.m2/repository/nz/ac/waikato/cms/weka/thirdparty/bounce/0.18/bounce-0.18.jar}
CP="$WEKA_JAR:$BOUNCE_JAR:$ANDE_JAR"
TESTS=${TESTS:-build_Debug/tests}
for f in "$WEKA_JAR" "$BOUNCE_JAR" "$ANDE_JAR" "$TESTS/TestBayesNet"; do
    [ -f "$f" ] || { echo "Not found: $f"; exit 1; }
done
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
javac -cp "$CP" -d "$tmp" tests/weka/WekaAnDE.java
(cd "$TESTS" && WEKA_DUMP_DIR="$tmp" ./TestBayesNet "Dump the folds for Weka" > /dev/null)
mkdir -p tests/data/weka
for fold in "$tmp"/*_train.arff; do
    dataset=$(basename "$fold" _train.arff)
    for model in a1de a2de; do
        java -cp "$CP:$tmp" WekaAnDE $model "$tmp/${dataset}_train.arff" "$tmp/${dataset}_test.arff" "$tmp/${dataset}_$model.json"
    done
    # A single superparent: the A1DE of the first feature alone and the A2DE of
    # the first two. Without children, what they answer is the root of the model
    java -cp "$CP:$tmp" WekaAnDE a1de "$tmp/${dataset}_train.arff" "$tmp/${dataset}_test.arff" "$tmp/${dataset}_spode_root.json" 1
    java -cp "$CP:$tmp" WekaAnDE a2de "$tmp/${dataset}_train.arff" "$tmp/${dataset}_test.arff" "$tmp/${dataset}_sp2de_root.json" 2
    # The frequency limit: the A1DE with a limit of 30 instances, which leaves
    # some superparents out, and with one that no value reaches, which is naive
    # Bayes for every instance
    java -cp "$CP:$tmp" WekaAnDE a1de "$tmp/${dataset}_train.arff" "$tmp/${dataset}_test.arff" "$tmp/${dataset}_a1de_f30.json" 0 30
    java -cp "$CP:$tmp" WekaAnDE a1de "$tmp/${dataset}_train.arff" "$tmp/${dataset}_test.arff" "$tmp/${dataset}_a1de_nb.json" 0 1000000
    # The same for the A2DE: with 30 some pairs are left out; with 150 some
    # instances are left without pairs (every one of glass, ten of diabetes) and
    # the answer is that of the A1DE with the same limit; with a limit that
    # nothing reaches it is naive Bayes
    java -cp "$CP:$tmp" WekaAnDE a2de "$tmp/${dataset}_train.arff" "$tmp/${dataset}_test.arff" "$tmp/${dataset}_a2de_f30.json" 0 30
    java -cp "$CP:$tmp" WekaAnDE a2de "$tmp/${dataset}_train.arff" "$tmp/${dataset}_test.arff" "$tmp/${dataset}_a2de_f150.json" 0 150
    java -cp "$CP:$tmp" WekaAnDE a2de "$tmp/${dataset}_train.arff" "$tmp/${dataset}_test.arff" "$tmp/${dataset}_a2de_nb.json" 0 1000000
    python3 - "$tmp" "$dataset" <<'PY'
import json, sys
tmp, dataset = sys.argv[1:]
fold = json.load(open(f"{tmp}/{dataset}.json"))
fold["weka"] = {"version": "Weka 3.9.3, package AnDE 1.2.1 (N. Zaidi)"}
for model in ("a1de", "a2de", "spode_root", "sp2de_root", "a1de_f30", "a1de_nb", "a2de_f30", "a2de_f150", "a2de_nb"):
    fold["weka"][model] = json.load(open(f"{tmp}/{dataset}_{model}.json"))
    assert len(fold["weka"][model]["proba"]) == len(fold["test"]["y"])
with open(f"tests/data/weka/{dataset}.json", "w") as f:
    json.dump(fold, f, separators=(",", ":"))
    f.write("\n")
PY
done
sha256sum tests/data/weka/*.json
