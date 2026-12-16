#!/bin/bash
# Writes tests/data/weka/<dataset>.json: a discretized fold of each dataset and
# the class distributions that the A1DE and the A2DE of Weka (package AnDE 1.2.1,
# default options) give for its test part. They are the external reference of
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
    python3 - "$tmp" "$dataset" <<'PY'
import json, sys
tmp, dataset = sys.argv[1:]
fold = json.load(open(f"{tmp}/{dataset}.json"))
fold["weka"] = {"version": "Weka 3.9.3, package AnDE 1.2.1 (N. Zaidi)"}
for model in ("a1de", "a2de"):
    fold["weka"][model] = json.load(open(f"{tmp}/{dataset}_{model}.json"))
    assert len(fold["weka"][model]["proba"]) == len(fold["test"]["y"])
with open(f"tests/data/weka/{dataset}.json", "w") as f:
    json.dump(fold, f, separators=(",", ":"))
    f.write("\n")
PY
done
sha256sum tests/data/weka/*.json
