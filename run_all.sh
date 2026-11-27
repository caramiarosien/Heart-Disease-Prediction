#!/usr/bin/env bash
# Run the whole analysis from the raw data to the tables and figures, in order.
# Steps 01-03 are the pre-specified analysis; step 04 adds the post-hoc checks.
# Uses the project virtual environment (.venv) unless PYTHON is set.
set -euo pipefail

cd "$(dirname "$0")"
PYTHON="${PYTHON:-.venv/bin/python}"

for step in 01_audit_data 02_train_internal 03_evaluate_external 04_posthoc_checks; do
    echo "=== Running src/${step}.py ==="
    "$PYTHON" "src/${step}.py"
done

echo "=== All steps finished ==="
