#!/usr/bin/env bash
# Build the submission zip: sources, testbenches, trained models, docs, and
# example memory-initialisation files (one compiled test image per model).
#
#   bash scripts/package.sh [output.zip]
set -euo pipefail

root="$(cd "$(dirname "$0")/.." && pwd)"
out="${1:-$root/../861project_submission.zip}"
python="${PYTHON:-python3}"
cd "$root"

rm -rf build/package
for model in mlp lenet5 alexnet; do
    "$python" python/compile.py --model "$model" --index 0 --output "build/package/mem_examples/$model"
done

stage="$(mktemp -d)/861project"
mkdir -p "$stage"
tar --exclude='./.git' --exclude='./build' --exclude='./data' --exclude='__pycache__' \
    --exclude='.DS_Store' --exclude='*.vvp' -cf - . | tar -xf - -C "$stage"
mkdir -p "$stage/mem_examples"
cp -R build/package/mem_examples/. "$stage/mem_examples/"
rm -f "$out"
(cd "$(dirname "$stage")" && zip -qr "$out" "$(basename "$stage")")
echo "wrote $out ($(du -h "$out" | cut -f1))"
