#!/usr/bin/env bash
# Build the submission zip: sources, testbenches, trained models, docs, and
# example memory-initialisation files (one compiled test image per model).
#
#   bash scripts/package.sh [output.zip]
set -euo pipefail

root="$(cd "$(dirname "$0")/.." && pwd -P)"
out="${1:-$root/../861project_submission.zip}"
case "$out" in
    /*) ;;
    *) out="$PWD/$out" ;;
esac
# Portable normalisation (GNU "realpath -m" does not exist on macOS/BSD).
mkdir -p "$(dirname "$out")"
out="$(cd "$(dirname "$out")" && pwd -P)/$(basename "$out")"
python="${PYTHON:-python3}"
cd "$root"

rm -rf build/package
for model in mlp lenet5 alexnet; do
    "$python" python/compile.py --model "$model" --index 0 --output "build/package/mem_examples/$model"
done

stage_root="$(mktemp -d)"
trap 'rm -rf -- "$stage_root"' EXIT
stage="$stage_root/861project"
mkdir -p "$stage"
archive_exclude=()
case "$out" in
    "$root"/*) archive_exclude=("--exclude=./${out#"$root"/}") ;;
esac
tar --exclude='./.git' --exclude='./build' --exclude='./data' --exclude='__pycache__' \
    --exclude='.DS_Store' --exclude='*.vvp' ${archive_exclude[@]+"${archive_exclude[@]}"} -cf - . | tar -xf - -C "$stage"
mkdir -p "$stage/mem_examples"
cp -R build/package/mem_examples/. "$stage/mem_examples/"
# Tiny GPT: the calibrated INT8 export (python/gpt_demo.py finds it here)
if [ -f build/gpt/stories260k/model.json ]; then
    mkdir -p "$stage/mem_examples/gpt/stories260k"
    cp build/gpt/stories260k/model.json build/gpt/stories260k/weights.npz "$stage/mem_examples/gpt/stories260k/"
else
    echo "note: build/gpt/stories260k missing; run 'make gpt-export' first to bundle the GPT model" >&2
fi
rm -f "$stage/checkpoints/stories15M.bin"
(cd "$stage_root" && zip -qr "$stage_root/submission.zip" "$(basename "$stage")")
mkdir -p "$(dirname "$out")"
mv -- "$stage_root/submission.zip" "$out"
echo "wrote $out ($(du -h "$out" | cut -f1))"
