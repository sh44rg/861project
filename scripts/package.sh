#!/usr/bin/env bash
# Build the submission zip: sources, testbenches, trained models, docs, and
# example memory-initialisation files (one compiled test image per model).
#
#   bash scripts/package.sh [output.zip]
set -euo pipefail

root="$(cd "$(dirname "$0")/.." && pwd)"
out="${1:-$root/../861project_submission.zip}"
case "$out" in
    /*) ;;
    *) out="$PWD/$out" ;;
esac
out="$(realpath -m -- "$out")"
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
    --exclude='.DS_Store' --exclude='*.vvp' "${archive_exclude[@]}" -cf - . | tar -xf - -C "$stage"
mkdir -p "$stage/mem_examples"
cp -R build/package/mem_examples/. "$stage/mem_examples/"
(cd "$stage_root" && zip -qr "$stage_root/submission.zip" "$(basename "$stage")")
mkdir -p "$(dirname "$out")"
mv -- "$stage_root/submission.zip" "$out"
echo "wrote $out ($(du -h "$out" | cut -f1))"
