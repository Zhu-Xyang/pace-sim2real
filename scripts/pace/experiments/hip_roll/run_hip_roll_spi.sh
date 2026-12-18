#!/usr/bin/env bash
# Explicit launch only. Fit the same motor parameters, then validate without restarts.
set -euo pipefail
cd "$(dirname "$0")/../../../.."
python_bin="${PACE_PYTHON:-/home/samsung/miniforge3/envs/env_isaaclab/bin/python}"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
out="${1:-logs/pace/hip_roll_spi_fit_$(date +%Y%m%d_%H%M%S)}"
mode="${2:-spi}"
case "$mode" in
    spi) objectives=(spi) ;;
    compare) objectives=(spi pace) ;;
    ablate) objectives=(spi pace matched) ;;
    *) echo "Expected spi, compare, or ablate" >&2; exit 2 ;;
esac
mkdir -p "$(dirname "$out")"
mkdir "$out"
echo "Results in $out"
models=()
for obj in "${objectives[@]}"; do
    "$python_bin" -u scripts/pace/experiments/hip_roll/hip_roll_spi_fit.py --headless --device cuda:0 \
        --output "$out/$obj" --objective "$obj" --iterations "${ITERATIONS:-100}" \
        --population "${POPULATION:-32}" --clips "${CLIPS:-64}" --seed "${SEED:-331}" \
        2>&1 | tee "$out/$obj.log"
    models+=("$out/$obj/best.pt")
done
"$python_bin" -u scripts/pace/experiments/hip_roll/hip_roll_spi_full.py --headless --device cuda:0 \
    --output "$out/validation" --fitted "${models[@]}" 2>&1 | tee "$out/validation.log"
echo "Full trajectory comparison in $out/validation/full.csv"
