#!/usr/bin/env bash
# Rebuild in a fresh directory to preserve the released evidence.
set -euo pipefail
src="$(cd "$(dirname "$0")" && pwd)"
out="${1:-$src/reproduction}"
mkdir -p "$out"
cd "$out"
if [[ -e results || -e data || -e cache ]]; then
  echo "Choose an output directory without data, cache or results." >&2
  exit 2
fi
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
export MPLCONFIGDIR="$PWD/cache/matplotlib"
bash "$src/download.sh"
for ds in eurosat ucmerced; do
  python "$src/src/prepare.py" "$ds"
  python "$src/src/train.py" "$ds"
  python "$src/src/evaluate.py" "$ds"
  python "$src/src/uniform.py" "$ds"
  python "$src/src/fixed_size.py" "$ds"
done
python "$src/src/report.py"
python "$src/src/replay.py"
python "$src/src/assess_control.py"
python "$src/src/record.py"
