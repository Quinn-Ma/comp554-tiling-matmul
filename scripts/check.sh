#!/usr/bin/env bash
# Verifies every kernel against the reference ijk result, on sizes that are not
# multiples of the tile so the clipped edge tiles are exercised too.
set -euo pipefail
cd "$(dirname "$0")/.."
CORE=${CORE:-p}
for exe in build/mm_scalar build/mm_vec; do
    for k in ijk jik kij ikj jki kji; do
        "$exe" --kernel "$k" --n 131 --core "$CORE" --check --max-reps 1 >/dev/null
    done
    for k in tiled_ijk tiled_ikj; do
        for t in 1 7 24 64 131 200; do
            "$exe" --kernel "$k" --n 131 --tile "$t" --core "$CORE" --check --max-reps 1 >/dev/null
        done
    done
    # Padded rows and huge pages must not change the result either.
    for extra in "--pad 3" "--hugepages"; do
        for k in ijk jki tiled_ijk; do
            "$exe" --kernel "$k" --n 131 --tile 24 --core "$CORE" --check --max-reps 1 $extra >/dev/null 2>&1
        done
    done
    echo "$exe: all kernels match the reference"
done
