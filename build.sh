#!/usr/bin/env bash
# Builds build/mm_scalar (inner loops kept scalar), build/mm_vec (auto-vectorized) and
# build/mm_vec_nofma with gcc.
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p build
CC=${CC:-gcc}
"$CC" -O2 -fno-tree-vectorize -DNOVEC -Wall -o build/mm_scalar src/mm.c -lm
"$CC" -O3 -march=native -Wall -o build/mm_vec src/mm.c -lm
# Same as mm_vec but without fused multiply-add, to isolate its effect on the ijk reduction.
"$CC" -O3 -march=native -ffp-contract=off -Wall -o build/mm_vec_nofma src/mm.c -lm
echo "Built build/mm_scalar, build/mm_vec and build/mm_vec_nofma with $("$CC" --version | head -1)"
