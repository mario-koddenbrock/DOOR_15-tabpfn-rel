#!/bin/bash
#SBATCH -p Debug_node
#SBATCH -c 4
#SBATCH --mem=16G
#SBATCH -t 01:00:00
#SBATCH -J door15-add-cc
#SBATCH -o logs/add_cc-%j.log
# Installs a conda-forge C compiler with its own sysroot into the door15 env.
# Compute nodes lack /usr/include/stdlib.h, so Triton's system gcc cannot build
# its CUDA launcher; run_kumo_amazon.sh points CC at this compiler.
set -e
eval "$(/usr/bin/conda shell.bash hook)"
conda activate door15
conda install -y -q -c conda-forge gcc_linux-64=12 sysroot_linux-64=2.17
CC_BIN="$CONDA_PREFIX/bin/x86_64-conda-linux-gnu-gcc"
test -x "$CC_BIN"
echo '#include <stdlib.h>' > ~/door15/logs/stdlib_check.c
"$CC_BIN" -c ~/door15/logs/stdlib_check.c -o ~/door15/logs/stdlib_check.o
echo "CC_OK $CC_BIN $("$CC_BIN" --version | head -1)"
echo JOB_DONE
