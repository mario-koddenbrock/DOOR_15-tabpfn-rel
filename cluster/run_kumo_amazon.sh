#!/bin/bash
#SBATCH -p Debug_node
#SBATCH --gres=gpu:1
#SBATCH -c 8
#SBATCH --mem=64G
#SBATCH -t 12:00:00
#SBATCH -J kumo-amazon-churn
#SBATCH -o logs/kumo-amazon-churn-%j.log
# Kumo-Relational on rel-amazon user churn (same labels and cutoffs as the other runs).
set -e
eval "$(/usr/bin/conda shell.bash hook)"
conda activate door15
# Triton builds its CUDA launcher with $CC; compute nodes lack system C headers (see add_cc.sh).
export CC="$CONDA_PREFIX/bin/x86_64-conda-linux-gnu-gcc"
cd ~/door15
python -u scripts/run_kumo_amazon.py
echo JOB_DONE
