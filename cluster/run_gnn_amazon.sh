#!/bin/bash
#SBATCH -p Debug_node
#SBATCH --gres=gpu:1
#SBATCH -c 8
#SBATCH --mem=64G
#SBATCH -t 12:00:00
#SBATCH -J gnn-amazon-churn
#SBATCH -o logs/gnn-amazon-churn-%j.log
# GNN baseline on rel-amazon user churn (same labels and cutoffs as the TabPFN-Rel run).
set -e  # no -x; the log should stay readable
eval "$(/usr/bin/conda shell.bash hook)"
conda activate door15
cd ~/door15
python -u scripts/run_gnn_amazon.py
echo JOB_DONE
