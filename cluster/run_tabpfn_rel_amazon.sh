#!/bin/bash
#SBATCH -p Debug_node
#SBATCH -c 8
#SBATCH --mem=64G
#SBATCH -t 12:00:00
#SBATCH -J tabpfnrel-amazon-churn
#SBATCH -o logs/tabpfnrel-amazon-churn-%j.log
# TabPFN-Rel (hosted API, token from ~/door15/.tabpfn_env, never printed) on rel-amazon user churn.
set -e  # no -x: a trace would print TABPFN_TOKEN into the log
eval "$(/usr/bin/conda shell.bash hook)"
conda activate door15
set -a; . ~/door15/.tabpfn_env; set +a
[ -n "${TABPFN_TOKEN:-}" ] || { echo 'no TABPFN_TOKEN'; exit 1; }
cd ~/door15
python -u scripts/run_tabpfn_rel_amazon.py
echo JOB_DONE
