#!/bin/bash
#SBATCH -p Debug_node
#SBATCH -c 4
#SBATCH --mem=16G
#SBATCH -t 01:00:00
#SBATCH -J door15-add-sdm
#SBATCH -o logs/add_sdm-%j.log
# Installs structured-data-models (Kumo-Relational) into the door15 env.
set -e
eval "$(/usr/bin/conda shell.bash hook)"
conda activate door15
pip install -q --no-cache-dir -r ~/door15/requirements.txt
python -c "import sdm, relbench, tabpfn_rel, torch; print('SDM_OK', sdm.__file__, torch.__version__)"
echo JOB_DONE
