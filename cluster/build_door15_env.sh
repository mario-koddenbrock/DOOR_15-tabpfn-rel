#!/bin/bash
#SBATCH -p Debug_node
#SBATCH -c 8
#SBATCH --mem=32G
#SBATCH -t 02:00:00
#SBATCH -J build-door15-env
#SBATCH -o logs/build_door15_env-%j.log
# Builds the conda env `door15` for TabPFN-Rel and RelBench. Versions match requirements.txt.
set -ex
eval "$(/usr/bin/conda shell.bash hook)"
conda env remove -y -n door15 || true
conda create -y -n door15 python=3.11
conda activate door15
pip install -q --no-cache-dir -r ~/door15/requirements.txt
python -c "import relbench, relarena_core, tabpfn_rel; print('IMPORT_OK')"
pip list 2>/dev/null | grep -i -E '^(relbench|relarena-core|tabpfn-rel|pandas|numpy|pyarrow) '
echo BUILD_DONE
