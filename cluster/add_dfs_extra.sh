#!/bin/bash
#SBATCH -p Debug_node
#SBATCH -c 4
#SBATCH --mem=16G
#SBATCH -t 00:30:00
#SBATCH -J door15-add-dfs
#SBATCH -o logs/add_dfs_extra-%j.log
# Installs the relarena-core[dfs] extra (fastdfs) that TabPFN-Rel needs for feature building.
set -e
eval "$(/usr/bin/conda shell.bash hook)"
conda activate door15
pip install -q --no-cache-dir -r ~/door15/requirements.txt
python -c "import fastdfs, tabpfn_rel, tabpfn_client; print('DFS_API_OK')"
echo JOB_DONE
