#!/bin/bash
#SBATCH -p Debug_node
#SBATCH -c 4
#SBATCH --mem=16G
#SBATCH -t 04:00:00
#SBATCH -J door15-add-gnn
#SBATCH -o logs/add_gnn_deps-%j.log
# Adds torch, PyTorch Frame, PyG and pyg-lib (CUDA build) to the door15 env for the GNN baseline.
set -e
eval "$(/usr/bin/conda shell.bash hook)"
conda activate door15
pip install -q --no-cache-dir -r ~/door15/requirements.txt
pip install -q --no-cache-dir pyg-lib -f https://data.pyg.org/whl/torch-2.9.0+cu128.html
python -c "import torch, torch_frame, torch_geometric, pyg_lib, relbench, tabpfn_rel, tabpfn_client, fastdfs; print('GNN_OK', torch.__version__, torch_geometric.__version__, pyg_lib.__version__)"
echo JOB_DONE
