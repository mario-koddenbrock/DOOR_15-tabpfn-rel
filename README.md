# Door 15: TabPFN-Rel on rel-amazon user churn

TabPFN-Rel predicts on linked tables without a hand-built flat table. This repository compares it
with a relational GNN and with NVIDIA Kumo-Relational on one prediction task from RelBench's
rel-amazon dataset. Track: Apply.

## Result

Test AUROC on 626,512 customers, one test anchor (2017-01-01). All three models use the same labels.

| Model | Test AUROC | 95% CI (bootstrap over customers) |
|---|---|---|
| TabPFN-Rel | 0.713 | [0.711, 0.714] |
| Kumo-Relational | 0.696 | [0.694, 0.697] |
| GNN (HeteroGraphSAGE) | 0.667 | [0.666, 0.669] |

Paired differences: TabPFN-Rel minus Kumo-Relational is +0.017 [+0.016, +0.018]. TabPFN-Rel minus the
GNN is +0.045 [+0.044, +0.047]. The full table is in `results/amazon_churn/comparison.md`.

These intervals only capture noise from which customers are in the test set. Each model ran once with
one seed at one anchor date. We did not measure variation from training seeds or from the choice of
anchor date, so the gap to Kumo-Relational may be smaller than it looks.

## Data

RelBench rel-amazon, three tables from the RelBench database:

- `customer` (entity table, key `customer_id`)
- `product` (`product_id`, `category`, `brand`, `price`)
- `review` (`review_time`, `customer_id`, `product_id`, `rating`, `verified`)

The database definition is `tasks/amazon_churn/database.yaml`.

## Task

User churn. A customer is eligible at an anchor time `t` if they wrote at least one review in the
180 days before `t`. The label is 1 if they write no review in the 90 days after `t`, and 0 otherwise.

- Validation anchor: 2016-07-01.
- Test anchor: 2017-01-01 (626,512 customers, churn rate 0.666).
- Training: every model uses only anchors before the validation anchor. TabPFN-Rel takes anchors every
  90 days back from the validation cutoff. The GNN and Kumo-Relational use monthly anchors from
  2014-01 to 2015-12.

The task is defined in `tasks/amazon_churn/task.yaml`. This is our own definition with a 90-day horizon.
It is not the RelBench leaderboard task, so these numbers are not comparable with leaderboard entries.

## Models and settings

All runs used default settings. None were tuned.

- **TabPFN-Rel** (`scripts/run_tabpfn_rel_amazon.py`): `tabpfn-rel` 0.0.7 through the hosted API,
  `model="client"`, `n_trials=0`, seed 0.
- **GNN** (`scripts/run_gnn_amazon.py`): RelBench-style heterogeneous encoder, temporal encoder and
  HeteroGraphSAGE, with a temporal neighbour sampler. Trained with binary cross-entropy for 3 epochs,
  128 channels, 64 neighbours per hop, learning rate 1e-3. Training uses a random 300,000-row sample of
  the monthly anchors (the full set is about 14 million rows).
- **Kumo-Relational** (`scripts/run_kumo_amazon.py`): NVIDIA's in-context model through
  `structured-data-models` 0.4.0. Context: the last 10,000 labelled rows from the training and
  validation anchors. Eight estimators, 8 neighbours per hop, seed 0.

The GNN and Kumo-Relational scripts build their labels with the same definition as the task YAML.
`scripts/compare_amazon.py` checks that all three runs score the same customers with the same labels,
then computes AUROC and paired bootstrap intervals (500 resamples).

## Where TabPFN-Rel did and did not help

- TabPFN-Rel had the highest AUROC here, with no feature engineering and no tuning.
- The margin over Kumo-Relational is 1.7 AUROC points. That is a small gap from one run, so we would
  not call it a clear win without more seeds and more test anchors.
- The GNN ran with default settings and a 300,000-row training sample. A tuned GNN may close the gap.
- We did not compare against a gradient-boosted model on hand-built features. That baseline would show
  how much the relational structure adds, and it is the next thing to run.

## Reproduce

The runs used a SLURM GPU cluster. Scripts assume the repository is copied to `~/door15` there.

1. Build the conda environment `door15` from `requirements.txt`: `cluster/build_door15_env.sh`. Install
   the PyG wheels with `cluster/add_gnn_deps.sh`, the Kumo dependencies with `cluster/add_sdm.sh`, and
   the extra RelArena dependencies with `cluster/add_dfs_extra.sh`.
2. Create a C compiler for Triton's build: `cluster/add_cc.sh`. Compute nodes lack system headers, so
   `cluster/run_kumo_amazon.sh` points `CC` at this compiler.
3. Put the TabPFN API token in `~/door15/.tabpfn_env` as `TABPFN_TOKEN=...`. Do not print it or write
   it to a log. The job script reads it from that file.
4. Create `logs/` in the directory you submit from. Batch logs go there.
5. Submit from `~/door15`: `sbatch cluster/run_tabpfn_rel_amazon.sh`, `sbatch cluster/run_gnn_amazon.sh`
   and `sbatch cluster/run_kumo_amazon.sh`. Each prints a `SUMMARY` line with its test AUROC.
6. Copy each run's `predictions_test.parquet` into `results/` (see the paths in the scripts), then run
   `python scripts/compare_amazon.py` in an environment with pandas, pyarrow and scikit-learn.

Versions: TabPFN-Rel 0.0.7, RelBench 2.1.2, PyTorch 2.9.1, scikit-learn 1.6.1, pandas 2.3.3.
Full list in `requirements.txt`.

## Status

- Open: explainer video (about 3 minutes).
- Open: make the repository public and submit. Both steps wait for the owner's confirmation.
- Open: check the Kumo-Relational license (OpenMDW 1.1) before the submission cites it.

## Files

- `scripts/`: the three amazon runners, the comparison script and the label builder used by the GNN
  and Kumo-Relational runs (`run_gnn_amazon.py`).
- `tasks/amazon_churn/`: database and task definition.
- `cluster/`: environment and job scripts.
- `results/`: test predictions for each model and the comparison.
- `docs/PLAN.md`: decisions and steps.
