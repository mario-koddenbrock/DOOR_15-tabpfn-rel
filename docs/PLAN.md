# Plan: TabPFN-Rel on rel-amazon user churn

Status (21 Dec): three models run on rel-amazon user churn, with bootstrap comparison. See `README.md`.
Open items: video, public repository, submission.

## Decisions

1. Track: Apply. Show TabPFN-Rel on a relational prediction task and say where it does not help.
2. Dataset: RelBench rel-amazon (customers, products, reviews), a public multi-table dataset.
3. Baselines: a relational GNN (HeteroGraphSAGE with a temporal encoder) and NVIDIA Kumo-Relational,
   run on the same test anchor with the same labels.
4. Task: user churn. A customer is active if they wrote a review in the 180 days before the anchor.
   The label is 1 if they write no review in the 90 days after the anchor. Validation anchor
   2016-07-01, test anchor 2017-01-01. This is our own definition, not the RelBench leaderboard task,
   so our numbers are not comparable with leaderboard entries.
5. Kumo-Relational runs on a SLURM GPU cluster. Its license (OpenMDW 1.1) is not yet checked against
   the model card. Check it before citing the model in the submission.

## Dropped (21 Dec)

The FMUCD (building-level unplanned work orders) and rel-trial (study enrollment) tasks were built
and run on 20 Dec. The project is now rel-amazon only. The code and results of those two tasks are
kept outside the repository and are not part of the comparison.

Reason: TabPFN-Rel is the best model on rel-amazon. On the two dropped datasets it was not clearly
ahead of Kumo-Relational.

## Steps

1. Confirm the TabPFN-Rel API from the installed package and the official docs. Done.
2. Build the churn labels and fit the GNN on the same anchors. Done.
3. Run TabPFN-Rel and Kumo-Relational on the same test anchor. Done.
4. Compare the three models with paired bootstrap intervals (`scripts/compare_amazon.py`). Done.
5. Write the README: data, task, results, and where TabPFN-Rel did not help. Done.
6. Record the video (about 3 minutes). Open.
7. Make the repository public and submit. The owner confirms both steps. Open.
