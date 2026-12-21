# rel-amazon user churn: model comparison

Test anchor 2017-01-01, 626,512 customers, churn rate 0.666. Same labels for all three models.
AUROC intervals are 95% percentile bootstrap over customers (500 resamples).

| Model | Test AUROC | 95% CI |
|---|---|---|
| TabPFN-Rel | 0.7127 | [0.7114, 0.7142] |
| GNN | 0.6673 | [0.6660, 0.6687] |
| Kumo-Relational | 0.6957 | [0.6944, 0.6971] |

| Difference (paired) | Estimate | 95% CI |
|---|---|---|
| TabPFN-Rel minus GNN | +0.0454 | [+0.0443, +0.0465] |
| TabPFN-Rel minus Kumo-Relational | +0.0170 | [+0.0161, +0.0178] |
| Kumo-Relational minus GNN | +0.0284 | [+0.0273, +0.0297] |
