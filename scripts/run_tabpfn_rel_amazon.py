"""Fit TabPFN-Rel (hosted API) on the rel-amazon user-churn task and score the test split.

Run from the cluster home folder (~/door15), where data/ and tasks/ live.
Needs TABPFN_TOKEN in the environment.

Output: results/amazon_churn/predictions_test.parquet and the AUROC printed at the end.
"""

from pathlib import Path

import pandas as pd
from sklearn.metrics import roc_auc_score
from tabpfn_rel import PredictiveContext, PredictiveQuery, TabPFNRel

TASK = "tasks/amazon_churn/task.yaml"
DATA = "data/relbench/rel-amazon/db"
OUT = Path("results/amazon_churn")


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    context = PredictiveContext.from_yaml(TASK, data_dir=DATA)
    target = context.task.target_col
    entity = context.task.entity_col
    time = context.task.time_col
    print(f"context ready: task={TASK} timedelta={context.task.timedelta}", flush=True)

    model = TabPFNRel(model="client")
    model.fit(context, n_trials=0, seed=0, cache_dir=OUT / "cache")
    print("fit done", flush=True)

    labels = context.compute_test_labels()
    print(f"test labels: rows={len(labels)} churn_rate={labels[target].mean():.4f}", flush=True)

    groups = list(context.group_test_entities(labels))
    frames = []
    for i, (timestamp, entity_ids) in enumerate(groups, start=1):
        query = PredictiveQuery(entities=entity_ids, at_timestamp=timestamp)
        frames.append(model.predict(query, cache_dir=OUT / "cache"))
        print(f"predict {i}/{len(groups)} at {timestamp.date()}: entities={len(entity_ids)}", flush=True)

    predictions = pd.concat(frames, ignore_index=True)
    print(f"prediction columns: {list(predictions.columns)}", flush=True)
    merged = labels.merge(predictions, on=[time, entity], how="inner", validate="one_to_one")
    assert len(merged) == len(labels), f"{len(labels) - len(merged)} labelled rows have no prediction"
    auroc = roc_auc_score(merged[target], merged[f"{target}_pred"])
    merged.to_parquet(OUT / "predictions_test.parquet", index=False)
    print(f"SUMMARY rel-amazon user-churn test: rows={len(merged)} AUROC={auroc:.4f}", flush=True)


if __name__ == "__main__":
    main()
