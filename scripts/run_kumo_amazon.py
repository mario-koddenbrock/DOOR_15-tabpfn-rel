"""Kumo-Relational (NVIDIA, in-context) on rel-amazon user churn, same labels and cutoffs as the other runs.

Follows the structure of structured-data-models examples/relational/relbench/main.py, but the
task table is built from our churn labels (tables built in run_gnn_amazon.py), because the
RelBench task files cannot be downloaded here. No lag-target inputs (the other runs don't have them).

Context: train anchors + validation anchor (labelled rows). Query: test anchor. Reported: test AUROC.
Run from ~/door15 on a GPU node.
"""

import argparse
import math
from pathlib import Path

import pandas as pd
import sdm
import torch
from sklearn.metrics import roc_auc_score

import run_gnn_amazon as g

OUT = Path("results/kumo_amazon")
NUM_ESTIMATORS = 8
CONTEXT_SIZE = 10_000
CONTEXT_MODE = "last"  # most recent labelled rows, as in the example's best setting for rel-amazon user-churn
NUM_NEIGHBORS = [8, 8]
BATCH = 10_000
SEED = 0


def to_tensor_table(df: pd.DataFrame) -> sdm.TableTensor:
    return sdm.TableTensor.from_pandas(
        df=df,
        stypes={"customer_id": "id", "timestamp": "datetime", "label": "categorical"},
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true", help="3000 customers, small context, for a local check")
    args = parser.parse_args()
    global CONTEXT_SIZE, NUM_ESTIMATORS
    if args.smoke:
        CONTEXT_SIZE, NUM_ESTIMATORS = 200, 2
    OUT.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    db = g.load_database(smoke=args.smoke)
    tables = {}
    for name, table in db.table_dict.items():
        df = table.df
        overrides = {table.pkey_col: "id"} if table.pkey_col else {}
        overrides.update(dict.fromkeys(table.fkey_col_to_pkey_table, "id"))
        tables[name] = sdm.TableTensor.from_pandas(
            df=df,
            stypes=sdm.infer_stypes(df.head(10_000), overrides=overrides, text="drop", unsupported="drop"),
        )
    data = sdm.RelationalData(
        tables=tables,
        relationships=[
            {"left_table": left, "left_column": col, "right_table": right, "right_column": db.table_dict[right].pkey_col}
            for left, table in db.table_dict.items()
            for col, right in table.fkey_col_to_pkey_table.items()
        ],
    )

    train_df = pd.concat([g.churn_table(db, t).df for t in g.TRAIN_ANCHORS], ignore_index=True)
    val_df = g.churn_table(db, g.VAL_ANCHOR).df
    test_df = g.churn_table(db, g.TEST_ANCHOR).df
    context_df = pd.concat([train_df, val_df], ignore_index=True)
    print(f"context rows={len(context_df)} test rows={len(test_df)} device={device}", flush=True)

    context = to_tensor_table(context_df)
    query = to_tensor_table(test_df)
    width = CONTEXT_SIZE * NUM_ESTIMATORS
    num_estimators = NUM_ESTIMATORS
    if len(context) > CONTEXT_SIZE:
        if CONTEXT_MODE == "last" and len(context) > width:
            order = context.datetime.reshape(-1).argsort(descending=True)
            context = context[order[:width]]
        repeats = math.ceil(width / len(context))
        perm = torch.cat([torch.randperm(len(context)) for _ in range(repeats)])
        context = context[perm[:width]]
        context = context.unflatten(0, (NUM_ESTIMATORS, CONTEXT_SIZE))
        num_estimators = None  # the context carries the ensemble dimension, as in the example

    sampler = data.sampler(
        time_columns={name: t.time_col for name, t in db.table_dict.items() if t.time_col is not None}
    )
    kwargs = {
        "task_link": {"task_column": "customer_id", "table": "customer", "table_column": "customer_id"},
        "num_neighbors": NUM_NEIGHBORS,
        "task_time_column": "timestamp",
    }

    model = sdm.models.KumoRelational(device=device)
    context_graph, related_tables = sampler(context, **kwargs).to(device)
    with torch.amp.autocast(device.type, torch.float16, enabled=device.type == "cuda"):
        model.fit(
            x=context_graph.drop_columns("label"),
            y=context_graph["label"],
            related_tables=related_tables,
            num_estimators=num_estimators,
        )
    print("fit done", flush=True)

    positive_class = 1
    preds, labels = [], []
    batches = list(query.split(BATCH, -2))
    for i, batch in enumerate(batches, start=1):
        x_query = batch.drop_columns("label")
        y_query = batch["label"].to(device)
        if num_estimators is None:
            x_query = x_query.expand(NUM_ESTIMATORS, *x_query.size())
        with torch.amp.autocast(device.type, torch.float16, enabled=device.type == "cuda"):
            out = model.predict(*sampler(x_query, **kwargs).to(device))
        pred, target = sdm.evaluation.to_binary_class(out, y_query, positive_class)
        preds.append(pred.detach().float().cpu())
        labels.append(target.detach().float().cpu())
        print(f"predict {i}/{len(batches)}", flush=True)

    yt = torch.cat(labels).numpy()
    pt = torch.cat(preds).numpy()
    auroc = roc_auc_score(yt, pt)
    pd.DataFrame({"customer_id": test_df.customer_id.values, "label": yt, "pred": pt}).to_parquet(
        OUT / "predictions_test.parquet", index=False
    )
    print(f"SUMMARY rel-amazon user-churn Kumo-Relational: test_rows={len(yt)} test_AUROC={auroc:.4f}", flush=True)


if __name__ == "__main__":
    main()
