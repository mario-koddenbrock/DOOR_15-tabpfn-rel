"""GNN baseline for rel-amazon user churn, on the same labels and cutoffs as the TabPFN-Rel run.

Labels (same as tasks/amazon_churn/task.yaml):
- Entity: customer. Anchor time t. Eligible if at least one review in [t - 180 days, t).
- Label 1 if no review in (t, t + 90 days], else 0.
- Train anchors: monthly, 2014-01-01 .. 2015-12-01 (subsampled, see TRAIN_ROWS).
  Validation anchor 2016-07-01 (model selection). Test anchor 2017-01-01 (reported).

Model: RelBench HeteroEncoder + temporal encoder + HeteroGraphSAGE, sampled with a temporal
NeighborSampler, trained with BCE. Evaluated with AUROC.

Run from ~/door15 on the cluster (needs data/relbench/rel-amazon/db, the parquet tables).
"""

import argparse
import time as clock
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from relbench.base import Database, Table
from relbench.modeling.graph import AttachTargetTransform, make_pkey_fkey_graph
from relbench.modeling.loader import CustomNodeLoader
from relbench.modeling.nn import HeteroEncoder, HeteroGraphSAGE, HeteroTemporalEncoder
from relbench.modeling.utils import to_unix_time
from sklearn.metrics import roc_auc_score
from torch_frame import stype
from torch_geometric.sampler import NeighborSampler

DB_DIR = Path("data/relbench/rel-amazon/db")
OUT = Path("results/gnn_amazon")
LOOKBACK = pd.Timedelta("180 days")
HORIZON = pd.Timedelta("90 days")
TRAIN_ANCHORS = pd.date_range("2014-01-01", "2015-12-01", freq="MS")
VAL_ANCHOR = pd.Timestamp("2016-07-01")
TEST_ANCHOR = pd.Timestamp("2017-01-01")
COL_TO_STYPE = {
    "customer": {},
    "product": {"category": stype.multicategorical, "brand": stype.categorical, "price": stype.numerical},
    "review": {"rating": stype.numerical, "verified": stype.numerical},
}
CHANNELS = 128
NUM_NEIGHBORS = [64, 64]
BATCH = 512
EPOCHS = 3
LR = 1e-3
TRAIN_ROWS = 300_000  # random subsample of the training anchors (all anchors x eligible customers is ~14M)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def load_database(smoke: bool) -> Database:
    review = pd.read_parquet(DB_DIR / "review.parquet", columns=["review_time", "customer_id", "product_id", "rating", "verified"])
    customer = pd.read_parquet(DB_DIR / "customer.parquet", columns=["customer_id"])
    product = pd.read_parquet(DB_DIR / "product.parquet", columns=["product_id", "category", "brand", "price"])
    if smoke:
        keep = customer.customer_id.sample(n=3000, random_state=0)
        customer = customer[customer.customer_id.isin(keep)]
        review = review[review.customer_id.isin(keep)]
        product = product[product.product_id.isin(review.product_id.dropna().unique())]
    # RelBench expects primary keys to be row positions 0..n-1: remap ids, and the foreign keys with them.
    customer_map = pd.Series(np.arange(len(customer)), index=customer.customer_id.values)
    product_map = pd.Series(np.arange(len(product)), index=product.product_id.values)
    customer = customer.assign(customer_id=np.arange(len(customer)))
    product = product.assign(product_id=np.arange(len(product)))
    review = review.assign(
        customer_id=review.customer_id.map(customer_map),
        product_id=review.product_id.map(product_map),
        verified=review.verified.astype(float),
    )
    print(f"tables: customer={len(customer)} product={len(product)} review={len(review)}", flush=True)
    tables = {
        "customer": Table(df=customer, fkey_col_to_pkey_table={}, pkey_col="customer_id", time_col=None),
        "product": Table(df=product, fkey_col_to_pkey_table={}, pkey_col="product_id", time_col=None),
        "review": Table(
            df=review,
            fkey_col_to_pkey_table={"customer_id": "customer", "product_id": "product"},
            pkey_col=None,
            time_col="review_time",
        ),
    }
    return Database(table_dict=tables)


def churn_table(db: Database, anchor: pd.Timestamp) -> Table:
    review = db.table_dict["review"].df
    active_before = review.loc[
        (review.review_time >= anchor - LOOKBACK) & (review.review_time < anchor), "customer_id"
    ].dropna().unique()
    active_after = review.loc[
        (review.review_time > anchor) & (review.review_time <= anchor + HORIZON), "customer_id"
    ].dropna().unique()
    df = pd.DataFrame({"customer_id": active_before.astype(int)})
    df["label"] = (~df.customer_id.isin(active_after)).astype(int)
    # to_unix_time assumes nanosecond datetimes; a scalar anchor can come out as datetime64[s].
    df["timestamp"] = pd.Series(anchor, index=df.index).astype("datetime64[ns]")
    return Table(df=df, fkey_col_to_pkey_table={"customer_id": "customer"}, pkey_col=None, time_col="timestamp")


class Model(torch.nn.Module):
    def __init__(self, data, col_stats, node_types, edge_types):
        super().__init__()
        node_to_col_names = {nt: data[nt].tf.col_names_dict for nt in node_types if "tf" in data[nt]}
        self.encoder = HeteroEncoder(CHANNELS, node_to_col_names, col_stats)
        self.temporal = HeteroTemporalEncoder(node_types, CHANNELS)
        self.gnn = HeteroGraphSAGE(node_types, edge_types, CHANNELS, num_layers=len(NUM_NEIGHBORS))
        self.head = torch.nn.Linear(CHANNELS, 1)

    def forward(self, batch, entity):
        x_dict = self.encoder({nt: batch[nt].tf for nt in batch.node_types if "tf" in batch[nt]})
        rel_time = self.temporal(batch[entity].seed_time, batch.time_dict, batch.batch_dict)
        for nt, rt in rel_time.items():
            x_dict[nt] = x_dict[nt] + rt
        x_dict = self.gnn(x_dict, batch.edge_index_dict)
        return self.head(x_dict[entity][: batch[entity].batch_size]).squeeze(-1)


def node_input(table: Table) -> tuple:
    nodes = torch.from_numpy(table.df["customer_id"].astype(int).values)
    time = torch.from_numpy(to_unix_time(table.df["timestamp"]))
    target = torch.from_numpy(table.df["label"].values.astype(float))
    return nodes, time, AttachTargetTransform("customer", target)


def run_split(model, loader_obj, train: bool, optimizer=None):
    preds, labels = [], []
    model.train(train)
    for batch in loader_obj:
        batch = batch.to(DEVICE)
        if train:
            optimizer.zero_grad()
        out = model(batch, "customer")
        y = batch["customer"].y.float()
        loss = F.binary_cross_entropy_with_logits(out, y)
        if train:
            loss.backward()
            optimizer.step()
        preds.append(torch.sigmoid(out).detach().cpu())
        labels.append(y.cpu())
    return torch.cat(labels).numpy(), torch.cat(preds).numpy()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true", help="3000 customers, 1 epoch, for a local check")
    args = parser.parse_args()
    epochs = 1 if args.smoke else EPOCHS
    OUT.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(0)

    db = load_database(args.smoke)
    data, col_stats = make_pkey_fkey_graph(db, COL_TO_STYPE)
    print(f"device={DEVICE} train_rows_cap={TRAIN_ROWS}", flush=True)
    print(f"graph: node types={data.node_types} edge types={len(data.edge_types)}", flush=True)

    train_tables = [churn_table(db, t) for t in TRAIN_ANCHORS]
    train_df = pd.concat([t.df for t in train_tables], ignore_index=True)
    if args.smoke:
        train_df = train_df.head(4000)
    elif len(train_df) > TRAIN_ROWS:
        train_df = train_df.sample(n=TRAIN_ROWS, random_state=0).reset_index(drop=True)
    train_table = Table(df=train_df, fkey_col_to_pkey_table={"customer_id": "customer"}, pkey_col=None, time_col="timestamp")
    val_table = churn_table(db, VAL_ANCHOR)
    test_table = churn_table(db, TEST_ANCHOR)
    print(f"train rows={len(train_df)} churn={train_df.label.mean():.4f} | val rows={len(val_table.df)} | test rows={len(test_table.df)}", flush=True)

    sampler = NeighborSampler(data, num_neighbors=NUM_NEIGHBORS, time_attr="time")
    node_types, edge_types = data.node_types, data.edge_types
    model = Model(data, col_stats, node_types, edge_types).to(DEVICE)
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)

    def make_loader(table, shuffle):
        nodes, time, transform = node_input(table)
        return CustomNodeLoader(
            data,
            node_sampler=sampler,
            input_nodes=("customer", nodes),
            input_time=time,
            transform=transform,
            batch_size=BATCH,
            shuffle=shuffle,
        )

    best_val, best_state = -1.0, None
    for epoch in range(1, epochs + 1):
        t0 = clock.time()
        y, p = run_split(model, make_loader(train_table, True), True, optimizer)
        train_auc = roc_auc_score(y, p)
        yv, pv = run_split(model, make_loader(val_table, False), False)
        val_auc = roc_auc_score(yv, pv)
        print(f"epoch {epoch}/{epochs}: train_AUROC={train_auc:.4f} val_AUROC={val_auc:.4f} time={clock.time() - t0:.0f}s", flush=True)
        if val_auc > best_val:
            best_val = val_auc
            best_state = {k: v.clone() for k, v in model.state_dict().items()}

    model.load_state_dict(best_state)
    yt, pt = run_split(model, make_loader(test_table, False), False)
    test_auc = roc_auc_score(yt, pt)
    pd.DataFrame({"customer_id": test_table.df.customer_id.values, "label": yt, "pred": pt}).to_parquet(
        OUT / "predictions_test.parquet", index=False
    )
    print(f"SUMMARY rel-amazon user-churn GNN: val_AUROC={best_val:.4f} test_rows={len(yt)} test_AUROC={test_auc:.4f}", flush=True)


if __name__ == "__main__":
    main()
