"""Compare the three rel-amazon user-churn runs on the shared test anchor (2017-01-01).

Joins each model's test predictions on customer_id and checks that all three score the same
customers with the same labels. Reports test AUROC per model, and a paired bootstrap over
customers for each AUROC difference. Writes results/amazon_churn/comparison.md.

Run from the repository root.
"""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

RUNS = {
    "TabPFN-Rel": ("results/amazon_churn/predictions_test.parquet", "label_pred"),
    "GNN": ("results/gnn_amazon/predictions_test.parquet", "pred"),
    "Kumo-Relational": ("results/kumo_amazon/predictions_test.parquet", "pred"),
}
PAIRS = [("TabPFN-Rel", "GNN"), ("TabPFN-Rel", "Kumo-Relational"), ("Kumo-Relational", "GNN")]
OUT = Path("results/amazon_churn/comparison.md")
N_BOOT = 500
SEED = 0


def load(path: str, pred_col: str) -> pd.DataFrame:
    df = pd.read_parquet(path)
    df = df.rename(columns={pred_col: "pred"})[["customer_id", "label", "pred"]]
    df["customer_id"] = df["customer_id"].astype("int64")
    assert df["customer_id"].is_unique, f"{path}: duplicate customer_id"
    return df.set_index("customer_id").sort_index()


def bootstrap_aucs(runs: dict[str, pd.DataFrame]) -> dict[str, np.ndarray]:
    """AUROC per model on the same resampled customers, so the differences are paired."""
    rng = np.random.default_rng(SEED)
    n = len(next(iter(runs.values())))
    labels = next(iter(runs.values()))["label"].to_numpy()
    preds = {name: df["pred"].to_numpy() for name, df in runs.items()}
    aucs = {name: np.empty(N_BOOT) for name in runs}
    for b in range(N_BOOT):
        idx = rng.integers(0, n, n)
        for name in runs:
            aucs[name][b] = roc_auc_score(labels[idx], preds[name][idx])
        if (b + 1) % 50 == 0:
            print(f"bootstrap {b + 1}/{N_BOOT}", flush=True)
    return aucs


def main() -> None:
    runs = {name: load(path, col) for name, (path, col) in RUNS.items()}
    reference = runs["TabPFN-Rel"]
    for name, df in runs.items():
        assert df.index.equals(reference.index), f"{name}: customer set differs from TabPFN-Rel"
        assert (df["label"].to_numpy() == reference["label"].to_numpy()).all(), f"{name}: labels differ"
    n = len(reference)
    churn = reference["label"].mean()
    print(f"shared test rows={n} churn_rate={churn:.4f}", flush=True)

    point = {name: roc_auc_score(df["label"], df["pred"]) for name, df in runs.items()}
    boot = bootstrap_aucs(runs)

    lines = [
        "# rel-amazon user churn: model comparison",
        "",
        f"Test anchor 2017-01-01, {n:,} customers, churn rate {churn:.3f}. Same labels for all three models.",
        f"AUROC intervals are 95% percentile bootstrap over customers ({N_BOOT} resamples).",
        "",
        "| Model | Test AUROC | 95% CI |",
        "|---|---|---|",
    ]
    for name in RUNS:
        lo, hi = np.percentile(boot[name], [2.5, 97.5])
        lines.append(f"| {name} | {point[name]:.4f} | [{lo:.4f}, {hi:.4f}] |")
    lines += [
        "",
        "| Difference (paired) | Estimate | 95% CI |",
        "|---|---|---|",
    ]
    for a, b in PAIRS:
        diff = boot[a] - boot[b]
        lo, hi = np.percentile(diff, [2.5, 97.5])
        lines.append(f"| {a} minus {b} | {point[a] - point[b]:+.4f} | [{lo:+.4f}, {hi:+.4f}] |")
    text = "\n".join(lines) + "\n"

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(text)
    print(text, flush=True)
    print(f"SUMMARY rel-amazon comparison: rows={n} " + " ".join(f"{k}={v:.4f}" for k, v in point.items()), flush=True)


if __name__ == "__main__":
    main()
