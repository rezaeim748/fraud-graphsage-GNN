"""From-scratch PyTorch GraphSAGE message-passing GNN for transaction fraud-ring detection."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.metrics import f1_score, roc_auc_score
import torch
import torch.nn as nn
import torch.nn.functional as F


class SAGEConv(nn.Module):
    """Inductive GraphSAGE layer: h_v' = ReLU(W_self h_v + W_neigh MEAN_{u in N(v)} h_u)."""

    def __init__(self, in_dim: int, out_dim: int) -> None:
        super().__init__()
        self.lin_self = nn.Linear(in_dim, out_dim)
        self.lin_neigh = nn.Linear(in_dim, out_dim, bias=False)

    def forward(self, x: torch.Tensor, adj_norm: torch.Tensor) -> torch.Tensor:
        neigh = adj_norm @ x
        return self.lin_self(x) + self.lin_neigh(neigh)


class FraudGraphSAGE(nn.Module):
    def __init__(self, in_dim: int = 8, hidden_dim: int = 32) -> None:
        super().__init__()
        self.conv1 = SAGEConv(in_dim, hidden_dim)
        self.conv2 = SAGEConv(hidden_dim, 16)
        self.head = nn.Linear(16, 1)

    def forward(self, x: torch.Tensor, adj_norm: torch.Tensor) -> torch.Tensor:
        h = F.relu(self.conv1(x, adj_norm))
        h = F.dropout(h, p=0.15, training=self.training)
        h = F.relu(self.conv2(h, adj_norm))
        return self.head(h).squeeze(-1)


def generate_transaction_graph(n_nodes: int = 400, n_fraud: int = 60, seed: int = 42) -> dict[str, Any]:
    """Generate a transaction graph with benign accounts and tightly linked fraud rings."""
    rng = np.random.default_rng(seed)
    labels = np.zeros(n_nodes, dtype=np.float32)
    labels[:n_fraud] = 1.0

    # Node features: [tx_velocity, avg_amt, night_ratio, new_counterparty_ratio, ...]
    feats = rng.normal(0.0, 1.0, size=(n_nodes, 8)).astype(np.float32)
    feats[:n_fraud, 0] += 1.4  # elevated velocity
    feats[:n_fraud, 2] += 1.1  # unusual hours

    adj = np.zeros((n_nodes, n_nodes), dtype=np.float32)
    # Benign sparse random transactions
    for i in range(n_nodes):
        for _ in range(3):
            j = int(rng.integers(0, n_nodes))
            if i != j:
                adj[i, j] = 1.0
                adj[j, i] = 1.0
    # Dense fraud-ring transfer cliques (structural graph signal!)
    for ring_start in range(0, n_fraud, 10):
        ring = range(ring_start, min(n_fraud, ring_start + 10))
        for u in ring:
            for v in ring:
                if u != v and rng.random() < 0.65:
                    adj[u, v] = 1.0

    deg = np.maximum(1.0, adj.sum(axis=1, keepdims=True))
    adj_norm = adj / deg
    return {"x": torch.from_numpy(feats), "adj_norm": torch.from_numpy(adj_norm), "y": torch.from_numpy(labels)}


def train_and_evaluate(epochs: int = 60) -> dict[str, Any]:
    torch.manual_seed(42)
    g = generate_transaction_graph(400, 60, seed=42)
    n = len(g["y"])
    perm = torch.randperm(n)
    tr_idx, te_idx = perm[:280], perm[280:]

    model = FraudGraphSAGE(in_dim=8, hidden_dim=32)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-2, weight_decay=1e-4)
    pos_weight = torch.tensor([4.5])
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=pos_weight)

    for _ in range(epochs):
        model.train()
        opt.zero_grad()
        logits = model(g["x"], g["adj_norm"])
        loss = loss_fn(logits[tr_idx], g["y"][tr_idx])
        loss.backward()
        opt.step()

    model.eval()
    with torch.no_grad():
        probs = torch.sigmoid(model(g["x"], g["adj_norm"])).numpy()
    yt = g["y"][te_idx].numpy()
    yp = probs[te_idx]
    auc = round(float(roc_auc_score(yt, yp)), 4)
    f1 = round(float(f1_score(yt, (yp >= 0.5).astype(int))), 4)
    rep = {"nodes": n, "test_nodes": len(te_idx), "roc_auc": auc, "f1_score": f1}
    docs = Path(__file__).resolve().parent.parent / "docs"
    docs.mkdir(parents=True, exist_ok=True)
    (docs / "benchmark_results.json").write_text(json.dumps(rep, indent=2), encoding="utf-8")
    return rep


if __name__ == "__main__":
    print(json.dumps(train_and_evaluate(), indent=2))
