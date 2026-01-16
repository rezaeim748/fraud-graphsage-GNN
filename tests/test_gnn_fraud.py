"""Pytest suite for GraphSAGE message passing and fraud-ring ROC-AUC."""

from __future__ import annotations

from gnn_fraud.train_and_eval import train_and_evaluate


def test_graphsage_detects_fraud_rings_with_high_auc() -> None:
    rep = train_and_evaluate(epochs=50)
    assert rep["roc_auc"] >= 0.90
    assert rep["f1_score"] >= 0.75
