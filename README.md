# FraudGraph — PyTorch GraphSAGE Fraud-Ring Detection Service

Graph Neural Network (GNN) fraud-ring detection benchmark implementing a two-layer **GraphSAGE** (mean neighborhood aggregation + self-feature concatenation) in pure PyTorch on a synthetic transaction/account graph with injected fraud rings.

## Architecture & Features
- **Synthetic Fraud-Ring Graph Generator**: Constructs a 400-node account graph with normal transaction clusters plus densely interconnected fraud rings (higher transaction velocity, anomalous amount ratios, and shared-counterparty edges).
- **Pure PyTorch GraphSAGE (`gnn_fraud/train_and_eval.py`)**: Two-layer mean-aggregation GraphSAGE (`[h_self || h_neigh]`) trained with class-weighted cross-entropy loss to handle class imbalance.
- **Reproducible Evaluation & CI**: Deterministic train/test node split evaluated with ROC-AUC and F1 score, verified in GitHub Actions CI.

## Measured Results (Synthetic 400-Node Graph, 120 Test Nodes)
| Metric | Measured Value |
| :--- | :---: |
| **Test ROC-AUC** | **0.9787** |
| **Test F1 Score** | **0.8333** |

*Note: Evaluated on a self-contained synthetic fraud-ring graph for reproducible local and CI benchmarking; not evaluated on proprietary banking datasets.*

## Quickstart
```bash
pip install --extra-index-url https://download.pytorch.org/whl/cpu -r requirements.txt
pytest -v
python -m gnn_fraud.train_and_eval
```
