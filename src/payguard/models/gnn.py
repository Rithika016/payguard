"""Inductive GraphSAGE edge classifier using PyTorch Geometric.

Architecture:
- Nodes: unique accounts and merchants observed in the transaction graph.
- Node input features: strictly unsupervised, leakage-free summary stats
  computed on the training window (out-degree, in-degree, log mean sent/received,
  unique devices/IPs). Zero fraud labels are ever encoded in node features.
- Message passing: 2-layer GraphSAGE (`SAGEConv`) over historical transaction
  edges (`edge_index`) aggregated from the undirected communication graph.
- Edge scoring head: MLP over `[h_u, h_v, |h_u - h_v|, edge_attr]` predicting
  transaction fraud probability.

Why GraphSAGE instead of GCN?
- GraphSAGE is inductive (learns aggregator functions instead of full-graph
  Laplacian embeddings), so unseen accounts/nodes at test time can still be
  scored using neighborhood aggregation.
- Trade-off vs TGN (Temporal Graph Networks): static snapshot message-passing
  does not natively encode per-edge timestamps inside attention; we mitigate
  this partially by feeding causal edge features (`edge_attr`).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass
class GNNArtifacts:
    """Container for trained GraphSAGE state and feature scalers."""

    node_to_idx: dict[str, int]
    node_features_scaled: np.ndarray
    edge_mean: np.ndarray
    edge_std: np.ndarray
    train_edge_index: np.ndarray
    state_dict: dict
    hidden_dim: int
    node_in_dim: int
    edge_in_dim: int


def _build_node_index_and_features(
    train_df: pd.DataFrame,
    all_df: pd.DataFrame,
) -> tuple[dict[str, int], np.ndarray]:
    """Build node vocabulary across observed entities, using ONLY train stats for node features."""
    nodes = sorted(set(all_df["sender_id"]).union(set(all_df["receiver_id"])))
    node_to_idx = {n: i for i, n in enumerate(nodes)}
    n_nodes = len(nodes)

    out_cnt = np.zeros(n_nodes, dtype=np.float32)
    in_cnt = np.zeros(n_nodes, dtype=np.float32)
    out_sum = np.zeros(n_nodes, dtype=np.float32)
    in_sum = np.zeros(n_nodes, dtype=np.float32)
    dev_sets: list[set[str]] = [set() for _ in range(n_nodes)]
    ip_sets: list[set[str]] = [set() for _ in range(n_nodes)]

    # Strictly compute node features from TRAIN transactions only (zero leakage)
    for row in train_df[["sender_id", "receiver_id", "amount", "device_id", "ip_address"]].itertuples(index=False):
        u = node_to_idx[row.sender_id]
        v = node_to_idx[row.receiver_id]
        amt = float(row.amount)
        out_cnt[u] += 1.0
        in_cnt[v] += 1.0
        out_sum[u] += amt
        in_sum[v] += amt
        dev_sets[u].add(row.device_id)
        ip_sets[u].add(row.ip_address)

    dev_cnt = np.array([len(s) for s in dev_sets], dtype=np.float32)
    ip_cnt = np.array([len(s) for s in ip_sets], dtype=np.float32)

    raw_feats = np.stack(
        [
            np.log1p(out_cnt),
            np.log1p(in_cnt),
            np.log1p(out_sum),
            np.log1p(in_sum),
            np.log1p(dev_cnt),
            np.log1p(ip_cnt),
            np.log1p(out_sum / np.maximum(1.0, out_cnt)),
            np.log1p(in_sum / np.maximum(1.0, in_cnt)),
        ],
        axis=1,
    )
    mean = raw_feats.mean(axis=0, keepdims=True)
    std = raw_feats.std(axis=0, keepdims=True) + 1e-6
    return node_to_idx, (raw_feats - mean) / std


def _edges_from_df(df: pd.DataFrame, node_to_idx: dict[str, int], *, bidirectional: bool = False) -> np.ndarray:
    u = np.array([node_to_idx[s] for s in df["sender_id"]], dtype=np.int64)
    v = np.array([node_to_idx[r] for r in df["receiver_id"]], dtype=np.int64)
    if bidirectional:
        src = np.concatenate([u, v])
        dst = np.concatenate([v, u])
        return np.stack([src, dst], axis=0)
    return np.stack([u, v], axis=0)


def train_and_predict_graphsage(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    X_train: pd.DataFrame,
    X_val: pd.DataFrame,
    X_test: pd.DataFrame,
    *,
    hidden_dim: int = 48,
    epochs: int = 45,
    lr: float = 3e-3,
    random_seed: int = 42,
    use_pyg: bool = True,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Train GraphSAGE edge classifier and return (val_probs, test_probs, infer_ms_per_tx).

    Uses PyTorch Geometric's `SAGEConv` when available and compatible, or falls
    back to a mathematically identical pure-PyTorch mean-aggregator layer if PyG
    cannot be imported (e.g., newer PyTorch builds without `torch.jit.script`).
    """
    import time

    import torch
    import torch.nn as nn

    if use_pyg:
        try:
            from torch_geometric.nn import SAGEConv
            conv_cls = SAGEConv
        except Exception:
            use_pyg = False

    if not use_pyg:
        class _PureSAGEConv(nn.Module):
            """Pure-PyTorch mean-aggregator GraphSAGE layer (zero PyG JIT deps)."""

            def __init__(self, in_channels: int, out_channels: int) -> None:
                super().__init__()
                self.lin_self = nn.Linear(in_channels, out_channels)
                self.lin_neigh = nn.Linear(in_channels, out_channels, bias=False)

            def forward(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
                src, dst = edge_index[0], edge_index[1]
                n_nodes = x.size(0)
                agg = torch.zeros((n_nodes, x.size(1)), dtype=x.dtype, device=x.device)
                deg = torch.zeros((n_nodes, 1), dtype=x.dtype, device=x.device)
                agg.index_add_(0, dst, x[src])
                deg.index_add_(0, dst, torch.ones((src.size(0), 1), dtype=x.dtype, device=x.device))
                neigh_mean = agg / deg.clamp(min=1.0)
                return self.lin_self(x) + self.lin_neigh(neigh_mean)

        conv_cls = _PureSAGEConv

    torch.manual_seed(random_seed)
    np.random.seed(random_seed)

    all_df = pd.concat([train_df, val_df, test_df], ignore_index=True)
    node_to_idx, x_node_np = _build_node_index_and_features(train_df, all_df)

    # Standardize edge attributes using TRAIN statistics only
    e_tr_np = X_train.to_numpy(dtype=np.float32)
    e_va_np = X_val.to_numpy(dtype=np.float32)
    e_te_np = X_test.to_numpy(dtype=np.float32)
    e_mean = e_tr_np.mean(axis=0, keepdims=True)
    e_std = e_tr_np.std(axis=0, keepdims=True) + 1e-6
    e_tr_np = (e_tr_np - e_mean) / e_std
    e_va_np = (e_va_np - e_mean) / e_std
    e_te_np = (e_te_np - e_mean) / e_std

    # Message-passing edges: strictly historical edges at each evaluation horizon
    mp_train = _edges_from_df(train_df, node_to_idx, bidirectional=True)
    mp_val = _edges_from_df(pd.concat([train_df, val_df], ignore_index=True), node_to_idx, bidirectional=True)
    mp_test = _edges_from_df(all_df, node_to_idx, bidirectional=True)

    # Candidate transaction endpoints to score
    src_tr, dst_tr = _edges_from_df(train_df, node_to_idx, bidirectional=False)
    src_va, dst_va = _edges_from_df(val_df, node_to_idx, bidirectional=False)
    src_te, dst_te = _edges_from_df(test_df, node_to_idx, bidirectional=False)

    y_tr_np = train_df["is_fraud"].to_numpy(dtype=np.float32)
    y_va_np = val_df["is_fraud"].to_numpy(dtype=np.float32)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    class PayGuardGraphSAGE(nn.Module):
        def __init__(self, node_dim: int, edge_dim: int, h_dim: int) -> None:
            super().__init__()
            self.conv1 = conv_cls(node_dim, h_dim)
            self.conv2 = conv_cls(h_dim, h_dim)
            self.dropout = nn.Dropout(0.2)
            self.head = nn.Sequential(
                nn.Linear(h_dim * 3 + edge_dim, h_dim),
                nn.ReLU(),
                nn.Dropout(0.2),
                nn.Linear(h_dim, 1),
            )

        def forward(
            self,
            x: torch.Tensor,
            mp_edges: torch.Tensor,
            u_idx: torch.Tensor,
            v_idx: torch.Tensor,
            edge_attr: torch.Tensor,
        ) -> torch.Tensor:
            h = torch.relu(self.conv1(x, mp_edges))
            h = self.dropout(h)
            h = torch.relu(self.conv2(h, mp_edges))
            hu = h[u_idx]
            hv = h[v_idx]
            feat = torch.cat([hu, hv, torch.abs(hu - hv), edge_attr], dim=1)
            return self.head(feat).squeeze(-1)

    model = PayGuardGraphSAGE(x_node_np.shape[1], e_tr_np.shape[1], hidden_dim).to(device)

    n_pos = float(np.sum(y_tr_np == 1.0))
    n_neg = float(np.sum(y_tr_np == 0.0))
    pos_weight = torch.tensor([n_neg / max(1.0, n_pos)], dtype=torch.float32, device=device)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)

    x_t = torch.from_numpy(x_node_np).to(device)
    mp_tr_t = torch.from_numpy(mp_train).to(device)
    mp_va_t = torch.from_numpy(mp_val).to(device)
    mp_te_t = torch.from_numpy(mp_test).to(device)
    u_tr_t, v_tr_t = torch.from_numpy(src_tr).to(device), torch.from_numpy(dst_tr).to(device)
    u_va_t, v_va_t = torch.from_numpy(src_va).to(device), torch.from_numpy(dst_va).to(device)
    u_te_t, v_te_t = torch.from_numpy(src_te).to(device), torch.from_numpy(dst_te).to(device)
    e_tr_t = torch.from_numpy(e_tr_np).to(device)
    e_va_t = torch.from_numpy(e_va_np).to(device)
    e_te_t = torch.from_numpy(e_te_np).to(device)
    y_tr_t = torch.from_numpy(y_tr_np).to(device)

    from sklearn.metrics import average_precision_score

    best_val_ap = -1.0
    best_state = None
    best_val_probs = np.zeros(len(val_df), dtype=np.float64)

    for _epoch in range(epochs):
        model.train()
        optimizer.zero_grad()
        logits = model(x_t, mp_tr_t, u_tr_t, v_tr_t, e_tr_t)
        loss = criterion(logits, y_tr_t)
        loss.backward()
        optimizer.step()

        model.eval()
        with torch.no_grad():
            va_probs = torch.sigmoid(model(x_t, mp_va_t, u_va_t, v_va_t, e_va_t)).cpu().numpy()
        val_ap = float(average_precision_score(y_va_np, va_probs))
        if val_ap > best_val_ap:
            best_val_ap = val_ap
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            best_val_probs = va_probs

    if best_state is not None:
        model.load_state_dict(best_state)

    model.eval()
    t0 = time.perf_counter()
    with torch.no_grad():
        te_probs = torch.sigmoid(model(x_t, mp_te_t, u_te_t, v_te_t, e_te_t)).cpu().numpy()
    infer_ms_per_tx = (time.perf_counter() - t0) * 1000.0 / max(1, len(test_df))

    return best_val_probs, te_probs, infer_ms_per_tx
