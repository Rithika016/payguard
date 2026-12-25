"""Offline batch graph analytics (NetworkX) computed strictly on a historical snapshot.

Why separate from `CausalFeatureExtractor`?
- Computing global PageRank or Louvain/component analytics on every incoming
  transaction is too slow for sub-10ms real-time payment authorization.
- In production, batch graph jobs run periodically (e.g., hourly/nightly) over
  historical windows strictly <= `cutoff_ts` and materialize node priors into
  a feature store (Redis/Feast).
- IMPORTANT: Never fit this graph on the validation or test period, and never
  encode `is_fraud` labels into graph structure without strict out-of-time
  lagging (label delay in real banking is often 30-90 days!).
"""

from __future__ import annotations

import pandas as pd


def compute_historical_node_priors(
    history_df: pd.DataFrame,
    cutoff_ts: pd.Timestamp | None = None,
) -> pd.DataFrame:
    """Compute node-level PageRank and degree priors strictly from historical edges."""
    import networkx as nx  # Lazy import so real-time service stays lightweight

    if cutoff_ts is not None:
        hist = history_df[history_df["timestamp"] <= cutoff_ts]
    else:
        hist = history_df

    g = nx.DiGraph()
    for row in hist[["sender_id", "receiver_id", "amount"]].itertuples(index=False):
        if g.has_edge(row.sender_id, row.receiver_id):
            g[row.sender_id][row.receiver_id]["weight"] += float(row.amount)
        else:
            g.add_edge(row.sender_id, row.receiver_id, weight=float(row.amount))

    if g.number_of_nodes() == 0:
        return pd.DataFrame(columns=["node_id", "pagerank", "in_degree", "out_degree", "undirected_core"])

    pagerank = nx.pagerank(g, alpha=0.85, weight="weight", max_iter=100)
    undir = g.to_undirected()
    undir.remove_edges_from(nx.selfloop_edges(undir))
    core_num = nx.core_number(undir)

    records = [
        {
            "node_id": n,
            "pagerank": float(pagerank.get(n, 0.0)),
            "in_degree": int(g.in_degree(n)),
            "out_degree": int(g.out_degree(n)),
            "undirected_core": int(core_num.get(n, 0)),
        }
        for n in g.nodes()
    ]
    return pd.DataFrame.from_records(records)
