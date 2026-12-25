# PayGuard Evaluation Report

Generated at: `2026-12-25T10:15:12.339521+00:00`  
Seed: `42` | Total transactions: `25984` | Fraud rate: `2.952%`

## Temporal Split (Zero Leakage)

| Partition | Rows | Fraud Count | Fraud Rate |
|---|---:|---:|---:|
| `train` | 16897 | 488 | 2.888% |
| `val` | 3837 | 95 | 2.476% |
| `test` | 5240 | 182 | 3.473% |

## Model Comparison & Ablation Matrix (Test Set)

| Model | Feature Set | PR-AUC | ROC-AUC | Precision | Recall | Coord. Fraud Recall | FPs | Recall@1%FPR | ECE | Single p95 (ms) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `logreg_base` | `base` | 0.5055 | 0.9692 | 0.4295 | 0.6868 | 0.6164 | 166 | 0.3132 | 0.1060 | 1.973 |
| `logreg_tabular_velocity` | `tabular_velocity` | 0.9708 | 0.9990 | 0.9106 | 0.8956 | 0.8767 | 16 | 1.0000 | 0.0259 | 2.306 |
| `logreg_tabular_velocity_graph` | `tabular_velocity_graph` | 0.9829 | 0.9994 | 0.9072 | 0.9670 | 0.9589 | 18 | 1.0000 | 0.0086 | 2.594 |
| `xgb_tabular_velocity` | `tabular_velocity` | 0.9950 | 0.9998 | 0.9773 | 0.9450 | 0.9384 | 4 | 1.0000 | 0.0031 | 3.947 |
| `xgb_tabular_velocity_graph` | `tabular_velocity_graph` | 0.9989 | 1.0000 | 0.9628 | 0.9945 | 0.9931 | 7 | 1.0000 | 0.0044 | 3.279 |
| `xgb_tabular_velocity_graph_calibrated` | `tabular_velocity_graph` | 0.9979 | 0.9999 | 0.9628 | 0.9945 | 0.9931 | 7 | 1.0000 | 0.0014 | 3.279 |
| `graphsage_gnn` | `tabular_velocity_graph+mp_torch` | 0.9463 | 0.9981 | 0.8864 | 0.8571 | 0.8288 | 20 | 0.9780 | 0.0204 | n/a |

## Top Global SHAP Features (XGBoost + Graph)

| Rank | Feature | Mean |SHAP| |
|---:|---|---:|
| 1 | `amount` | 1.99189 |
| 2 | `receiver_out_degree_total` | 0.69420 |
| 3 | `cat_p2p` | 0.50082 |
| 4 | `sender_amt_zscore` | 0.49930 |
| 5 | `is_new_receiver_for_sender` | 0.49805 |
| 6 | `is_new_ip_for_sender` | 0.48013 |
| 7 | `log_amount` | 0.42170 |
| 8 | `sender_receiver_pair_count` | 0.39587 |
| 9 | `sender_secs_since_last_tx` | 0.39027 |
| 10 | `is_new_device_for_sender` | 0.34521 |
| 11 | `receiver_tx_count_1h` | 0.23136 |
| 12 | `device_unique_senders_24h` | 0.19748 |
| 13 | `sender_in_out_amt_ratio_2h` | 0.17924 |
| 14 | `sender_secs_since_last_inbound` | 0.17868 |
| 15 | `hour_cos` | 0.17031 |

## Error Analysis (Best Registered Model)

- **False Positives**: `7` (high amount >500: `5`, shared device: `6`, cold-start sender: `0`)
- **False Negatives**: `1` | By pattern: `{'mule_chain': 1}` | Mean prob: `0.3754`
