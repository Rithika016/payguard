# PayGuard

**Production-oriented financial fraud detection comparing causal graph features and inductive Graph Neural Networks on temporal transaction streams.**

![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)
![XGBoost](https://img.shields.io/badge/XGBoost-Tabular%20%2B%20Graph-189AB4)
![PyTorch](https://img.shields.io/badge/PyTorch-GraphSAGE-EE4C2C?logo=pytorch&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-Inference%20API-009688?logo=fastapi&logoColor=white)
![PostgreSQL](https://img.shields.io/badge/PostgreSQL-Audit%20Log-336791?logo=postgresql&logoColor=white)
![MLflow](https://img.shields.io/badge/MLflow-Experiment%20Tracking-0194E2?logo=mlflow&logoColor=white)
![Docker](https://img.shields.io/badge/Docker-Compose-2496ED?logo=docker&logoColor=white)

PayGuard evaluates whether **causal graph-derived features** and **2-layer GraphSAGE message passing** improve detection of **coordinated fraud rings** (smurfing fan-out, mule layering chains, and shared-device rings) over traditional tabular baselines — under strict chronological validation, zero training–serving skew, calibrated probabilities, SHAP explainability, and sub-5 ms p95 scoring latency.

> **Reproducibility guarantee:** Every metric in this document is generated verbatim by `python scripts/train_and_evaluate.py --seed 42 --days 60 --version v1.0.0`. Full artifacts: [`reports/REPORT.md`](reports/REPORT.md) and [`reports/evaluation_report.json`](reports/evaluation_report.json).

---

## Executive Summary

| Question | Measured Answer (`seed=42`, `test=5,240 tx`, `3.47%` fraud) |
|---|---|
| Do causal graph features help traditional ML? | **Yes.** Logistic Regression coordinated-fraud recall rose **87.67% → 95.89%** (`PR-AUC 0.9708 → 0.9829`). XGBoost rose **93.84% → 99.31%** (`PR-AUC 0.9950 → 0.9989`). |
| Did GraphSAGE beat XGBoost + graph features? | **No.** GraphSAGE achieved `0.9463` PR-AUC and `82.88%` coordinated-fraud recall vs. **`0.9989`** and **`99.31%`** for XGBoost + causal graph features — demonstrating that engineered online graph signals outperform a static-snapshot GNN when labeled fraud edges are scarce (`488` train positives). |
| Are predicted probabilities reliable for thresholding? | **Yes.** Validation-only isotonic calibration reduced Expected Calibration Error (ECE) by **68%** (`0.0044 → 0.0014`). |
| Can it serve synchronously on a payment path? | **Yes.** Single-transaction p95 inference latency is **`3.279 ms`** (`XGBoost + graph`). |

---

## System Architecture

```mermaid
flowchart LR
    subgraph Offline["Offline Training & Evaluation"]
        Gen["Deterministic Simulator<br/>(Hard Negatives + 3 Fraud Rings)"] --> Split["Chronological Split<br/>(2h Embargo Gap)"]
        Split --> FE1["CausalFeatureExtractor<br/>(46 Online Features)"]
        FE1 --> Models["LogReg · XGBoost · GraphSAGE"]
        Models --> Eval["PR-AUC · Slice Recall · ECE<br/>SHAP · FP/FN Error Analysis"]
        Eval --> MLflow["MLflow Tracking<br/>(SQLite Backend)"]
        Eval --> Reg["Versioned Model Registry<br/>(artifacts/models/)"]
    end

    subgraph Online["Online Serving Path"]
        Client["Payment Client"] --> API["FastAPI /api/v1/score<br/>(Pydantic Validation)"]
        API --> FE2["Shared CausalFeatureExtractor"]
        Reg -.->|"Hot-Swap Load"| API
        FE2 --> API
        API --> DB[("PostgreSQL 16 / SQLite<br/>Immutable Audit Log")]
        API --> Prom["/metrics (Prometheus)<br/>Latency · Decisions · Drift"]
    end
```

### Core Engineering Invariants
1. **Zero temporal leakage:** Strict chronological partitioning (`65% train / 15% val / 20% test`) with a **2-hour embargo gap** across split boundaries, enforced by `assert_no_temporal_leakage()`.
2. **Zero training–serving skew:** A single stateful [`CausalFeatureExtractor`](src/payguard/features/pipeline.py) computes features in both offline training and live `/api/v1/score` requests. At event `t`, every feature depends strictly on prior events `≤ t`.
3. **Offline/online compute separation:** Expensive global graph metrics (`PageRank`, `k-core`) live in [`batch_graph.py`](src/payguard/features/batch_graph.py) off the real-time authorization path.
4. **Hard negative realism:** Legitimate traffic explicitly includes household shared devices, payroll fan-out senders, and occasional high-value travel/electronics purchases to prevent trivial separation.

---

## Model Comparison & Ablation Matrix

Evaluated on held-out future transactions (`test=5,240`, `182` fraud events, `3.473%` fraud rate). Decision thresholds are selected strictly on `val` (`3,837` rows, `95` fraud) to maximize F1.

| Model | Feature Set | PR-AUC | ROC-AUC | Precision | Recall | Coord. Fraud Recall | FPs | Recall@1%FPR | ECE | Single p95 (ms) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `logreg_base` | `base` (18) | 0.5055 | 0.9692 | 0.4295 | 0.6868 | 0.6164 | 166 | 0.3132 | 0.1060 | 1.973 |
| `logreg_tabular_velocity` | `tabular_velocity` (30) | 0.9708 | 0.9990 | 0.9106 | 0.8956 | 0.8767 | 16 | 1.0000 | 0.0259 | 2.306 |
| `logreg_tabular_velocity_graph` | `tabular_velocity_graph` (46) | 0.9829 | 0.9994 | 0.9072 | 0.9670 | 0.9589 | 18 | 1.0000 | 0.0086 | 2.594 |
| `xgb_tabular_velocity` | `tabular_velocity` (30) | 0.9950 | 0.9998 | 0.9773 | 0.9450 | 0.9384 | 4 | 1.0000 | 0.0031 | 3.947 |
| **`xgb_tabular_velocity_graph`** | `tabular_velocity_graph` (46) | **0.9989** | **1.0000** | 0.9628 | **0.9945** | **0.9931** | 7 | **1.0000** | 0.0044 | **3.279** |
| **`xgb_tabular_velocity_graph_calibrated`** | `tabular_velocity_graph` (46) | 0.9979 | 0.9999 | 0.9628 | **0.9945** | **0.9931** | 7 | **1.0000** | **0.0014** | **3.279** |
| `graphsage_gnn` | `tabular_velocity_graph+mp_torch` | 0.9463 | 0.9981 | 0.8864 | 0.8571 | 0.8288 | 20 | 0.9780 | 0.0204 | n/a |

### Temporal Split Breakdown

| Partition | Rows | Fraud Count | Fraud Rate |
|---|---:|---:|---:|
| `train` | 16,897 | 488 | 2.888% |
| `val` | 3,837 | 95 | 2.476% |
| `test` | 5,240 | 182 | 3.473% |

---

## Explainability & Error Analysis

### Top SHAP Features (`xgb_tabular_velocity_graph`)

| Rank | Feature | Category | Mean \|SHAP\| |
|---:|---|---|---:|
| 1 | `amount` | Base | 1.99189 |
| 2 | `receiver_out_degree_total` | **Graph** | 0.69420 |
| 3 | `cat_p2p` | Base | 0.50082 |
| 4 | `sender_amt_zscore` | Velocity | 0.49930 |
| 5 | `is_new_receiver_for_sender` | Velocity | 0.49805 |
| 6 | `is_new_ip_for_sender` | Velocity | 0.48013 |
| 7 | `log_amount` | Base | 0.42170 |
| 8 | `sender_receiver_pair_count` | **Graph** | 0.39587 |
| 9 | `sender_secs_since_last_tx` | Velocity | 0.39027 |
| 10 | `is_new_device_for_sender` | Velocity | 0.34521 |
| 11 | `receiver_tx_count_1h` | Velocity | 0.23136 |
| 12 | `device_unique_senders_24h` | **Graph** | 0.19748 |
| 13 | `sender_in_out_amt_ratio_2h` | **Graph** | 0.17924 |
| 14 | `sender_secs_since_last_inbound` | **Graph** | 0.17868 |
| 15 | `hour_cos` | Base | 0.17031 |

### Failure Mode Analysis (`xgb_tabular_velocity_graph`, test set)

- **False Positives (`7` total):** `6` involved shared household devices and `5` exceeded `\$500` — precisely the legitimate hard negatives intentionally injected to stress-test precision. Zero false positives came from cold-start senders.
- **False Negatives (`1` total):** `mule_chain` (`p = 0.3754`, just below decision threshold).

---

## Feature Engineering

All 46 features are computed incrementally in `O(1)` amortized time per event using rolling `deque` windows, Welford online variance, and a Disjoint Set Union (DSU) structure:

| Group | Count | Representative Signals |
|---|---:|---|
| **Base** | 18 | `amount`, `log_amount`, cyclical `hour_sin/cos`, `day_of_week`, `is_night`, channel & category one-hots |
| **Velocity** | 12 | Sender/receiver 1h & 24h counts, 24h spend sum, inter-arrival time, Welford amount z-score, new device/IP/receiver flags |
| **Causal Graph** | 16 | Sender/receiver in & out degree, 2h in/out flow ratio, time since last inbound transfer, shared device/IP sender counts (24h & total), reciprocal edge flag, pair frequency, DSU component size |

---

## Inference API

FastAPI service ([`src/payguard/api/main.py`](src/payguard/api/main.py)) with strict Pydantic validation (rejects non-positive amounts, unknown merchant categories, and self-transfers), semantic model versioning, immutable audit logging, and Prometheus exposition.

| Method | Endpoint | Purpose |
|---|---|---|
| `POST` | `/api/v1/score` | Score a payment event; returns `APPROVE` / `REVIEW` / `BLOCK`, probability, latency, and optional SHAP reason codes |
| `GET` | `/api/v1/models` | List registered model versions and metadata |
| `POST` | `/api/v1/models/{model_name}/activate?version=...` | Hot-swap active model without restarting the server |
| `GET` | `/api/v1/predictions?limit=25` | Inspect recent PostgreSQL/SQLite audit records |
| `GET` | `/api/v1/monitoring` | JSON snapshot of p50/p95/p99 latency, decision mix, and score drift proxy |
| `GET` | `/metrics` | Prometheus metrics endpoint |
| `GET` | `/health` | Readiness probe and active model manifest |

---

## Quickstart

### 1. Local Setup & Reproducible Benchmark

```powershell
git clone https://github.com/Rithika016/payguard.git
cd payguard
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt

python scripts/train_and_evaluate.py --seed 42 --days 60 --version v1.0.0
pytest -v
```

View tracked experiments in MLflow:

```powershell
mlflow ui --backend-store-uri sqlite:///artifacts/mlflow.db
```

### 2. Full Stack with Docker Compose (PostgreSQL 16 + MLflow + FastAPI)

```bash
docker compose up --build
```

Interactive OpenAPI docs: `http://localhost:8000/docs`

---

## Design Decisions & Trade-Offs

| Decision | Alternative Rejected | Rationale |
|---|---|---|
| Chronological split + 2h embargo | Stratified random K-fold | Random splits leak future device links, baselines, and active fraud rings into training, inflating offline PR-AUC. |
| Shared `CausalFeatureExtractor` | Separate Pandas ETL & SQL serving queries | Eliminates training–serving skew and guarantees identical numerical semantics online and offline. |
| PR-AUC & Recall@1%FPR | Accuracy / ROC-AUC alone | Under ~3% fraud prevalence, accuracy hides false-positive analyst load; PR-AUC directly reflects queue precision. |
| XGBoost + graph features over GNN in serving | Full Temporal Graph Network (TGN) | Higher measured PR-AUC (`0.9989` vs `0.9463`), better calibration, native SHAP reason codes, and simpler `3.3 ms` p95 serving. |
| Validation-only isotonic calibration | Uncalibrated `scale_pos_weight` scores | Class weighting shifts probabilities away from true base rates; calibration restores trustworthy threshold semantics (`ECE 0.0014`). |
| SQLite MLflow backend by default | Deprecated filesystem `mlruns/` store | Compatible with current MLflow releases and mirrors PostgreSQL-backed production deployments. |

---

## Known Limitations

1. **Synthetic transaction data:** Real payment streams (e.g., IEEE-CIS, PaySim, Elliptic) exhibit 30–90 day chargeback label delays, merchant entity resolution noise, and adversarial drift. Hard negatives are explicitly simulated, but real-world validation remains essential.
2. **In-memory feature state:** `CausalFeatureExtractor` stores rolling windows in process memory for zero-dependency execution. Horizontally scaled production deployments should externalize state to Redis / Feast or a stream processor (Kafka + Flink).
3. **Static snapshot GraphSAGE vs. Temporal GNNs:** `gnn.py` aggregates over a historical snapshot rather than continuous-time memory networks (e.g., TGN/TGAT). On larger multi-million-edge graphs, mini-batch `NeighborLoader` sampling and temporal edge attention are natural next steps.
4. **PyTorch Geometric JIT compatibility:** On newer PyTorch builds without `torch.jit.script`, `gnn.py` automatically falls back to a mathematically identical pure-PyTorch mean-aggregator (`_PureSAGEConv`) so GNN benchmarks remain reproducible.

---

## Repository Structure

```text
payguard/
├── Dockerfile
├── docker-compose.yml              # PostgreSQL 16 + MLflow + FastAPI
├── pyproject.toml
├── requirements.txt
├── .env.example
├── reports/
│   ├── REPORT.md                   # Generated evaluation table & error analysis
│   └── evaluation_report.json      # Machine-readable benchmark output
├── scripts/
│   └── train_and_evaluate.py       # End-to-end reproducible runner
├── src/payguard/
│   ├── config.py                   # Pydantic Settings (PAYGUARD_* env vars)
│   ├── data/                       # Schema, generator, chronological split
│   ├── features/                   # Online CausalFeatureExtractor & batch NetworkX priors
│   ├── models/                     # LogReg/XGBoost, GraphSAGE (+ pure-PyTorch fallback), registry
│   ├── evaluation/                 # PR-AUC, ECE, calibration, SHAP, error analysis, MLflow
│   ├── db/                         # SQLAlchemy PredictionLog & engine factory
│   └── api/                        # FastAPI service, Pydantic schemas, Prometheus monitoring
└── tests/
    ├── test_data_and_features.py   # Determinism, embargo, zero-leakage assertions
    └── test_metrics_and_api.py     # Calibration, validation, scoring, monitoring tests
```
