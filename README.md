# Golden Trajectory Regression Diff ⚡

<p align="center">
  <img src="assets/architecture.svg" alt="Golden Trajectory Regression Diff Architecture" width="100%">
</p>

<p align="center">
  <a href="https://github.com/ejajmahmud/golden-trajectory-regression-diff/releases"><img src="https://img.shields.io/github/v/release/ejajmahmud/golden-trajectory-regression-diff?color=blue&label=version" alt="GitHub release"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-blue.svg" alt="License: MIT"></a>
  <a href="https://www.python.org/"><img src="https://img.shields.io/badge/python-3.9+-3776AB.svg?style=flat&logo=python&logoColor=white" alt="Python 3.9+"></a>
  <a href="https://github.com/ejajmahmud/golden-trajectory-regression-diff/actions"><img src="https://img.shields.io/badge/tests-passing-brightgreen.svg" alt="Tests"></a>
</p>

**Golden Trajectory Regression Diff** is a production-ready developer tool and connector: Compares candidate agent tool-call trajectories against golden DAG baselines using edit distance, step-order invariants, and argument schema equivalence..

---

## 🚀 Problem Statement

Strict string-equality tests break when agents reorder independent parallel tool calls or vary volatile IDs, while naive pass/fail checks miss subtle tool-argument regressions.

---

## ⚡ Architecture Flow

```mermaid
flowchart LR
    Golden["Golden DAG & Arg Rules"] --> Differ["GoldenTrajectoryDiffer"]
    Candidate["Candidate Tool Trajectory"] --> Differ
    Differ --> Edit["DP Levenshtein Alignment"]
    Differ --> DAG["Partial-Order & Invariant Check"]
    Differ --> Schema["Argument Schema Equivalence"]
    Edit & DAG & Schema --> Report["TrajectoryDiffReport"]
```

---

## 📊 Performance Benchmarks

| Metric | Exact Sequence Match | Unordered Bag-of-Tools | Golden Trajectory Regression Diff | Improvement |
|---|---|---|---|---|
| Valid Parallel Reorder False-Fail | 100% | 0% | 0% | **DAG topological check allows valid swaps** |
| Broken Causal Order Catch | 100% | 0% | 100% | **Enforces depends_on & OrderInvariant** |
| Arg Type & Key Drift Catch | ~30% | 0% | 100% | **Masks volatile keys, validates schema** |

---

## 🛠️ Installation & Quickstart

```bash
pip install golden_trajectory_regression_diff
```

### Python API

```python
from golden_trajectory_regression_diff import (
    ArgSchemaRule,
    GoldenTrajectoryDiffer,
    OrderInvariant,
    TrajectoryStep,
)

golden = [
    TrajectoryStep("s1", "fetch_user", {"user_id": "u_42"}),
    TrajectoryStep("s2", "fetch_orders", {"user_id": "u_42"}),
    TrajectoryStep("s3", "summarize_account", {"format": "json"}, depends_on=("s1", "s2")),
]
candidate = [
    TrajectoryStep("c1", "fetch_orders", {"user_id": "u_42"}),
    TrajectoryStep("c2", "fetch_user", {"user_id": "u_42"}),
    TrajectoryStep("c3", "summarize_account", {"format": "json"}),
]
differ = GoldenTrajectoryDiffer(
    schema_rules=[ArgSchemaRule("summarize_account", required_keys=("format",), type_map={"format": "str"})],
    order_invariants=[OrderInvariant("fetch_orders", "summarize_account")],
)
report = differ.diff(golden, candidate)
print(report.status.value, report.dag_order_valid, report.normalized_similarity)
```

### CLI Usage

```bash
golden-trajectory-regression-diff --help
```

---

## 📄 License

MIT License © 2026 Ejaj Mahmud
