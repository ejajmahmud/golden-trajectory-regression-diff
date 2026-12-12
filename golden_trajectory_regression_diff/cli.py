"""CLI entrypoint for golden-trajectory-regression-diff."""
import argparse
import json
import sys
from typing import List, Optional

from .core import ArgSchemaRule, GoldenTrajectoryDiffer, OrderInvariant, TrajectoryStep


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        prog="golden-trajectory-regression-diff",
        description="Compare candidate agent tool trajectories against a golden DAG baseline.",
    )
    parser.add_argument("--min-similarity", type=float, default=0.75, help="Minimum normalized trajectory similarity")
    parser.add_argument("--break-order", action="store_true", help="Simulate a causal DAG order violation")
    args = parser.parse_args(argv)

    if not (0.0 <= args.min_similarity <= 1.0):
        print(json.dumps({"error": "min-similarity must be between 0.0 and 1.0"}))
        return 1

    golden = [
        TrajectoryStep("g1", "fetch_profile", {"user_id": "u1"}),
        TrajectoryStep("g2", "fetch_balance", {"user_id": "u1"}),
        TrajectoryStep("g3", "render_reply", {"format": "markdown"}, depends_on=("g1", "g2")),
    ]
    if args.break_order:
        candidate = [
            TrajectoryStep("c1", "render_reply", {"format": "markdown"}),
            TrajectoryStep("c2", "fetch_profile", {"user_id": "u1"}),
            TrajectoryStep("c3", "fetch_balance", {"user_id": "u1"}),
        ]
    else:
        candidate = [
            TrajectoryStep("c1", "fetch_balance", {"user_id": "u1"}),
            TrajectoryStep("c2", "fetch_profile", {"user_id": "u1"}),
            TrajectoryStep("c3", "render_reply", {"format": "markdown"}),
        ]

    differ = GoldenTrajectoryDiffer(
        schema_rules=[ArgSchemaRule("render_reply", required_keys=("format",), type_map={"format": "str"})],
        order_invariants=[OrderInvariant("fetch_profile", "render_reply")],
        min_similarity=args.min_similarity,
    )
    report = differ.diff(golden, candidate)
    out = {
        "status": report.status.value,
        "edit_distance": report.edit_distance,
        "normalized_similarity": report.normalized_similarity,
        "dag_order_valid": report.dag_order_valid,
        "invariant_violations": report.invariant_violations,
        "schema_violations": report.schema_violations,
    }
    print(json.dumps(out, indent=2))
    return 0 if report.status.value != "regression" else 1


if __name__ == "__main__":
    sys.exit(main())
