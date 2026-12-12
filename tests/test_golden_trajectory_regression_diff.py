"""Unit tests for golden-trajectory-regression-diff."""
import io
import json
import unittest
from contextlib import redirect_stdout

from golden_trajectory_regression_diff import (
    ArgSchemaRule,
    DiffStatus,
    GoldenTrajectoryDiffer,
    OrderInvariant,
    TrajectoryStep,
)
from golden_trajectory_regression_diff.cli import main


class TestGoldenTrajectoryRegressionDiff(unittest.TestCase):
    def test_valid_dag_reorder_passes(self) -> None:
        golden = [
            TrajectoryStep("s1", "fetch_user", {"id": 1}),
            TrajectoryStep("s2", "fetch_prefs", {"id": 1}),
            TrajectoryStep("s3", "compose", {"mode": "short"}, depends_on=("s1", "s2")),
        ]
        candidate = [
            TrajectoryStep("c1", "fetch_prefs", {"id": 1}),
            TrajectoryStep("c2", "fetch_user", {"id": 1}),
            TrajectoryStep("c3", "compose", {"mode": "short"}),
        ]
        report = GoldenTrajectoryDiffer().diff(golden, candidate)
        self.assertEqual(report.status, DiffStatus.PASS)
        self.assertTrue(report.dag_order_valid)
        self.assertEqual(report.normalized_similarity, 1.0)

    def test_dag_dependency_violation_triggers_regression(self) -> None:
        golden = [
            TrajectoryStep("s1", "auth_login", {}),
            TrajectoryStep("s2", "query_db", {}, depends_on=("s1",)),
        ]
        candidate = [
            TrajectoryStep("c1", "query_db", {}),
            TrajectoryStep("c2", "auth_login", {}),
        ]
        report = GoldenTrajectoryDiffer().diff(golden, candidate)
        self.assertEqual(report.status, DiffStatus.REGRESSION)
        self.assertFalse(report.dag_order_valid)
        self.assertTrue(report.invariant_violations)

    def test_schema_rule_and_volatile_key_masking(self) -> None:
        golden = [TrajectoryStep("s1", "search", {"query": "rag", "timestamp": 100})]
        cand_ok = [TrajectoryStep("c1", "search", {"query": "rag", "timestamp": 999})]
        cand_bad = [TrajectoryStep("c1", "search", {"query": 123})]
        differ = GoldenTrajectoryDiffer(
            schema_rules=[
                ArgSchemaRule("search", required_keys=("query",), type_map={"query": "str"}, exact_keys=("query",))
            ]
        )
        r_ok = differ.diff(golden, cand_ok)
        self.assertEqual(r_ok.status, DiffStatus.PASS)
        r_bad = differ.diff(golden, cand_bad)
        self.assertEqual(r_bad.status, DiffStatus.REGRESSION)
        self.assertEqual(len(r_bad.schema_violations), 2)

    def test_missing_steps_reduce_similarity_to_regression(self) -> None:
        golden = [
            TrajectoryStep("1", "a", {}),
            TrajectoryStep("2", "b", {}),
            TrajectoryStep("3", "c", {}),
            TrajectoryStep("4", "d", {}),
        ]
        candidate = [TrajectoryStep("1", "a", {})]
        report = GoldenTrajectoryDiffer(min_similarity=0.75).diff(golden, candidate)
        self.assertEqual(report.status, DiffStatus.REGRESSION)
        self.assertEqual(report.edit_distance, 3)
        self.assertEqual(report.normalized_similarity, 0.25)

    def test_order_invariant_and_validation_errors(self) -> None:
        differ = GoldenTrajectoryDiffer(order_invariants=[OrderInvariant("validate", "deploy")])
        g = [TrajectoryStep("1", "validate", {}), TrajectoryStep("2", "deploy", {})]
        c = [TrajectoryStep("1", "deploy", {}), TrajectoryStep("2", "validate", {})]
        rep = differ.diff(g, c)
        self.assertEqual(rep.status, DiffStatus.REGRESSION)
        with self.assertRaises(ValueError):
            TrajectoryStep("", "tool")
        with self.assertRaises(ValueError):
            GoldenTrajectoryDiffer(min_similarity=1.5)

    def test_cli_main_pass_and_break_order(self) -> None:
        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = main([])
        self.assertEqual(rc, 0)
        self.assertEqual(json.loads(buf.getvalue())["status"], "pass")

        buf2 = io.StringIO()
        with redirect_stdout(buf2):
            rc2 = main(["--break-order"])
        self.assertEqual(rc2, 1)
        self.assertEqual(json.loads(buf2.getvalue())["status"], "regression")
