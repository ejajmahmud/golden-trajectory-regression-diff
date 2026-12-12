"""Core trajectory edit distance, DAG order invariant checking, and argument schema equivalence."""
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple


class DiffStatus(str, Enum):
    PASS = "pass"
    WARN = "warn"
    REGRESSION = "regression"


@dataclass(frozen=True)
class TrajectoryStep:
    """Single tool-call step in an agent execution trajectory."""

    step_id: str
    tool_name: str
    arguments: Dict[str, Any] = field(default_factory=dict)
    depends_on: Tuple[str, ...] = ()
    status: str = "ok"

    def __post_init__(self) -> None:
        if not self.step_id.strip() or not self.tool_name.strip():
            raise ValueError("step_id and tool_name must be non-empty")


@dataclass(frozen=True)
class ArgSchemaRule:
    """Expected argument schema and key equivalence rule for a specific tool."""

    tool_name: str
    required_keys: Tuple[str, ...] = ()
    type_map: Dict[str, str] = field(default_factory=dict)
    exact_keys: Tuple[str, ...] = ()
    ignored_keys: Tuple[str, ...] = ("timestamp", "request_id", "trace_id")


@dataclass(frozen=True)
class OrderInvariant:
    """Temporal ordering invariant asserting before_tool precedes after_tool."""

    before_tool: str
    after_tool: str
    mandatory: bool = True


@dataclass(frozen=True)
class StepDiff:
    """Aligned operation between a golden step and candidate step."""

    golden_index: Optional[int]
    candidate_index: Optional[int]
    op: str
    golden_tool: Optional[str]
    candidate_tool: Optional[str]
    arg_differences: List[str] = field(default_factory=list)


@dataclass(frozen=True)
class TrajectoryDiffReport:
    """Complete regression diff report gating prompt or model changes."""

    status: DiffStatus
    edit_distance: int
    normalized_similarity: float
    dag_order_valid: bool
    invariant_violations: List[str] = field(default_factory=list)
    schema_violations: List[str] = field(default_factory=list)
    step_diffs: List[StepDiff] = field(default_factory=list)


def _py_type_name(val: Any) -> str:
    if val is None:
        return "null"
    if isinstance(val, bool):
        return "bool"
    if isinstance(val, int):
        return "int"
    if isinstance(val, float):
        return "float"
    if isinstance(val, str):
        return "str"
    if isinstance(val, list):
        return "list"
    if isinstance(val, dict):
        return "dict"
    return type(val).__name__


class GoldenTrajectoryDiffer:
    """Compares candidate agent trajectories against golden DAG baselines."""

    def __init__(
        self,
        schema_rules: Optional[Sequence[ArgSchemaRule]] = None,
        order_invariants: Optional[Sequence[OrderInvariant]] = None,
        min_similarity: float = 0.75,
        default_ignored_keys: Tuple[str, ...] = ("timestamp", "request_id", "trace_id"),
    ) -> None:
        if not (0.0 <= min_similarity <= 1.0):
            raise ValueError("min_similarity must be in [0.0, 1.0]")
        self.schema_rules: Dict[str, ArgSchemaRule] = {r.tool_name: r for r in (schema_rules or [])}
        self.order_invariants: List[OrderInvariant] = list(order_invariants or [])
        self.min_similarity = min_similarity
        self.default_ignored_keys = default_ignored_keys

    def _compare_args(
        self,
        tool_name: str,
        golden_args: Dict[str, Any],
        cand_args: Dict[str, Any],
    ) -> Tuple[List[str], List[str]]:
        """Returns (arg_differences, schema_violations)."""
        rule = self.schema_rules.get(tool_name)
        ignored = set(rule.ignored_keys if rule else self.default_ignored_keys)
        diffs: List[str] = []
        schema_errs: List[str] = []

        g_keys = {k for k in golden_args if k not in ignored}
        c_keys = {k for k in cand_args if k not in ignored}

        for k in sorted(g_keys - c_keys):
            diffs.append(f"missing_key:{k}")
        for k in sorted(c_keys - g_keys):
            diffs.append(f"extra_key:{k}")

        if rule:
            for req in rule.required_keys:
                if req not in cand_args:
                    schema_errs.append(f"{tool_name}: missing required arg '{req}'")
            for k, expected_t in rule.type_map.items():
                if k in cand_args:
                    actual_t = _py_type_name(cand_args[k])
                    if expected_t == "number" and actual_t in ("int", "float"):
                        continue
                    if actual_t != expected_t:
                        schema_errs.append(f"{tool_name}.{k}: expected {expected_t}, got {actual_t}")
            for ex in rule.exact_keys:
                if golden_args.get(ex) != cand_args.get(ex):
                    diffs.append(f"exact_mismatch:{ex}")
                    schema_errs.append(f"{tool_name}.{ex}: expected {golden_args.get(ex)!r}, got {cand_args.get(ex)!r}")
        else:
            for k in sorted(g_keys & c_keys):
                if _py_type_name(golden_args[k]) != _py_type_name(cand_args[k]):
                    diffs.append(f"type_mismatch:{k}")
                elif golden_args[k] != cand_args[k]:
                    diffs.append(f"value_mismatch:{k}")
        return diffs, schema_errs

    def _compute_alignment(
        self,
        golden: Sequence[TrajectoryStep],
        candidate: Sequence[TrajectoryStep],
    ) -> Tuple[int, List[StepDiff], List[str]]:
        n, m = len(golden), len(candidate)
        dp: List[List[int]] = [[0] * (m + 1) for _ in range(n + 1)]
        for i in range(n + 1):
            dp[i][0] = i
        for j in range(m + 1):
            dp[0][j] = j

        for i in range(1, n + 1):
            for j in range(1, m + 1):
                cost = 0 if golden[i - 1].tool_name == candidate[j - 1].tool_name else 1
                dp[i][j] = min(
                    dp[i - 1][j] + 1,
                    dp[i][j - 1] + 1,
                    dp[i - 1][j - 1] + cost,
                )

        # Backtrace alignment
        aligned: List[StepDiff] = []
        schema_errs: List[str] = []
        i, j = n, m
        while i > 0 or j > 0:
            if i > 0 and j > 0:
                cost = 0 if golden[i - 1].tool_name == candidate[j - 1].tool_name else 1
                if dp[i][j] == dp[i - 1][j - 1] + cost:
                    g_step, c_step = golden[i - 1], candidate[j - 1]
                    if cost == 0:
                        diffs, s_errs = self._compare_args(g_step.tool_name, g_step.arguments, c_step.arguments)
                        schema_errs.extend(s_errs)
                        op = "arg_mismatch" if diffs else "match"
                        aligned.append(StepDiff(i - 1, j - 1, op, g_step.tool_name, c_step.tool_name, diffs))
                    else:
                        aligned.append(StepDiff(i - 1, j - 1, "substitute", g_step.tool_name, c_step.tool_name))
                    i -= 1
                    j -= 1
                    continue
            if i > 0 and dp[i][j] == dp[i - 1][j] + 1:
                aligned.append(StepDiff(i - 1, None, "delete", golden[i - 1].tool_name, None))
                i -= 1
            else:
                aligned.append(StepDiff(None, j - 1, "insert", None, candidate[j - 1].tool_name))
                j -= 1
        aligned.reverse()

        # Also validate schema rules on any candidate steps matched via insert or out-of-order
        checked_cand: Set[int] = {d.candidate_index for d in aligned if d.op in ("match", "arg_mismatch") and d.candidate_index is not None}
        for idx, c_step in enumerate(candidate):
            if idx not in checked_cand and c_step.tool_name in self.schema_rules:
                _, s_errs = self._compare_args(c_step.tool_name, {}, c_step.arguments)
                schema_errs.extend(s_errs)

        return dp[n][m], aligned, schema_errs

    def _check_dag_and_invariants(
        self,
        golden: Sequence[TrajectoryStep],
        candidate: Sequence[TrajectoryStep],
    ) -> Tuple[bool, List[str]]:
        violations: List[str] = []
        cand_positions: Dict[str, List[int]] = {}
        for idx, step in enumerate(candidate):
            cand_positions.setdefault(step.tool_name, []).append(idx)

        # Check explicit golden DAG depends_on constraints (mapped by tool_name occurrence)
        golden_by_id = {s.step_id: s for s in golden}
        for g_step in golden:
            if not g_step.depends_on:
                continue
            after_pos = cand_positions.get(g_step.tool_name, [])
            if not after_pos:
                continue
            for dep_id in g_step.depends_on:
                dep_step = golden_by_id.get(dep_id)
                if dep_step is None:
                    continue
                before_pos = cand_positions.get(dep_step.tool_name, [])
                if not before_pos:
                    violations.append(f"Missing prerequisite tool '{dep_step.tool_name}' required before '{g_step.tool_name}'")
                elif min(before_pos) > max(after_pos):
                    violations.append(f"DAG order violated: '{dep_step.tool_name}' ran after '{g_step.tool_name}'")

        for inv in self.order_invariants:
            b_pos = cand_positions.get(inv.before_tool, [])
            a_pos = cand_positions.get(inv.after_tool, [])
            if inv.mandatory and (not b_pos or not a_pos):
                violations.append(f"OrderInvariant missing required tool pair ({inv.before_tool} -> {inv.after_tool})")
            elif b_pos and a_pos and min(b_pos) > min(a_pos):
                violations.append(f"OrderInvariant violated: '{inv.after_tool}' preceded '{inv.before_tool}'")

        return len(violations) == 0, violations

    def diff(
        self,
        golden: Sequence[TrajectoryStep],
        candidate: Sequence[TrajectoryStep],
    ) -> TrajectoryDiffReport:
        """Compares a candidate trajectory against a golden baseline."""
        edit_dist, step_diffs, schema_errs = self._compute_alignment(golden, candidate)
        dag_valid, inv_violations = self._check_dag_and_invariants(golden, candidate)
        max_len = max(len(golden), len(candidate), 1)
        similarity = round(max(0.0, 1.0 - (edit_dist / float(max_len))), 4)

        # If steps were only reordered validly within the golden DAG, adjust edit penalty check
        same_multiset = sorted(s.tool_name for s in golden) == sorted(s.tool_name for s in candidate)
        if same_multiset and dag_valid:
            effective_similarity = 1.0
        else:
            effective_similarity = similarity

        if not dag_valid or schema_errs or effective_similarity < self.min_similarity:
            status = DiffStatus.REGRESSION
        elif any(d.op != "match" for d in step_diffs) and not (same_multiset and dag_valid):
            status = DiffStatus.WARN
        else:
            status = DiffStatus.PASS

        return TrajectoryDiffReport(
            status=status,
            edit_distance=edit_dist,
            normalized_similarity=effective_similarity,
            dag_order_valid=dag_valid,
            invariant_violations=inv_violations,
            schema_violations=schema_errs,
            step_diffs=step_diffs,
        )
