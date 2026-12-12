"""Golden Trajectory Regression Diff: DAG-aware edit distance and schema diff for agent trajectories."""
from .core import (
    ArgSchemaRule,
    DiffStatus,
    GoldenTrajectoryDiffer,
    OrderInvariant,
    StepDiff,
    TrajectoryDiffReport,
    TrajectoryStep,
)

__version__ = "0.1.0"
__all__ = [
    "ArgSchemaRule",
    "DiffStatus",
    "GoldenTrajectoryDiffer",
    "OrderInvariant",
    "StepDiff",
    "TrajectoryDiffReport",
    "TrajectoryStep",
]
