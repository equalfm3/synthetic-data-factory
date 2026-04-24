"""Dataset statistics and quality reporting.

Computes and displays comprehensive statistics about a synthetic dataset:
token count distributions, category distributions, quality score
distributions, and deduplication stats.
"""

from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass, field
from typing import Optional


def _count_tokens(text: str) -> int:
    """Count whitespace-delimited tokens in text.

    Args:
        text: Input text string.

    Returns:
        Number of tokens.
    """
    return len(text.split())


def _percentile(values: list[float], p: float) -> float:
    """Compute the p-th percentile of a list of values.

    Args:
        values: Sorted list of numeric values.
        p: Percentile in [0, 100].

    Returns:
        The p-th percentile value.
    """
    if not values:
        return 0.0
    k = (len(values) - 1) * (p / 100.0)
    f = int(k)
    c = f + 1
    if c >= len(values):
        return values[f]
    d = k - f
    return values[f] + d * (values[c] - values[f])


@dataclass
class Distribution:
    """Summary statistics for a numeric distribution.

    Attributes:
        count: Number of values.
        mean: Arithmetic mean.
        std: Standard deviation.
        min_val: Minimum value.
        p25: 25th percentile.
        p50: Median (50th percentile).
        p75: 75th percentile.
        max_val: Maximum value.
    """

    count: int = 0
    mean: float = 0.0
    std: float = 0.0
    min_val: float = 0.0
    p25: float = 0.0
    p50: float = 0.0
    p75: float = 0.0
    max_val: float = 0.0

    @classmethod
    def from_values(cls, values: list[float]) -> Distribution:
        """Compute distribution statistics from a list of values.

        Args:
            values: List of numeric values.

        Returns:
            Distribution with computed statistics.
        """
        if not values:
            return cls()

        sorted_vals = sorted(values)
        n = len(sorted_vals)
        mean = sum(sorted_vals) / n
        variance = sum((v - mean) ** 2 for v in sorted_vals) / max(n - 1, 1)
        std = variance ** 0.5

        return cls(
            count=n,
            mean=mean,
            std=std,
            min_val=sorted_vals[0],
            p25=_percentile(sorted_vals, 25),
            p50=_percentile(sorted_vals, 50),
            p75=_percentile(sorted_vals, 75),
            max_val=sorted_vals[-1],
        )

    def to_dict(self) -> dict:
        """Convert to dictionary with rounded values."""
        return {
            "count": self.count,
            "mean": round(self.mean, 2),
            "std": round(self.std, 2),
            "min": round(self.min_val, 2),
            "p25": round(self.p25, 2),
            "p50": round(self.p50, 2),
            "p75": round(self.p75, 2),
            "max": round(self.max_val, 2),
        }


@dataclass
class StatsReport:
    """Comprehensive dataset statistics report.

    Attributes:
        total_examples: Total number of examples.
        instruction_tokens: Token count distribution for instructions.
        response_tokens: Token count distribution for responses.
        category_counts: Count per category.
        difficulty_counts: Count per difficulty level.
        quality_scores: Quality score distribution.
        type_counts: Count per instruction type.
    """

    total_examples: int = 0
    instruction_tokens: Distribution = field(default_factory=Distribution)
    response_tokens: Distribution = field(default_factory=Distribution)
    category_counts: dict[str, int] = field(default_factory=dict)
    difficulty_counts: dict[str, int] = field(default_factory=dict)
    quality_scores: Distribution = field(default_factory=Distribution)
    type_counts: dict[str, int] = field(default_factory=dict)

    def to_dict(self) -> dict:
        """Convert to dictionary."""
        return {
            "total_examples": self.total_examples,
            "instruction_tokens": self.instruction_tokens.to_dict(),
            "response_tokens": self.response_tokens.to_dict(),
            "category_counts": self.category_counts,
            "difficulty_counts": self.difficulty_counts,
            "quality_scores": self.quality_scores.to_dict(),
            "type_counts": self.type_counts,
        }


@dataclass
class DatasetStats:
    """Computes and formats dataset statistics.

    Attributes:
        records: List of record dicts to analyze.
    """

    records: list[dict] = field(default_factory=list)

    def compute(self) -> StatsReport:
        """Compute comprehensive statistics for the dataset.

        Returns:
            StatsReport with all computed statistics.
        """
        inst_tokens: list[float] = []
        resp_tokens: list[float] = []
        quality_vals: list[float] = []
        categories: Counter[str] = Counter()
        difficulties: Counter[str] = Counter()
        types: Counter[str] = Counter()

        for record in self.records:
            instruction = record.get("instruction", "")
            response = record.get("response", "")

            inst_tokens.append(float(_count_tokens(instruction)))
            resp_tokens.append(float(_count_tokens(response)))

            if "quality_score" in record:
                quality_vals.append(float(record["quality_score"]))

            categories[record.get("category", "unknown")] += 1
            difficulties[record.get("difficulty", "unknown")] += 1
            types[record.get("instruction_type", "unknown")] += 1

        return StatsReport(
            total_examples=len(self.records),
            instruction_tokens=Distribution.from_values(inst_tokens),
            response_tokens=Distribution.from_values(resp_tokens),
            category_counts=dict(categories.most_common()),
            difficulty_counts=dict(difficulties.most_common()),
            quality_scores=Distribution.from_values(quality_vals),
            type_counts=dict(types.most_common()),
        )

    def print_report(self, report: Optional[StatsReport] = None) -> str:
        """Format and print a human-readable statistics report.

        Args:
            report: Pre-computed report (computes if None).

        Returns:
            Formatted report string.
        """
        if report is None:
            report = self.compute()

        lines = [
            "=" * 60,
            "  SYNTHETIC DATASET STATISTICS REPORT",
            "=" * 60,
            "",
            f"  Total examples: {report.total_examples}",
            "",
            "  Instruction Token Distribution:",
            f"    Mean: {report.instruction_tokens.mean:.1f}  "
            f"Std: {report.instruction_tokens.std:.1f}",
            f"    Min: {report.instruction_tokens.min_val:.0f}  "
            f"P25: {report.instruction_tokens.p25:.0f}  "
            f"P50: {report.instruction_tokens.p50:.0f}  "
            f"P75: {report.instruction_tokens.p75:.0f}  "
            f"Max: {report.instruction_tokens.max_val:.0f}",
            "",
            "  Response Token Distribution:",
            f"    Mean: {report.response_tokens.mean:.1f}  "
            f"Std: {report.response_tokens.std:.1f}",
            f"    Min: {report.response_tokens.min_val:.0f}  "
            f"P25: {report.response_tokens.p25:.0f}  "
            f"P50: {report.response_tokens.p50:.0f}  "
            f"P75: {report.response_tokens.p75:.0f}  "
            f"Max: {report.response_tokens.max_val:.0f}",
            "",
            "  Category Distribution:",
        ]

        for cat, count in sorted(report.category_counts.items()):
            pct = 100.0 * count / max(report.total_examples, 1)
            bar = "█" * int(pct / 2)
            lines.append(f"    {cat:>12s}: {count:5d} ({pct:5.1f}%) {bar}")

        lines.append("")
        lines.append("  Difficulty Distribution:")
        for diff, count in sorted(report.difficulty_counts.items()):
            pct = 100.0 * count / max(report.total_examples, 1)
            lines.append(f"    {diff:>14s}: {count:5d} ({pct:5.1f}%)")

        if report.quality_scores.count > 0:
            lines.extend([
                "",
                "  Quality Score Distribution:",
                f"    Mean: {report.quality_scores.mean:.3f}  "
                f"Std: {report.quality_scores.std:.3f}",
                f"    Min: {report.quality_scores.min_val:.3f}  "
                f"P50: {report.quality_scores.p50:.3f}  "
                f"Max: {report.quality_scores.max_val:.3f}",
            ])

        lines.extend([
            "",
            "  Instruction Type Distribution:",
        ])
        for itype, count in sorted(report.type_counts.items()):
            pct = 100.0 * count / max(report.total_examples, 1)
            lines.append(f"    {itype:>12s}: {count:5d} ({pct:5.1f}%)")

        lines.extend(["", "=" * 60])

        output = "\n".join(lines)
        print(output)
        return output


if __name__ == "__main__":
    import argparse
    import json

    parser = argparse.ArgumentParser(description="Compute dataset statistics")
    parser.add_argument("--input", type=str, required=True)
    args = parser.parse_args()

    records = []
    with open(args.input, "r") as f:
        for line in f:
            records.append(json.loads(line.strip()))

    stats = DatasetStats(records=records)
    stats.print_report()
