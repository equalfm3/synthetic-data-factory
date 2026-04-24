"""Category balancing for instruction-response datasets.

Adjusts category distribution to match a target by upsampling
underrepresented categories and downsampling overrepresented ones.
"""

from __future__ import annotations

import random
from collections import Counter
from dataclasses import dataclass, field
from typing import Optional


@dataclass
class BalanceReport:
    """Report on category distribution before and after balancing.

    Attributes:
        original_counts: Category counts before balancing.
        target_counts: Target category counts.
        final_counts: Category counts after balancing.
        upsampled: Categories that were upsampled.
        downsampled: Categories that were downsampled.
    """

    original_counts: dict[str, int] = field(default_factory=dict)
    target_counts: dict[str, int] = field(default_factory=dict)
    final_counts: dict[str, int] = field(default_factory=dict)
    upsampled: list[str] = field(default_factory=list)
    downsampled: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        """Convert to dictionary."""
        return {
            "original_counts": self.original_counts,
            "target_counts": self.target_counts,
            "final_counts": self.final_counts,
            "upsampled": self.upsampled,
            "downsampled": self.downsampled,
        }


@dataclass
class CategoryBalancer:
    """Balances category distribution in a dataset.

    Attributes:
        target_distribution: Dict mapping category -> target proportion.
        category_key: Key in pair dicts that holds the category label.
        rng: Random number generator for reproducibility.
    """

    target_distribution: dict[str, float] = field(default_factory=dict)
    category_key: str = "category"
    rng: random.Random = field(default_factory=lambda: random.Random(42))

    def _compute_target_counts(
        self,
        total: int,
    ) -> dict[str, int]:
        """Compute target count per category from proportions.

        Args:
            total: Total number of examples desired.

        Returns:
            Dict mapping category -> target count.
        """
        target_counts: dict[str, int] = {}
        remaining = total

        categories = sorted(self.target_distribution.keys())
        for i, cat in enumerate(categories):
            if i == len(categories) - 1:
                target_counts[cat] = remaining
            else:
                count = round(total * self.target_distribution[cat])
                target_counts[cat] = count
                remaining -= count

        return target_counts

    def balance(
        self,
        pairs: list[dict],
        target_total: Optional[int] = None,
    ) -> tuple[list[dict], BalanceReport]:
        """Balance category distribution in a dataset.

        Upsamples underrepresented categories by duplicating random
        examples, and downsamples overrepresented categories by
        random removal.

        Args:
            pairs: List of pair dicts with a category key.
            target_total: Desired total size (defaults to current size).

        Returns:
            Tuple of (balanced pairs, balance report).
        """
        if target_total is None:
            target_total = len(pairs)

        by_category: dict[str, list[dict]] = {}
        for pair in pairs:
            cat = pair.get(self.category_key, "unknown")
            by_category.setdefault(cat, []).append(pair)

        original_counts = {cat: len(items) for cat, items in by_category.items()}
        target_counts = self._compute_target_counts(target_total)

        report = BalanceReport(
            original_counts=original_counts,
            target_counts=target_counts,
        )

        balanced: list[dict] = []
        for cat, target_count in target_counts.items():
            available = by_category.get(cat, [])
            current_count = len(available)

            if current_count == 0:
                continue

            if current_count < target_count:
                report.upsampled.append(cat)
                selected = list(available)
                deficit = target_count - current_count
                extras = [
                    self.rng.choice(available) for _ in range(deficit)
                ]
                selected.extend(extras)
                balanced.extend(selected)
            elif current_count > target_count:
                report.downsampled.append(cat)
                selected = self.rng.sample(available, target_count)
                balanced.extend(selected)
            else:
                balanced.extend(available)

        for cat, items in by_category.items():
            if cat not in target_counts:
                balanced.extend(items)

        self.rng.shuffle(balanced)

        report.final_counts = dict(Counter(
            p.get(self.category_key, "unknown") for p in balanced
        ))

        return balanced, report


if __name__ == "__main__":
    import argparse
    import json
    from pathlib import Path

    parser = argparse.ArgumentParser(description="Balance category distribution")
    parser.add_argument("--input", type=str, required=True)
    parser.add_argument("--output", type=str, default="outputs/balanced.jsonl")
    parser.add_argument("--target_total", type=int, default=None)
    args = parser.parse_args()

    pairs = []
    with open(args.input, "r") as f:
        for line in f:
            pairs.append(json.loads(line.strip()))

    target_dist = {
        "math": 0.20,
        "science": 0.20,
        "coding": 0.25,
        "writing": 0.15,
        "reasoning": 0.20,
    }

    balancer = CategoryBalancer(target_distribution=target_dist)
    balanced, report = balancer.balance(pairs, target_total=args.target_total)

    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    with open(args.output, "w") as f:
        for p in balanced:
            f.write(json.dumps(p) + "\n")

    print(f"Balanced: {len(balanced)} examples")
    print(f"  Upsampled: {report.upsampled}")
    print(f"  Downsampled: {report.downsampled}")
