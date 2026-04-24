"""N-gram overlap detection against benchmark datasets.

Detects potential contamination by computing n-gram overlap between
generated examples and reference benchmark datasets. Uses synthetic
reference sets for MMLU, HumanEval, GSM8K, and HellaSwag to demonstrate
the detection methodology.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Optional


def _tokenize(text: str) -> list[str]:
    """Tokenize text into lowercase word tokens.

    Args:
        text: Input text string.

    Returns:
        List of lowercase word tokens.
    """
    return re.findall(r"[a-z0-9]+", text.lower())


def compute_ngrams(tokens: list[str], n: int = 8) -> set[tuple[str, ...]]:
    """Compute n-gram set from a token list.

    Args:
        tokens: List of word tokens.
        n: N-gram size.

    Returns:
        Set of n-gram tuples.
    """
    if len(tokens) < n:
        return {tuple(tokens)} if tokens else set()
    return {tuple(tokens[i : i + n]) for i in range(len(tokens) - n + 1)}


# Synthetic reference benchmarks for demonstration
# In production, these would be loaded from actual benchmark datasets
SYNTHETIC_BENCHMARKS: dict[str, list[str]] = {
    "mmlu": [
        "The process by which plants convert sunlight into chemical energy is called photosynthesis",
        "In classical mechanics the force acting on an object equals mass times acceleration",
        "The fundamental theorem of calculus connects differentiation and integration",
        "DNA replication is semiconservative meaning each new molecule has one old strand",
        "The law of supply and demand determines the equilibrium price in a market",
        "Mitochondria are the powerhouses of the cell responsible for ATP production",
        "The Pythagorean theorem states that in a right triangle the square of the hypotenuse",
        "Natural selection is the process by which organisms with favorable traits survive",
    ],
    "humaneval": [
        "def two_sum(nums, target): return the indices of two numbers that add up to target",
        "def is_palindrome(s): return True if the string reads the same forwards and backwards",
        "def fibonacci(n): return the nth number in the fibonacci sequence",
        "def binary_search(arr, target): return the index of target in sorted array",
        "def merge_sort(arr): sort the array using the merge sort algorithm",
        "def reverse_linked_list(head): reverse a singly linked list in place",
        "def valid_parentheses(s): check if the string has valid matching parentheses",
        "def max_subarray(nums): find the contiguous subarray with the largest sum",
    ],
    "gsm8k": [
        "Janet has 3 apples and buys 5 more from the store how many apples does she have",
        "A train travels at 60 miles per hour for 3 hours how far does it travel",
        "If a shirt costs 25 dollars and is on sale for 20 percent off what is the price",
        "Tom has twice as many marbles as Jerry and Jerry has 15 marbles how many does Tom have",
        "A rectangle has a length of 8 cm and width of 5 cm what is its area",
        "Sarah reads 30 pages per hour and the book has 240 pages how long to finish",
    ],
    "hellaswag": [
        "The person picks up the ball and throws it towards the basket then",
        "After mixing all the ingredients together the chef places the dish in the oven",
        "The student opens the textbook to chapter five and begins reading about",
        "Walking through the park on a sunny day the dog starts to chase after",
        "The mechanic lifts the hood of the car and inspects the engine looking for",
        "During the concert the lead singer steps up to the microphone and begins",
    ],
}


@dataclass
class ContaminationResult:
    """Result of contamination check for a single example.

    Attributes:
        text: The checked text.
        is_contaminated: Whether contamination was detected.
        max_overlap_ratio: Highest overlap ratio found.
        flagged_benchmarks: List of benchmarks with overlap above threshold.
        overlap_details: Per-benchmark overlap ratios.
    """

    text: str
    is_contaminated: bool = False
    max_overlap_ratio: float = 0.0
    flagged_benchmarks: list[str] = field(default_factory=list)
    overlap_details: dict[str, float] = field(default_factory=dict)

    def to_dict(self) -> dict:
        """Convert to dictionary."""
        return {
            "is_contaminated": self.is_contaminated,
            "max_overlap_ratio": round(self.max_overlap_ratio, 4),
            "flagged_benchmarks": self.flagged_benchmarks,
            "overlap_details": {k: round(v, 4) for k, v in self.overlap_details.items()},
        }


def compute_overlap_ratio(
    ngrams_a: set[tuple[str, ...]],
    ngrams_b: set[tuple[str, ...]],
) -> float:
    """Compute the fraction of n-grams in A that also appear in B.

    Args:
        ngrams_a: N-gram set from the candidate text.
        ngrams_b: N-gram set from the reference benchmark.

    Returns:
        Overlap ratio in [0, 1].
    """
    if not ngrams_a:
        return 0.0
    overlap = ngrams_a & ngrams_b
    return len(overlap) / len(ngrams_a)


@dataclass
class ContaminationDetector:
    """Detects n-gram overlap between generated data and benchmarks.

    Attributes:
        ngram_size: Size of n-grams to compute.
        max_overlap_ratio: Maximum allowed overlap before flagging.
        benchmarks: Dict mapping benchmark name to list of reference texts.
        _benchmark_ngrams: Precomputed n-gram sets for each benchmark.
    """

    ngram_size: int = 8
    max_overlap_ratio: float = 0.4
    benchmarks: dict[str, list[str]] = field(default_factory=lambda: dict(SYNTHETIC_BENCHMARKS))
    _benchmark_ngrams: dict[str, set[tuple[str, ...]]] = field(default_factory=dict, repr=False)

    def __post_init__(self) -> None:
        """Precompute n-gram sets for all benchmark texts."""
        self._precompute_benchmark_ngrams()

    def _precompute_benchmark_ngrams(self) -> None:
        """Build combined n-gram sets for each benchmark."""
        for name, texts in self.benchmarks.items():
            combined: set[tuple[str, ...]] = set()
            for text in texts:
                tokens = _tokenize(text)
                combined.update(compute_ngrams(tokens, self.ngram_size))
            self._benchmark_ngrams[name] = combined

    def check_one(self, text: str) -> ContaminationResult:
        """Check a single text for contamination against all benchmarks.

        Args:
            text: Text to check.

        Returns:
            ContaminationResult with overlap details.
        """
        tokens = _tokenize(text)
        text_ngrams = compute_ngrams(tokens, self.ngram_size)

        result = ContaminationResult(text=text)
        for name, bench_ngrams in self._benchmark_ngrams.items():
            ratio = compute_overlap_ratio(text_ngrams, bench_ngrams)
            result.overlap_details[name] = ratio

            if ratio > result.max_overlap_ratio:
                result.max_overlap_ratio = ratio

            if ratio > self.max_overlap_ratio:
                result.flagged_benchmarks.append(name)

        result.is_contaminated = len(result.flagged_benchmarks) > 0
        return result

    def check_batch(
        self,
        pairs: list[dict],
        text_key: str = "instruction",
    ) -> tuple[list[dict], list[dict], dict[str, int]]:
        """Check a batch of pairs for contamination.

        Args:
            pairs: List of pair dicts.
            text_key: Key to use for contamination check text.

        Returns:
            Tuple of (clean pairs, contaminated pairs, stats dict).
        """
        clean: list[dict] = []
        contaminated: list[dict] = []
        benchmark_counts: dict[str, int] = {name: 0 for name in self.benchmarks}

        for pair in pairs:
            text = pair.get(text_key, "") + " " + pair.get("response", "")
            result = self.check_one(text)
            pair["contamination"] = result.to_dict()

            if result.is_contaminated:
                contaminated.append(pair)
                for bench in result.flagged_benchmarks:
                    benchmark_counts[bench] += 1
            else:
                clean.append(pair)

        return clean, contaminated, benchmark_counts


if __name__ == "__main__":
    import argparse
    import json
    from pathlib import Path

    parser = argparse.ArgumentParser(description="Check for benchmark contamination")
    parser.add_argument("--input", type=str, required=True)
    parser.add_argument("--output", type=str, default="outputs/clean.jsonl")
    parser.add_argument("--ngram_size", type=int, default=8)
    parser.add_argument("--max_overlap", type=float, default=0.4)
    args = parser.parse_args()

    pairs = []
    with open(args.input, "r") as f:
        for line in f:
            pairs.append(json.loads(line.strip()))

    detector = ContaminationDetector(
        ngram_size=args.ngram_size,
        max_overlap_ratio=args.max_overlap,
    )
    clean, contaminated, stats = detector.check_batch(pairs)

    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    with open(args.output, "w") as f:
        for p in clean:
            f.write(json.dumps(p) + "\n")

    print(f"Clean: {len(clean)}, Contaminated: {len(contaminated)}")
    for bench, count in stats.items():
        if count > 0:
            print(f"  {bench}: {count} flagged")
