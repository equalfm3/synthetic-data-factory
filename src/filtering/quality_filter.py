"""Quality scoring and filtering for instruction-response pairs.

Implements multi-dimensional quality assessment: length compliance,
instruction-response coherence (keyword overlap), complexity scoring,
and format compliance. Pairs are scored on [0, 1] and filtered by
configurable thresholds.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Optional

@dataclass
class QualityScore:
    """Breakdown of quality dimensions for a single example."""

    length_score: float = 0.0
    coherence_score: float = 0.0
    complexity_score: float = 0.0
    format_score: float = 0.0
    overall: float = 0.0

    def to_dict(self) -> dict:
        """Convert to dictionary."""
        return {
            "length_score": round(self.length_score, 4),
            "coherence_score": round(self.coherence_score, 4),
            "complexity_score": round(self.complexity_score, 4),
            "format_score": round(self.format_score, 4),
            "overall": round(self.overall, 4),
        }


@dataclass
class QualityConfig:
    """Configuration for quality filtering thresholds.

    Attributes:
        min_instruction_len: Minimum instruction character length.
        max_instruction_len: Maximum instruction character length.
        min_response_len: Minimum response character length.
        max_response_len: Maximum response character length.
        min_quality_score: Minimum overall score to pass filter.
        coherence_weight: Weight for coherence in overall score.
        complexity_weight: Weight for complexity in overall score.
        format_weight: Weight for format compliance in overall score.
    """

    min_instruction_len: int = 20
    max_instruction_len: int = 1000
    min_response_len: int = 50
    max_response_len: int = 5000
    min_quality_score: float = 0.6
    coherence_weight: float = 0.4
    complexity_weight: float = 0.3
    format_weight: float = 0.3


def _extract_keywords(text: str) -> set[str]:
    """Extract meaningful keywords from text.

    Strips stopwords and short tokens, lowercases everything.

    Args:
        text: Input text string.

    Returns:
        Set of keyword strings.
    """
    stopwords = {
        "the", "a", "an", "is", "are", "was", "were", "be", "been", "being",
        "have", "has", "had", "do", "does", "did", "will", "would", "could",
        "should", "may", "might", "shall", "can", "to", "of", "in", "for",
        "on", "with", "at", "by", "from", "as", "into", "through", "during",
        "and", "but", "or", "nor", "not", "so", "yet", "both", "each", "all",
        "any", "more", "most", "some", "no", "only", "than", "too", "very",
        "just", "also", "this", "that", "it", "its", "you", "we", "they",
        "what", "which", "who", "how", "when", "where", "why",
    }
    words = re.findall(r"[a-z]+", text.lower())
    return {w for w in words if len(w) > 2 and w not in stopwords}


def score_length(
    instruction: str,
    response: str,
    config: QualityConfig,
) -> float:
    """Score length compliance for an instruction-response pair.

    Returns 1.0 if both instruction and response are within configured
    bounds, with smooth degradation outside bounds.

    Args:
        instruction: Instruction text.
        response: Response text.
        config: Quality configuration.

    Returns:
        Length score in [0, 1].
    """
    inst_len = len(instruction)
    resp_len = len(response)

    inst_score = 1.0
    if inst_len < config.min_instruction_len:
        inst_score = max(0.0, inst_len / config.min_instruction_len)
    elif inst_len > config.max_instruction_len:
        inst_score = max(0.0, 1.0 - (inst_len - config.max_instruction_len) / config.max_instruction_len)

    resp_score = 1.0
    if resp_len < config.min_response_len:
        resp_score = max(0.0, resp_len / config.min_response_len)
    elif resp_len > config.max_response_len:
        resp_score = max(0.0, 1.0 - (resp_len - config.max_response_len) / config.max_response_len)

    return (inst_score + resp_score) / 2.0


def score_coherence(instruction: str, response: str) -> float:
    """Score instruction-response coherence via keyword overlap.

    Measures what fraction of instruction keywords appear in the response.
    Higher overlap suggests the response addresses the instruction.

    Args:
        instruction: Instruction text.
        response: Response text.

    Returns:
        Coherence score in [0, 1].
    """
    inst_kw = _extract_keywords(instruction)
    resp_kw = _extract_keywords(response)

    if not inst_kw:
        return 0.5

    overlap = inst_kw & resp_kw
    return len(overlap) / len(inst_kw)


def score_complexity(response: str) -> float:
    """Score response complexity based on structural indicators.

    Looks for: sentence count, vocabulary diversity, presence of
    structured elements (lists, code blocks, paragraphs).

    Args:
        response: Response text.

    Returns:
        Complexity score in [0, 1].
    """
    sentences = re.split(r"[.!?]+", response)
    sentences = [s.strip() for s in sentences if s.strip()]
    num_sentences = len(sentences)

    words = re.findall(r"[a-z]+", response.lower())
    vocab_diversity = len(set(words)) / max(len(words), 1)

    has_list = bool(re.search(r"^\s*[\d\-\*]\s", response, re.MULTILINE))
    has_paragraphs = response.count("\n\n") >= 1
    has_code = "```" in response or "    " in response

    structure_score = sum([has_list, has_paragraphs, has_code]) / 3.0
    sentence_score = min(num_sentences / 10.0, 1.0)

    return (vocab_diversity + sentence_score + structure_score) / 3.0


def score_format(instruction: str, response: str) -> float:
    """Score format compliance.

    Checks that the response is well-formed: not empty, doesn't start
    with the instruction repeated, has proper sentence structure.

    Args:
        instruction: Instruction text.
        response: Response text.

    Returns:
        Format score in [0, 1].
    """
    if not response.strip():
        return 0.0

    score = 1.0

    if response.strip().startswith(instruction.strip()[:50]):
        score -= 0.3

    if not re.search(r"[.!?]", response):
        score -= 0.2

    if response == response.upper() and len(response) > 20:
        score -= 0.2

    return max(0.0, score)


@dataclass
class QualityFilter:
    """Scores and filters instruction-response pairs by quality.

    Attributes:
        config: Quality configuration with thresholds and weights.
    """

    config: QualityConfig = field(default_factory=QualityConfig)

    def score(self, instruction: str, response: str) -> QualityScore:
        """Compute quality score for an instruction-response pair.

        Args:
            instruction: Instruction text.
            response: Response text.

        Returns:
            QualityScore with per-dimension and overall scores.
        """
        length = score_length(instruction, response, self.config)
        coherence = score_coherence(instruction, response)
        complexity = score_complexity(response)
        fmt = score_format(instruction, response)

        overall = (
            self.config.coherence_weight * coherence
            + self.config.complexity_weight * complexity
            + self.config.format_weight * fmt
        )
        overall = overall * length

        return QualityScore(
            length_score=length,
            coherence_score=coherence,
            complexity_score=complexity,
            format_score=fmt,
            overall=overall,
        )

    def filter_batch(
        self,
        pairs: list[dict],
        min_score: Optional[float] = None,
    ) -> tuple[list[dict], list[dict]]:
        """Filter a batch of pairs by quality score.

        Args:
            pairs: List of dicts with 'instruction' and 'response' keys.
            min_score: Override minimum quality score threshold.

        Returns:
            Tuple of (passed, rejected) pair lists. Each pair dict
            is augmented with a 'quality_score' key.
        """
        threshold = min_score if min_score is not None else self.config.min_quality_score
        passed: list[dict] = []
        rejected: list[dict] = []

        for pair in pairs:
            qs = self.score(pair["instruction"], pair["response"])
            pair["quality_score"] = qs.overall
            pair["quality_breakdown"] = qs.to_dict()

            if qs.overall >= threshold:
                passed.append(pair)
            else:
                rejected.append(pair)

        return passed, rejected


if __name__ == "__main__":
    import argparse
    import json
    from pathlib import Path

    parser = argparse.ArgumentParser(description="Quality filter instruction-response pairs")
    parser.add_argument("--input", type=str, required=True)
    parser.add_argument("--output", type=str, default="outputs/filtered.jsonl")
    parser.add_argument("--min_score", type=float, default=0.6)
    args = parser.parse_args()

    pairs = []
    with open(args.input, "r") as f:
        for line in f:
            pairs.append(json.loads(line.strip()))

    qf = QualityFilter(config=QualityConfig(min_quality_score=args.min_score))
    passed, rejected = qf.filter_batch(pairs)

    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    with open(args.output, "w") as f:
        for p in passed:
            f.write(json.dumps(p) + "\n")

    print(f"Passed: {len(passed)}, Rejected: {len(rejected)} -> {args.output}")
