"""MinHash LSH deduplication for text data.

Implements locality-sensitive hashing using MinHash signatures to
efficiently find near-duplicate text pairs. Uses banding technique
to tune the precision-recall tradeoff.

Key concepts:
- MinHash: compact signature that estimates Jaccard similarity
- LSH banding: hash bands of the signature to find candidate pairs
- Jaccard similarity: |A ∩ B| / |A ∪ B| for sets A, B
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass, field
from typing import Optional


def _tokenize(text: str) -> list[str]:
    """Tokenize text into word-level tokens.

    Args:
        text: Input text string.

    Returns:
        List of lowercase word tokens.
    """
    return re.findall(r"[a-z0-9]+", text.lower())


def _shingle(tokens: list[str], k: int = 3) -> set[str]:
    """Create character-level k-shingles from token list.

    Args:
        tokens: List of word tokens.
        k: Shingle size (number of consecutive tokens).

    Returns:
        Set of shingle strings.
    """
    text = " ".join(tokens)
    if len(text) < k:
        return {text}
    return {text[i : i + k] for i in range(len(text) - k + 1)}


def _hash_func(seed: int, value: str) -> int:
    """Deterministic hash function for MinHash.

    Args:
        seed: Hash function index/seed.
        value: String value to hash.

    Returns:
        Integer hash value.
    """
    h = hashlib.md5(f"{seed}:{value}".encode()).hexdigest()
    return int(h[:16], 16)


@dataclass
class MinHashSignature:
    """MinHash signature for a text document.

    Attributes:
        values: The signature vector (list of minimum hash values).
        num_perm: Number of hash permutations used.
    """

    values: list[int] = field(default_factory=list)
    num_perm: int = 128


def compute_minhash(text: str, num_perm: int = 128) -> MinHashSignature:
    """Compute MinHash signature for a text string.

    Creates k-shingles from the text, then computes the minimum hash
    value across all shingles for each of num_perm hash functions.

    Args:
        text: Input text to hash.
        num_perm: Number of hash permutations (signature length).

    Returns:
        MinHashSignature with the computed values.
    """
    tokens = _tokenize(text)
    shingles = _shingle(tokens)

    if not shingles:
        return MinHashSignature(values=[0] * num_perm, num_perm=num_perm)

    signature = []
    for i in range(num_perm):
        min_hash = min(_hash_func(i, s) for s in shingles)
        signature.append(min_hash)

    return MinHashSignature(values=signature, num_perm=num_perm)


def estimate_jaccard(sig_a: MinHashSignature, sig_b: MinHashSignature) -> float:
    """Estimate Jaccard similarity from two MinHash signatures.

    The probability that two MinHash values agree equals the Jaccard
    similarity of the underlying sets.

    Args:
        sig_a: First MinHash signature.
        sig_b: Second MinHash signature.

    Returns:
        Estimated Jaccard similarity in [0, 1].
    """
    if len(sig_a.values) != len(sig_b.values):
        raise ValueError("Signatures must have the same length")

    agreements = sum(a == b for a, b in zip(sig_a.values, sig_b.values))
    return agreements / len(sig_a.values)


@dataclass
class LSHIndex:
    """Locality-Sensitive Hashing index for candidate retrieval.

    Uses the banding technique: split each signature into bands of
    rows, and hash each band. Two documents are candidates if they
    share at least one band hash.

    Attributes:
        num_bands: Number of bands to split the signature into.
        band_size: Number of rows per band.
        buckets: Mapping from (band_id, band_hash) to set of doc indices.
    """

    num_bands: int = 16
    band_size: int = 8
    buckets: dict[tuple[int, int], set[int]] = field(default_factory=dict)

    def insert(self, idx: int, signature: MinHashSignature) -> None:
        """Insert a document signature into the LSH index.

        Args:
            idx: Document index/identifier.
            signature: MinHash signature for the document.
        """
        for band_id in range(self.num_bands):
            start = band_id * self.band_size
            end = start + self.band_size
            band = tuple(signature.values[start:end])
            band_hash = hash(band)
            key = (band_id, band_hash)

            if key not in self.buckets:
                self.buckets[key] = set()
            self.buckets[key].add(idx)

    def query(self, signature: MinHashSignature) -> set[int]:
        """Find candidate duplicates for a query signature.

        Args:
            signature: MinHash signature to query.

        Returns:
            Set of candidate document indices.
        """
        candidates: set[int] = set()
        for band_id in range(self.num_bands):
            start = band_id * self.band_size
            end = start + self.band_size
            band = tuple(signature.values[start:end])
            band_hash = hash(band)
            key = (band_id, band_hash)

            if key in self.buckets:
                candidates.update(self.buckets[key])

        return candidates


@dataclass
class Deduplicator:
    """MinHash LSH deduplication pipeline.

    Attributes:
        num_perm: Number of MinHash permutations.
        threshold: Jaccard similarity threshold for duplicate detection.
        num_bands: Number of LSH bands.
        band_size: Rows per LSH band.
    """

    num_perm: int = 128
    threshold: float = 0.5
    num_bands: int = 16
    band_size: int = 8

    def deduplicate(
        self,
        texts: list[str],
        quality_scores: Optional[list[float]] = None,
    ) -> tuple[list[int], list[int]]:
        """Deduplicate a list of texts using MinHash LSH.

        When duplicates are found, keeps the version with the highest
        quality score (or the first occurrence if scores are not provided).

        Args:
            texts: List of text strings to deduplicate.
            quality_scores: Optional quality scores for tie-breaking.

        Returns:
            Tuple of (kept_indices, removed_indices).
        """
        if quality_scores is None:
            quality_scores = [0.0] * len(texts)

        signatures = [compute_minhash(t, self.num_perm) for t in texts]
        lsh = LSHIndex(num_bands=self.num_bands, band_size=self.band_size)

        removed: set[int] = set()

        for i, sig in enumerate(signatures):
            if i in removed:
                continue

            candidates = lsh.query(sig)
            for j in candidates:
                if j == i or j in removed:
                    continue

                sim = estimate_jaccard(signatures[i], signatures[j])
                if sim >= self.threshold:
                    if quality_scores[i] >= quality_scores[j]:
                        removed.add(j)
                    else:
                        removed.add(i)
                        break

            lsh.insert(i, sig)

        kept = [i for i in range(len(texts)) if i not in removed]
        return kept, sorted(removed)

    def deduplicate_pairs(
        self,
        pairs: list[dict],
    ) -> tuple[list[dict], int]:
        """Deduplicate instruction-response pairs by instruction text.

        Args:
            pairs: List of pair dicts with 'instruction' and optionally
                'quality_score' keys.

        Returns:
            Tuple of (deduplicated pairs, number removed).
        """
        texts = [p["instruction"] + " " + p.get("response", "") for p in pairs]
        scores = [p.get("quality_score", 0.0) for p in pairs]

        kept, removed = self.deduplicate(texts, quality_scores=scores)
        return [pairs[i] for i in kept], len(removed)


if __name__ == "__main__":
    import argparse
    import json
    from pathlib import Path

    parser = argparse.ArgumentParser(description="Deduplicate instruction-response pairs")
    parser.add_argument("--input", type=str, required=True)
    parser.add_argument("--output", type=str, default="outputs/deduped.jsonl")
    parser.add_argument("--threshold", type=float, default=0.5)
    args = parser.parse_args()

    pairs = []
    with open(args.input, "r") as f:
        for line in f:
            pairs.append(json.loads(line.strip()))

    dedup = Deduplicator(threshold=args.threshold)
    kept, num_removed = dedup.deduplicate_pairs(pairs)

    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    with open(args.output, "w") as f:
        for p in kept:
            f.write(json.dumps(p) + "\n")

    print(f"Kept: {len(kept)}, Removed: {num_removed} -> {args.output}")
