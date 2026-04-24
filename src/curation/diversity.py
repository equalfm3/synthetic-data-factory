"""Diversity sampling using TF-IDF based clustering.

Selects a diverse subset of instruction-response pairs that maximizes
coverage across topics and difficulty levels. Uses TF-IDF vectors with
k-means-style clustering to identify representative examples.
"""

from __future__ import annotations

import math
import re
import random
from collections import Counter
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


def compute_tfidf(
    documents: list[str],
) -> tuple[list[dict[str, float]], dict[str, float]]:
    """Compute TF-IDF vectors for a list of documents.

    Args:
        documents: List of text strings.

    Returns:
        Tuple of (tfidf_vectors, idf_scores) where each vector is a
        dict mapping terms to their TF-IDF weight.
    """
    num_docs = len(documents)
    doc_freq: Counter[str] = Counter()
    tokenized = [_tokenize(doc) for doc in documents]

    for tokens in tokenized:
        unique_tokens = set(tokens)
        for token in unique_tokens:
            doc_freq[token] += 1

    idf: dict[str, float] = {}
    for term, df in doc_freq.items():
        idf[term] = math.log((num_docs + 1) / (df + 1)) + 1.0

    tfidf_vectors: list[dict[str, float]] = []
    for tokens in tokenized:
        tf = Counter(tokens)
        total = len(tokens) if tokens else 1
        vec = {term: (count / total) * idf.get(term, 0.0) for term, count in tf.items()}
        tfidf_vectors.append(vec)

    return tfidf_vectors, idf


def cosine_similarity(vec_a: dict[str, float], vec_b: dict[str, float]) -> float:
    """Compute cosine similarity between two sparse vectors.

    Args:
        vec_a: First sparse vector (term -> weight).
        vec_b: Second sparse vector (term -> weight).

    Returns:
        Cosine similarity in [0, 1].
    """
    common_keys = set(vec_a.keys()) & set(vec_b.keys())
    dot = sum(vec_a[k] * vec_b[k] for k in common_keys)

    norm_a = math.sqrt(sum(v * v for v in vec_a.values()))
    norm_b = math.sqrt(sum(v * v for v in vec_b.values()))

    if norm_a == 0 or norm_b == 0:
        return 0.0
    return dot / (norm_a * norm_b)


def _centroid(vectors: list[dict[str, float]]) -> dict[str, float]:
    """Compute the centroid of a list of sparse vectors.

    Args:
        vectors: List of sparse vectors.

    Returns:
        Centroid vector.
    """
    if not vectors:
        return {}

    result: dict[str, float] = {}
    for vec in vectors:
        for term, weight in vec.items():
            result[term] = result.get(term, 0.0) + weight

    n = len(vectors)
    return {term: weight / n for term, weight in result.items()}


@dataclass
class DiversitySampler:
    """Selects diverse subsets using TF-IDF clustering.

    Attributes:
        num_clusters: Number of clusters for diversity grouping.
        sample_size: Target number of examples to select.
        rng: Random number generator for reproducibility.
    """

    num_clusters: int = 20
    sample_size: int = 500
    rng: random.Random = field(default_factory=lambda: random.Random(42))

    def _assign_clusters(
        self,
        vectors: list[dict[str, float]],
        centroids: list[dict[str, float]],
    ) -> list[int]:
        """Assign each vector to its nearest centroid.

        Args:
            vectors: List of document TF-IDF vectors.
            centroids: List of cluster centroid vectors.

        Returns:
            List of cluster assignments (indices into centroids).
        """
        assignments = []
        for vec in vectors:
            best_cluster = 0
            best_sim = -1.0
            for c_idx, centroid in enumerate(centroids):
                sim = cosine_similarity(vec, centroid)
                if sim > best_sim:
                    best_sim = sim
                    best_cluster = c_idx
            assignments.append(best_cluster)
        return assignments

    def _kmeans(
        self,
        vectors: list[dict[str, float]],
        k: int,
        max_iter: int = 10,
    ) -> list[int]:
        """Simple k-means clustering on sparse TF-IDF vectors.

        Args:
            vectors: List of document TF-IDF vectors.
            k: Number of clusters.
            max_iter: Maximum iterations.

        Returns:
            List of cluster assignments.
        """
        k = min(k, len(vectors))
        indices = list(range(len(vectors)))
        self.rng.shuffle(indices)
        centroids = [dict(vectors[i]) for i in indices[:k]]

        assignments = list(range(len(vectors)))
        for _ in range(max_iter):
            assignments = self._assign_clusters(vectors, centroids)

            new_centroids = []
            for c_idx in range(k):
                cluster_vecs = [vectors[i] for i, a in enumerate(assignments) if a == c_idx]
                if cluster_vecs:
                    new_centroids.append(_centroid(cluster_vecs))
                else:
                    new_centroids.append(centroids[c_idx])
            centroids = new_centroids

        return assignments

    def select_diverse(
        self,
        pairs: list[dict],
        text_key: str = "instruction",
    ) -> list[dict]:
        """Select a diverse subset of pairs using clustering.

        Clusters the pairs by TF-IDF similarity, then samples
        proportionally from each cluster to maximize coverage.

        Args:
            pairs: List of pair dicts.
            text_key: Key to use for text content.

        Returns:
            Diverse subset of pairs.
        """
        if len(pairs) <= self.sample_size:
            return list(pairs)

        texts = [p.get(text_key, "") + " " + p.get("response", "") for p in pairs]
        vectors, _ = compute_tfidf(texts)

        k = min(self.num_clusters, len(pairs))
        assignments = self._kmeans(vectors, k)

        clusters: dict[int, list[int]] = {}
        for idx, cluster_id in enumerate(assignments):
            clusters.setdefault(cluster_id, []).append(idx)

        per_cluster = max(1, self.sample_size // k)
        selected_indices: list[int] = []

        for cluster_id in sorted(clusters.keys()):
            members = clusters[cluster_id]
            n_select = min(per_cluster, len(members))
            selected = self.rng.sample(members, n_select)
            selected_indices.extend(selected)

        remaining = self.sample_size - len(selected_indices)
        if remaining > 0:
            all_indices = set(range(len(pairs)))
            available = list(all_indices - set(selected_indices))
            extra = self.rng.sample(available, min(remaining, len(available)))
            selected_indices.extend(extra)

        selected_indices = sorted(selected_indices[: self.sample_size])
        return [pairs[i] for i in selected_indices]


if __name__ == "__main__":
    import argparse
    import json
    from pathlib import Path

    parser = argparse.ArgumentParser(description="Select diverse subset of pairs")
    parser.add_argument("--input", type=str, required=True)
    parser.add_argument("--output", type=str, default="outputs/diverse.jsonl")
    parser.add_argument("--sample_size", type=int, default=500)
    parser.add_argument("--num_clusters", type=int, default=20)
    args = parser.parse_args()

    pairs = []
    with open(args.input, "r") as f:
        for line in f:
            pairs.append(json.loads(line.strip()))

    sampler = DiversitySampler(
        num_clusters=args.num_clusters,
        sample_size=args.sample_size,
    )
    diverse = sampler.select_diverse(pairs)

    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    with open(args.output, "w") as f:
        for p in diverse:
            f.write(json.dumps(p) + "\n")

    print(f"Selected {len(diverse)} diverse examples from {len(pairs)} -> {args.output}")
