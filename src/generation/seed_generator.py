"""Generate seed instructions from topic taxonomies.

Uses template-based generation with random composition to produce diverse
instructions across categories, difficulty levels, and instruction types.
No actual LLM API calls — all generation is deterministic and template-driven.
"""

from __future__ import annotations

import json
import random
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Optional


@dataclass
class SeedInstruction:
    """A single generated seed instruction with metadata."""

    instruction: str
    category: str
    subtopic: str
    difficulty: str
    instruction_type: str
    id: str = ""

    def to_dict(self) -> dict:
        """Convert to dictionary for serialization."""
        return asdict(self)


# Instruction templates keyed by instruction_type
TEMPLATES: dict[str, list[str]] = {
    "explain": [
        "Explain the concept of {subtopic} in {category}.",
        "What is {subtopic}? Provide a clear explanation suitable for a {difficulty} learner.",
        "Describe how {subtopic} works and why it matters in {category}.",
        "Give an intuitive explanation of {subtopic} with a real-world analogy.",
        "Break down the key principles of {subtopic} in {category}.",
    ],
    "compare": [
        "Compare and contrast {subtopic} with a related concept in {category}.",
        "What are the similarities and differences between {subtopic} and its alternatives?",
        "Discuss the tradeoffs of using {subtopic} versus other approaches in {category}.",
        "When would you choose {subtopic} over other methods in {category}? Explain.",
        "Analyze the strengths and weaknesses of {subtopic} in {category}.",
    ],
    "code": [
        "Write a {difficulty}-level implementation demonstrating {subtopic}.",
        "Implement a solution that uses {subtopic} concepts from {category}.",
        "Create a working example that illustrates {subtopic} in practice.",
        "Write code to solve a problem involving {subtopic} at the {difficulty} level.",
        "Build a small program that demonstrates the core ideas of {subtopic}.",
    ],
    "analyze": [
        "Analyze the computational complexity of {subtopic} in {category}.",
        "What are the failure modes of {subtopic}? Discuss edge cases.",
        "Evaluate the practical limitations of {subtopic} in real-world {category} applications.",
        "Critically assess the assumptions behind {subtopic} in {category}.",
        "Identify potential pitfalls when applying {subtopic} at the {difficulty} level.",
    ],
    "create": [
        "Design a {difficulty}-level exercise about {subtopic} in {category}.",
        "Create a problem set that tests understanding of {subtopic}.",
        "Propose a project idea that applies {subtopic} from {category}.",
        "Develop a lesson plan for teaching {subtopic} to {difficulty} students.",
        "Formulate a research question related to {subtopic} in {category}.",
    ],
    "evaluate": [
        "Evaluate the following approach to {subtopic}: is it correct and efficient?",
        "Grade this explanation of {subtopic} and suggest improvements.",
        "Assess whether {subtopic} is the right tool for a given {category} problem.",
        "Review a {difficulty}-level solution involving {subtopic} for correctness.",
        "Judge the quality of a {category} argument that relies on {subtopic}.",
    ],
}

# Difficulty modifiers that add context to instructions
DIFFICULTY_MODIFIERS: dict[str, list[str]] = {
    "beginner": [
        "Use simple language and avoid jargon.",
        "Include a step-by-step walkthrough.",
        "Assume no prior knowledge of the topic.",
    ],
    "intermediate": [
        "Assume basic familiarity with the subject.",
        "Include relevant formulas or pseudocode where helpful.",
        "Discuss at least one practical application.",
    ],
    "advanced": [
        "Include mathematical rigor where appropriate.",
        "Discuss edge cases and performance considerations.",
        "Reference relevant research or established methods.",
    ],
    "expert": [
        "Provide a research-level treatment of the topic.",
        "Discuss open problems and recent advances.",
        "Include formal proofs or derivations where applicable.",
    ],
}


@dataclass
class SeedGenerator:
    """Generates seed instructions from a topic taxonomy.

    Attributes:
        taxonomy: Parsed topic taxonomy with categories and subtopics.
        difficulty_levels: List of difficulty levels to sample from.
        instruction_types: List of instruction types to sample from.
        rng: Random number generator for reproducibility.
    """

    taxonomy: dict = field(default_factory=dict)
    difficulty_levels: list[str] = field(default_factory=list)
    instruction_types: list[str] = field(default_factory=list)
    rng: random.Random = field(default_factory=lambda: random.Random(42))

    @classmethod
    def from_config(cls, topics_path: str | Path, seed: int = 42) -> SeedGenerator:
        """Create a SeedGenerator from a topics JSON file.

        Args:
            topics_path: Path to the topics taxonomy JSON file.
            seed: Random seed for reproducibility.

        Returns:
            Configured SeedGenerator instance.
        """
        with open(topics_path, "r") as f:
            data = json.load(f)

        return cls(
            taxonomy=data["taxonomy"],
            difficulty_levels=data.get("difficulty_levels", ["beginner", "intermediate", "advanced", "expert"]),
            instruction_types=data.get("instruction_types", list(TEMPLATES.keys())),
            rng=random.Random(seed),
        )

    def generate_one(
        self,
        category: Optional[str] = None,
        subtopic: Optional[str] = None,
        difficulty: Optional[str] = None,
        instruction_type: Optional[str] = None,
    ) -> SeedInstruction:
        """Generate a single seed instruction.

        Args:
            category: Topic category (random if None).
            subtopic: Specific subtopic (random if None).
            difficulty: Difficulty level (random if None).
            instruction_type: Type of instruction (random if None).

        Returns:
            A SeedInstruction with generated text and metadata.
        """
        if category is None:
            category = self.rng.choice(list(self.taxonomy.keys()))
        if subtopic is None:
            subtopic = self.rng.choice(self.taxonomy[category]["subtopics"])
        if difficulty is None:
            difficulty = self.rng.choice(self.difficulty_levels)
        if instruction_type is None:
            instruction_type = self.rng.choice(self.instruction_types)

        templates = TEMPLATES.get(instruction_type, TEMPLATES["explain"])
        template = self.rng.choice(templates)
        base = template.format(subtopic=subtopic, category=category, difficulty=difficulty)

        modifier = self.rng.choice(DIFFICULTY_MODIFIERS.get(difficulty, [""]))
        instruction = f"{base} {modifier}".strip()

        return SeedInstruction(
            instruction=instruction,
            category=category,
            subtopic=subtopic,
            difficulty=difficulty,
            instruction_type=instruction_type,
        )

    def generate_batch(self, num_seeds: int) -> list[SeedInstruction]:
        """Generate a batch of seed instructions with balanced coverage.

        Distributes generation across categories and difficulty levels
        to ensure broad coverage of the taxonomy.

        Args:
            num_seeds: Number of seed instructions to generate.

        Returns:
            List of SeedInstruction objects.
        """
        seeds: list[SeedInstruction] = []
        categories = list(self.taxonomy.keys())

        for i in range(num_seeds):
            category = categories[i % len(categories)]
            seed = self.generate_one(category=category)
            seed.id = f"seed_{i:06d}"
            seeds.append(seed)

        return seeds


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Generate seed instructions")
    parser.add_argument("--topics", type=str, default="data/seeds/topics.json")
    parser.add_argument("--num", type=int, default=100)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=str, default="outputs/seeds.jsonl")
    args = parser.parse_args()

    gen = SeedGenerator.from_config(args.topics, seed=args.seed)
    seeds = gen.generate_batch(args.num)

    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    with open(args.output, "w") as f:
        for s in seeds:
            f.write(json.dumps(s.to_dict()) + "\n")

    print(f"Generated {len(seeds)} seed instructions -> {args.output}")
