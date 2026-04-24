"""Synthesize responses for generated instructions.

Uses template-based generation to simulate LLM responses across multiple
styles: concise, detailed, and step-by-step. No actual API calls are made.
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field, asdict
from typing import Optional


@dataclass
class InstructionResponsePair:
    """An instruction paired with its synthesized response."""

    instruction: str
    response: str
    category: str
    subtopic: str
    difficulty: str
    instruction_type: str
    response_style: str
    id: str = ""

    def to_dict(self) -> dict:
        """Convert to dictionary for serialization."""
        return asdict(self)


# Response preambles by style
STYLE_PREAMBLES: dict[str, list[str]] = {
    "concise": [
        "{subtopic} in {category} refers to",
        "In short,",
        "The key idea is that",
        "To summarize,",
    ],
    "detailed": [
        "Let me provide a thorough explanation of {subtopic} in {category}.",
        "This is an important topic in {category}. {subtopic} involves",
        "To fully understand {subtopic}, we need to consider several aspects.",
        "Here is a comprehensive overview of {subtopic} in the context of {category}.",
    ],
    "step_by_step": [
        "Let's break this down step by step.\n\nStep 1:",
        "Here's a systematic approach to understanding {subtopic}:\n\n1.",
        "I'll walk through this methodically.\n\nFirst,",
        "Let me guide you through {subtopic} in stages.\n\nStage 1:",
    ],
}

# Content blocks that get composed into responses
CONTENT_BLOCKS: dict[str, list[str]] = {
    "definition": [
        "{subtopic} is a fundamental concept in {category} that deals with "
        "the relationship between inputs and outputs in a structured way.",
        "At its core, {subtopic} provides a framework for understanding "
        "how {category} problems can be decomposed and solved systematically.",
        "{subtopic} is the study of patterns and structures within {category}, "
        "enabling practitioners to build on established principles.",
    ],
    "example": [
        "For example, consider a scenario where you need to apply {subtopic} "
        "to a real-world {category} problem. The approach would involve "
        "identifying the key variables and their relationships.",
        "A practical illustration: imagine you are working on a {category} "
        "task that requires {subtopic}. You would start by defining the "
        "problem space and then applying the relevant techniques.",
        "To see this in action, think about how {subtopic} applies when "
        "solving a typical {difficulty}-level {category} challenge.",
    ],
    "elaboration": [
        "The significance of {subtopic} extends beyond basic {category}. "
        "It forms the foundation for more advanced techniques and has "
        "applications across multiple domains.",
        "Understanding {subtopic} at the {difficulty} level requires "
        "grasping both the theoretical underpinnings and the practical "
        "implications for {category} work.",
        "What makes {subtopic} particularly interesting in {category} is "
        "how it connects to broader principles and enables more "
        "sophisticated problem-solving approaches.",
    ],
    "conclusion": [
        "In summary, {subtopic} is a critical component of {category} "
        "that every practitioner should understand at the {difficulty} level.",
        "Mastering {subtopic} in {category} opens doors to more advanced "
        "topics and provides a solid foundation for continued learning.",
        "The key takeaway is that {subtopic} provides essential tools "
        "for tackling {category} problems effectively.",
    ],
}

# Difficulty-specific depth modifiers
DEPTH_CONFIG: dict[str, dict[str, int]] = {
    "beginner": {"num_blocks": 2, "sentences_per_block": 2},
    "intermediate": {"num_blocks": 3, "sentences_per_block": 3},
    "advanced": {"num_blocks": 4, "sentences_per_block": 3},
    "expert": {"num_blocks": 4, "sentences_per_block": 4},
}


@dataclass
class ResponseSynthesizer:
    """Synthesizes template-based responses for instructions.

    Attributes:
        response_styles: Available response styles.
        rng: Random number generator for reproducibility.
    """

    response_styles: list[str] = field(
        default_factory=lambda: ["concise", "detailed", "step_by_step"]
    )
    rng: random.Random = field(default_factory=lambda: random.Random(42))

    def synthesize_one(
        self,
        instruction: str,
        category: str,
        subtopic: str,
        difficulty: str,
        instruction_type: str,
        style: Optional[str] = None,
    ) -> InstructionResponsePair:
        """Synthesize a response for a single instruction.

        Args:
            instruction: The instruction text.
            category: Topic category.
            subtopic: Specific subtopic.
            difficulty: Difficulty level.
            instruction_type: Type of instruction.
            style: Response style (random if None).

        Returns:
            An InstructionResponsePair with the synthesized response.
        """
        if style is None:
            style = self.rng.choice(self.response_styles)

        fmt = {"subtopic": subtopic, "category": category, "difficulty": difficulty}
        preamble = self.rng.choice(STYLE_PREAMBLES.get(style, STYLE_PREAMBLES["detailed"]))
        preamble = preamble.format(**fmt)

        depth = DEPTH_CONFIG.get(difficulty, DEPTH_CONFIG["intermediate"])
        block_types = ["definition", "example", "elaboration", "conclusion"]
        selected_types = block_types[: depth["num_blocks"]]

        parts = [preamble]
        for block_type in selected_types:
            block = self.rng.choice(CONTENT_BLOCKS[block_type])
            parts.append(block.format(**fmt))

        response = "\n\n".join(parts)
        return InstructionResponsePair(
            instruction=instruction,
            response=response,
            category=category,
            subtopic=subtopic,
            difficulty=difficulty,
            instruction_type=instruction_type,
            response_style=style,
        )

    def synthesize_batch(
        self,
        seeds: list[dict],
    ) -> list[InstructionResponsePair]:
        """Synthesize responses for a batch of seed instructions.

        Args:
            seeds: List of seed instruction dicts with keys:
                instruction, category, subtopic, difficulty, instruction_type.

        Returns:
            List of InstructionResponsePair objects.
        """
        pairs: list[InstructionResponsePair] = []
        for i, seed in enumerate(seeds):
            pair = self.synthesize_one(
                instruction=seed["instruction"],
                category=seed["category"],
                subtopic=seed["subtopic"],
                difficulty=seed["difficulty"],
                instruction_type=seed["instruction_type"],
            )
            pair.id = seed.get("id", f"pair_{i:06d}")
            pairs.append(pair)
        return pairs


if __name__ == "__main__":
    import argparse
    import json
    from pathlib import Path

    parser = argparse.ArgumentParser(description="Synthesize responses for instructions")
    parser.add_argument("--input", type=str, required=True, help="JSONL file of seed instructions")
    parser.add_argument("--output", type=str, default="outputs/pairs.jsonl")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    seeds = []
    with open(args.input, "r") as f:
        for line in f:
            seeds.append(json.loads(line.strip()))

    synth = ResponseSynthesizer(rng=random.Random(args.seed))
    pairs = synth.synthesize_batch(seeds)

    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    with open(args.output, "w") as f:
        for p in pairs:
            f.write(json.dumps(p.to_dict()) + "\n")

    print(f"Synthesized {len(pairs)} responses -> {args.output}")
