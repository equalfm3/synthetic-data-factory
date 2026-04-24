"""Evol-Instruct style instruction evolution.

Implements the core idea from WizardLM: take a simple instruction and evolve
it through multiple rounds of increasing complexity. Each round applies one
of four evolution strategies: add constraints, increase complexity, deepen
reasoning, or broaden scope.
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field
from enum import Enum
from typing import Optional


class EvolutionStrategy(Enum):
    """Available strategies for evolving instructions."""

    ADD_CONSTRAINTS = "add_constraints"
    INCREASE_COMPLEXITY = "increase_complexity"
    DEEPEN_REASONING = "deepen_reasoning"
    BROADEN_SCOPE = "broaden_scope"


# Evolution templates for each strategy
EVOLUTION_TEMPLATES: dict[EvolutionStrategy, list[str]] = {
    EvolutionStrategy.ADD_CONSTRAINTS: [
        "{instruction} Additionally, ensure your answer {constraint}.",
        "{instruction} Your response must {constraint}.",
        "{instruction} Constraint: {constraint}.",
        "{instruction} Note: {constraint}.",
    ],
    EvolutionStrategy.INCREASE_COMPLEXITY: [
        "{instruction} Furthermore, {complexity}.",
        "{instruction} Extend your analysis to {complexity}.",
        "{instruction} Also consider {complexity}.",
        "Building on the basics: {instruction} Now, {complexity}.",
    ],
    EvolutionStrategy.DEEPEN_REASONING: [
        "{instruction} Explain the underlying reasoning and {reasoning}.",
        "{instruction} Provide a rigorous justification and {reasoning}.",
        "{instruction} Go beyond surface-level explanation: {reasoning}.",
        "{instruction} Think critically about this: {reasoning}.",
    ],
    EvolutionStrategy.BROADEN_SCOPE: [
        "{instruction} Also discuss how this relates to {scope}.",
        "{instruction} Extend your answer to cover {scope}.",
        "{instruction} Compare this with {scope}.",
        "{instruction} Consider the broader implications for {scope}.",
    ],
}

# Fillers for each strategy
CONSTRAINT_FILLERS: list[str] = [
    "does not exceed 200 words",
    "includes at least one concrete example",
    "avoids using technical jargon",
    "is structured as a numbered list",
    "includes both pros and cons",
    "references at least one real-world application",
    "is suitable for a non-expert audience",
    "includes a brief summary at the end",
]

COMPLEXITY_FILLERS: list[str] = [
    "handle edge cases and boundary conditions",
    "account for performance and scalability concerns",
    "address the mathematical foundations",
    "incorporate error handling and robustness",
    "consider the time and space complexity tradeoffs",
    "discuss how this scales to larger problem sizes",
    "analyze the worst-case and average-case behavior",
    "extend the solution to handle multi-dimensional inputs",
]

REASONING_FILLERS: list[str] = [
    "derive the result from first principles",
    "explain why alternative approaches would fail",
    "identify the key assumptions and their implications",
    "trace the logical chain from premises to conclusion",
    "discuss what would change if a core assumption were violated",
    "explain the intuition behind each step of the reasoning",
    "connect this to a broader theoretical framework",
    "analyze the sensitivity of the conclusion to input variations",
]

SCOPE_FILLERS: list[str] = [
    "adjacent fields and interdisciplinary applications",
    "historical development and how the understanding has evolved",
    "practical industry applications and deployment considerations",
    "ethical implications and societal impact",
    "recent research advances and open problems",
    "connections to other fundamental concepts in the field",
    "how different cultures or communities approach this problem",
    "future directions and emerging trends",
]

FILLER_MAP: dict[EvolutionStrategy, list[str]] = {
    EvolutionStrategy.ADD_CONSTRAINTS: CONSTRAINT_FILLERS,
    EvolutionStrategy.INCREASE_COMPLEXITY: COMPLEXITY_FILLERS,
    EvolutionStrategy.DEEPEN_REASONING: REASONING_FILLERS,
    EvolutionStrategy.BROADEN_SCOPE: SCOPE_FILLERS,
}


@dataclass
class EvolvedInstruction:
    """An instruction that has been evolved through one or more rounds."""

    original: str
    evolved: str
    evolution_history: list[str] = field(default_factory=list)
    strategies_applied: list[str] = field(default_factory=list)
    num_rounds: int = 0


@dataclass
class EvolInstructor:
    """Evolves instructions through multiple rounds of increasing complexity.

    Implements the Evol-Instruct methodology: each round selects a strategy
    and applies it to transform the instruction into a more challenging version.

    Attributes:
        strategies: List of evolution strategies to use.
        rng: Random number generator for reproducibility.
    """

    strategies: list[EvolutionStrategy] = field(
        default_factory=lambda: list(EvolutionStrategy)
    )
    rng: random.Random = field(default_factory=lambda: random.Random(42))

    def evolve_once(
        self,
        instruction: str,
        strategy: Optional[EvolutionStrategy] = None,
    ) -> tuple[str, EvolutionStrategy]:
        """Apply a single evolution step to an instruction.

        Args:
            instruction: The instruction to evolve.
            strategy: Specific strategy to apply (random if None).

        Returns:
            Tuple of (evolved instruction, strategy used).
        """
        if strategy is None:
            strategy = self.rng.choice(self.strategies)

        template = self.rng.choice(EVOLUTION_TEMPLATES[strategy])
        fillers = FILLER_MAP[strategy]
        filler = self.rng.choice(fillers)

        filler_key = {
            EvolutionStrategy.ADD_CONSTRAINTS: "constraint",
            EvolutionStrategy.INCREASE_COMPLEXITY: "complexity",
            EvolutionStrategy.DEEPEN_REASONING: "reasoning",
            EvolutionStrategy.BROADEN_SCOPE: "scope",
        }[strategy]

        evolved = template.format(instruction=instruction, **{filler_key: filler})
        return evolved, strategy

    def evolve(
        self,
        instruction: str,
        num_rounds: int = 3,
    ) -> EvolvedInstruction:
        """Evolve an instruction through multiple rounds.

        Each round applies a different strategy to progressively increase
        the instruction's complexity and depth.

        Args:
            instruction: The original instruction to evolve.
            num_rounds: Number of evolution rounds to apply.

        Returns:
            An EvolvedInstruction with the full evolution history.
        """
        current = instruction
        history = [current]
        strategies_used: list[str] = []

        available = list(self.strategies)
        for _ in range(num_rounds):
            if not available:
                available = list(self.strategies)
            strategy = self.rng.choice(available)
            available.remove(strategy)

            current, used = self.evolve_once(current, strategy=strategy)
            history.append(current)
            strategies_used.append(used.value)

        return EvolvedInstruction(
            original=instruction,
            evolved=current,
            evolution_history=history,
            strategies_applied=strategies_used,
            num_rounds=num_rounds,
        )

    def evolve_batch(
        self,
        instructions: list[str],
        num_rounds: int = 3,
    ) -> list[EvolvedInstruction]:
        """Evolve a batch of instructions.

        Args:
            instructions: List of instruction strings to evolve.
            num_rounds: Number of evolution rounds per instruction.

        Returns:
            List of EvolvedInstruction objects.
        """
        return [self.evolve(inst, num_rounds=num_rounds) for inst in instructions]


if __name__ == "__main__":
    import argparse
    import json
    from pathlib import Path

    parser = argparse.ArgumentParser(description="Evolve instructions via Evol-Instruct")
    parser.add_argument("--input", type=str, required=True, help="JSONL file of instructions")
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--output", type=str, default="outputs/evolved.jsonl")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    instructions = []
    with open(args.input, "r") as f:
        for line in f:
            data = json.loads(line.strip())
            instructions.append(data.get("instruction", data.get("evolved", "")))

    evolver = EvolInstructor(rng=random.Random(args.seed))
    evolved = evolver.evolve_batch(instructions, num_rounds=args.rounds)

    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    with open(args.output, "w") as f:
        for e in evolved:
            record = {
                "original": e.original,
                "evolved": e.evolved,
                "strategies": e.strategies_applied,
                "num_rounds": e.num_rounds,
            }
            f.write(json.dumps(record) + "\n")

    print(f"Evolved {len(evolved)} instructions ({args.rounds} rounds) -> {args.output}")
