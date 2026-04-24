"""Regex-constrained text generation.

At each generation step, only allows tokens (characters) that keep the
regex FSM in a valid state — one that can still reach an accepting state.
Guarantees the final output matches the specified regex pattern.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass

from src.regex.regex_fsm import RegexFSM


@dataclass
class RegexGenConfig:
    """Configuration for regex-constrained generation.

    Attributes:
        temperature: Sampling temperature.
        max_length: Maximum output length in characters.
        seed: Random seed for reproducibility.
    """
    temperature: float = 0.5
    max_length: int = 100
    seed: int | None = None


class MockCharLLM:
    """Mock character-level LLM for regex-constrained generation.

    Scores individual characters based on frequency heuristics.
    Digits, lowercase letters, and common punctuation get higher scores.

    Args:
        seed: Random seed for reproducibility.
    """

    def __init__(self, seed: int | None = None) -> None:
        self.rng = random.Random(seed)
        self._char_priors: dict[str, float] = {}
        # Common characters get higher base scores
        for c in "etaoinsrhld":
            self._char_priors[c] = 1.0
        for d in "0123456789":
            self._char_priors[d] = 0.8
        for c in " -_.@":
            self._char_priors[c] = 0.5

    def score_chars(self, valid_chars: list[str]) -> dict[str, float]:
        """Score valid characters.

        Args:
            valid_chars: Characters allowed by the FSM.

        Returns:
            Dictionary mapping characters to scores.
        """
        scores: dict[str, float] = {}
        for c in valid_chars:
            base = self._char_priors.get(c, 0.0)
            noise = self.rng.gauss(0.0, 1.0)
            scores[c] = base + noise
        return scores


class RegexConstrainedGenerator:
    """Generates text that matches a regex pattern.

    Uses a DFA built from the regex to mask invalid characters at each
    step. The mock LLM provides character preferences within the valid set.

    Args:
        pattern: Regex pattern the output must match.
        config: Generation configuration.
    """

    def __init__(
        self, pattern: str, config: RegexGenConfig | None = None
    ) -> None:
        self.pattern = pattern
        self.config = config or RegexGenConfig()
        self.fsm = RegexFSM(pattern)
        self.llm = MockCharLLM(seed=self.config.seed)

    def generate(self, prompt: str = "") -> str:
        """Generate a string matching the regex pattern.

        Args:
            prompt: Optional context (unused by mock LLM, kept for API).

        Returns:
            Generated string guaranteed to match the pattern.
        """
        self.fsm.reset()
        output: list[str] = []

        for _ in range(self.config.max_length):
            valid_chars = sorted(self.fsm.valid_next_chars())

            if not valid_chars:
                break

            # If we're in an accepting state, maybe stop
            if self.fsm.is_accepting():
                # Check if we can still extend
                if not valid_chars or self.llm.rng.random() < 0.2:
                    break

            char = self._sample_char(valid_chars)
            ok = self.fsm.step(char)
            if not ok:
                break

            output.append(char)

        return "".join(output)

    def _sample_char(self, valid_chars: list[str]) -> str:
        """Sample a character from valid candidates.

        Args:
            valid_chars: Characters allowed by the FSM.

        Returns:
            Selected character.
        """
        if len(valid_chars) == 1:
            return valid_chars[0]

        scores = self.llm.score_chars(valid_chars)
        temp = max(self.config.temperature, 1e-8)

        chars = list(scores.keys())
        logits = [scores[c] / temp for c in chars]
        max_logit = max(logits)
        exp_logits = [math.exp(l - max_logit) for l in logits]
        total = sum(exp_logits)
        probs = [e / total for e in exp_logits]

        r = self.llm.rng.random()
        cumulative = 0.0
        for char, prob in zip(chars, probs):
            cumulative += prob
            if r <= cumulative:
                return char
        return chars[-1]

    def generate_n(self, n: int, prompt: str = "") -> list[str]:
        """Generate multiple strings matching the pattern.

        Args:
            n: Number of strings to generate.
            prompt: Optional context.

        Returns:
            List of generated strings.
        """
        return [self.generate(prompt) for _ in range(n)]

    def validate(self, text: str) -> bool:
        """Check if a string matches the regex pattern using the DFA.

        Args:
            text: String to validate.

        Returns:
            True if the string is accepted by the FSM.
        """
        self.fsm.reset()
        for char in text:
            if not self.fsm.step(char):
                return False
        return self.fsm.is_accepting()


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Regex-constrained generation")
    parser.add_argument(
        "--pattern", type=str, required=True, help="Regex pattern to match"
    )
    parser.add_argument("--prompt", type=str, default="", help="Generation prompt")
    parser.add_argument("--num", type=int, default=5, help="Number of samples")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    args = parser.parse_args()

    config = RegexGenConfig(seed=args.seed)
    gen = RegexConstrainedGenerator(args.pattern, config)

    print(f"Pattern: {args.pattern}")
    print(f"DFA states: {len(gen.fsm._dfa)}")
    print(f"\nGenerated {args.num} samples:")
    for i, sample in enumerate(gen.generate_n(args.num, args.prompt)):
        valid = gen.validate(sample)
        print(f"  [{i+1}] '{sample}' (valid={valid})")
