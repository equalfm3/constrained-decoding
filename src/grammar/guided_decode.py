"""Grammar-guided decoding loop.

At each generation step, masks invalid tokens based on the current
parse state in a context-free grammar, then samples from the remaining
valid tokens using a mock LLM scorer.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass
from typing import Any

from src.grammar.cfg_parser import CFGParser, Grammar
from src.grammar.token_mask import TokenMasker, ParseState


@dataclass
class DecodingConfig:
    """Configuration for grammar-guided decoding.

    Attributes:
        temperature: Sampling temperature.
        max_tokens: Maximum tokens to generate.
        seed: Random seed for reproducibility.
    """
    temperature: float = 0.8
    max_tokens: int = 50
    seed: int | None = None


class MockGrammarLLM:
    """Mock LLM that scores tokens for grammar-guided generation.

    Assigns scores based on token frequency heuristics and positional
    preferences. Structural keywords get higher base scores.

    Args:
        seed: Random seed for reproducibility.
    """

    def __init__(self, seed: int | None = None) -> None:
        self.rng = random.Random(seed)
        self._keyword_boost: dict[str, float] = {
            "SELECT": 2.0, "FROM": 1.5, "WHERE": 1.0,
            "AND": 0.8, "OR": 0.8, "INSERT": 1.8,
            "INTO": 1.2, "VALUES": 1.0, "UPDATE": 1.8,
            "SET": 1.0, "DELETE": 1.8, "*": 0.5,
        }

    def score(self, tokens: list[str], context: list[str]) -> dict[str, float]:
        """Score candidate tokens given generation context.

        Args:
            tokens: Valid candidate tokens.
            context: Previously generated tokens.

        Returns:
            Dictionary mapping tokens to log-probability scores.
        """
        scores: dict[str, float] = {}
        for token in tokens:
            base = self.rng.gauss(0.0, 0.5)
            base += self._keyword_boost.get(token.upper(), 0.0)
            # Prefer shorter sequences
            if len(context) > 10:
                base -= 0.1 * (len(context) - 10)
            scores[token] = base
        return scores


class GrammarGuidedDecoder:
    """Generates text conforming to a context-free grammar.

    Combines grammar-based token masking with mock LLM scoring to
    produce syntactically valid output sequences.

    Args:
        grammar: The CFG to enforce during generation.
        config: Decoding configuration parameters.
    """

    def __init__(
        self, grammar: Grammar, config: DecodingConfig | None = None
    ) -> None:
        self.grammar = grammar
        self.config = config or DecodingConfig()
        self.masker = TokenMasker(grammar)
        self.llm = MockGrammarLLM(seed=self.config.seed)

    @classmethod
    def from_file(
        cls, grammar_path: str, config: DecodingConfig | None = None
    ) -> GrammarGuidedDecoder:
        """Create a decoder from an EBNF grammar file.

        Args:
            grammar_path: Path to the .ebnf grammar file.
            config: Optional decoding configuration.

        Returns:
            Configured GrammarGuidedDecoder instance.
        """
        parser = CFGParser()
        grammar = parser.parse_file(grammar_path)
        return cls(grammar, config)

    def decode(self, prompt: str = "") -> str:
        """Generate a complete sequence conforming to the grammar.

        Args:
            prompt: Optional prompt context for the mock LLM.

        Returns:
            Generated string that is syntactically valid per the grammar.
        """
        state = self.masker.initial_state()
        tokens: list[str] = []

        for step in range(self.config.max_tokens):
            valid_tokens = self.masker.get_valid_tokens(state)

            if not valid_tokens:
                break

            # Check if we can stop (complete derivation)
            if self.masker.is_complete(state) and step > 0:
                # Give the model a chance to stop or continue
                if self.llm.rng.random() < 0.3:
                    break

            token = self._sample_token(list(valid_tokens), tokens)
            tokens.append(token)

            new_state = self.masker.advance(state, token)
            if new_state is None:
                break
            state = new_state

        return self._format_output(tokens)

    def _sample_token(
        self, valid_tokens: list[str], context: list[str]
    ) -> str:
        """Sample a token from valid candidates using temperature scaling.

        Args:
            valid_tokens: Tokens allowed by the grammar.
            context: Previously generated tokens.

        Returns:
            Selected token string.
        """
        if len(valid_tokens) == 1:
            return valid_tokens[0]

        scores = self.llm.score(valid_tokens, context)
        temp = max(self.config.temperature, 1e-8)

        logits = [scores[t] / temp for t in valid_tokens]
        max_logit = max(logits)
        exp_logits = [math.exp(l - max_logit) for l in logits]
        total = sum(exp_logits)
        probs = [e / total for e in exp_logits]

        r = self.llm.rng.random()
        cumulative = 0.0
        for token, prob in zip(valid_tokens, probs):
            cumulative += prob
            if r <= cumulative:
                return token
        return valid_tokens[-1]

    def _format_output(self, tokens: list[str]) -> str:
        """Format generated tokens into readable output.

        Args:
            tokens: List of generated terminal tokens.

        Returns:
            Formatted output string with appropriate spacing.
        """
        if not tokens:
            return ""

        result: list[str] = [tokens[0]]
        no_space_before = {",", ";", ")", "]"}
        no_space_after = {"(", "["}

        for i in range(1, len(tokens)):
            prev = tokens[i - 1]
            curr = tokens[i]

            if curr in no_space_before or prev in no_space_after:
                result.append(curr)
            else:
                result.append(" " + curr)

        return "".join(result)

    def decode_n(self, n: int, prompt: str = "") -> list[str]:
        """Generate multiple sequences.

        Args:
            n: Number of sequences to generate.
            prompt: Optional prompt context.

        Returns:
            List of generated strings.
        """
        return [self.decode(prompt) for _ in range(n)]


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Grammar-guided decoding")
    parser.add_argument("--grammar", type=str, required=True, help="Path to .ebnf file")
    parser.add_argument("--prompt", type=str, default="", help="Generation prompt")
    parser.add_argument("--num", type=int, default=5, help="Number of samples")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--temperature", type=float, default=0.8, help="Temperature")
    args = parser.parse_args()

    config = DecodingConfig(
        temperature=args.temperature,
        seed=args.seed,
        max_tokens=30,
    )
    decoder = GrammarGuidedDecoder.from_file(args.grammar, config)

    print(f"Grammar terminals: {decoder.grammar.terminals}")
    print(f"Grammar start: {decoder.grammar.start_symbol}")
    print(f"\nGenerated {args.num} samples:")
    for i, sample in enumerate(decoder.decode_n(args.num, args.prompt)):
        print(f"  [{i+1}] {sample}")
