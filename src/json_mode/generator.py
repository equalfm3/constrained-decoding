"""Schema-guided JSON generation loop.

Uses a mock character-level LLM to generate JSON that conforms to a given
schema. At each step, the schema enforcer computes valid tokens and the
generator selects from them based on mock LLM scores.
"""

from __future__ import annotations

import json
import math
import random
from dataclasses import dataclass
from typing import Any

from src.json_mode.schema_enforcer import SchemaEnforcer, SchemaState, GenerationPhase


@dataclass
class GenerationConfig:
    """Configuration for the generation loop.

    Attributes:
        temperature: Sampling temperature (higher = more random).
        max_tokens: Maximum number of tokens to generate.
        seed: Random seed for reproducibility.
    """
    temperature: float = 0.7
    max_tokens: int = 100
    seed: int | None = None


class MockLLM:
    """Mock language model for offline schema-guided generation.

    Produces scores for candidate tokens based on simple heuristics:
    structural tokens get baseline scores, value tokens get scores
    based on character frequency and position.

    Args:
        seed: Random seed for reproducibility.
    """

    def __init__(self, seed: int | None = None) -> None:
        self.rng = random.Random(seed)
        self._value_bank: dict[str, list[str]] = {
            "string": ["Alice", "Bob", "Charlie", "Seattle", "Engineer", "hello"],
            "integer": ["25", "30", "42", "100", "7"],
            "number": ["3.14", "2.718", "99.9", "0.5"],
        }

    def score_tokens(
        self, valid_tokens: list[str], context: list[str]
    ) -> dict[str, float]:
        """Score each valid token based on mock LLM heuristics.

        Args:
            valid_tokens: List of tokens that are structurally valid.
            context: Previously generated tokens for context.

        Returns:
            Dictionary mapping each token to its log-probability score.
        """
        scores: dict[str, float] = {}
        for token in valid_tokens:
            base = self.rng.gauss(0.0, 1.0)
            # Structural tokens get slight boost for predictability
            if token in ("{", "}", "[", "]", ":", ",", "true", "false"):
                base += 0.5
            # Prefer shorter completions to avoid runaway generation
            if token == "}":
                base += 0.3 * len(context)
            scores[token] = base
        return scores

    def sample_value(self, value_type: str) -> str:
        """Sample a complete value for a given JSON type.

        Args:
            value_type: JSON type string (string, integer, number, boolean).

        Returns:
            A plausible value string for the given type.
        """
        if value_type == "boolean":
            return self.rng.choice(["true", "false"])
        candidates = self._value_bank.get(value_type, ["default"])
        return self.rng.choice(candidates)


class SchemaGuidedGenerator:
    """Generates JSON conforming to a schema using constrained decoding.

    Combines a schema enforcer (for valid token computation) with a mock
    LLM (for token scoring) to produce valid JSON output token by token.

    Args:
        enforcer: SchemaEnforcer instance with the target schema.
        config: Generation configuration parameters.
    """

    def __init__(
        self, enforcer: SchemaEnforcer, config: GenerationConfig | None = None
    ) -> None:
        self.enforcer = enforcer
        self.config = config or GenerationConfig()
        self.llm = MockLLM(seed=self.config.seed)

    def generate(self, prompt: str = "") -> dict[str, Any]:
        """Generate a complete JSON object conforming to the schema.

        Args:
            prompt: Optional prompt context (used for mock LLM scoring).

        Returns:
            Dictionary containing the generated JSON object.
        """
        state = self.enforcer.initial_state()
        tokens: list[str] = []

        for _ in range(self.config.max_tokens):
            if state.phase == GenerationPhase.COMPLETE:
                break

            valid = self.enforcer.get_valid_tokens(state)
            if not valid:
                break

            token = self._select_token(valid, tokens, state)
            tokens.append(token)
            state = self.enforcer.advance(state, token)

        return self._tokens_to_json(tokens)

    def _select_token(
        self,
        valid_tokens: list[str],
        context: list[str],
        state: SchemaState,
    ) -> str:
        """Select the next token from valid candidates.

        For value phases, generates complete values. For structural tokens,
        uses mock LLM scoring with temperature-based sampling.

        Args:
            valid_tokens: Tokens allowed by the schema enforcer.
            context: Previously generated tokens.
            state: Current schema generation state.

        Returns:
            Selected token string.
        """
        # For value generation, produce complete values
        if state.phase == GenerationPhase.STRING_VALUE:
            prop = self.enforcer.properties.get(state.current_key or "", {})
            if "enum" in prop:
                return self.llm.rng.choice(
                    [f'"{v}"' for v in prop["enum"]]
                )
            value = self.llm.sample_value("string")
            return f'"{value}"'

        if state.phase == GenerationPhase.NUMBER_VALUE:
            prop = self.enforcer.properties.get(state.current_key or "", {})
            prop_type = prop.get("type", "number")
            value = self.llm.sample_value(prop_type)
            return value

        if state.phase == GenerationPhase.BOOL_VALUE:
            return self.llm.sample_value("boolean")

        if state.phase == GenerationPhase.ARRAY_VALUE:
            prop = self.enforcer.properties.get(state.current_key or "", {})
            items_type = prop.get("items", {}).get("type", "string")
            value = self.llm.sample_value(items_type)
            if items_type == "string":
                return f'"{value}"'
            return value

        # For structural tokens, use scored sampling
        if len(valid_tokens) == 1:
            return valid_tokens[0]

        scores = self.llm.score_tokens(valid_tokens, context)
        return self._temperature_sample(scores)

    def _temperature_sample(self, scores: dict[str, float]) -> str:
        """Sample a token using temperature-scaled softmax.

        Args:
            scores: Dictionary mapping tokens to log-probability scores.

        Returns:
            Sampled token string.
        """
        temp = max(self.config.temperature, 1e-8)
        tokens = list(scores.keys())
        logits = [scores[t] / temp for t in tokens]

        # Softmax
        max_logit = max(logits)
        exp_logits = [math.exp(l - max_logit) for l in logits]
        total = sum(exp_logits)
        probs = [e / total for e in exp_logits]

        r = self.llm.rng.random()
        cumulative = 0.0
        for token, prob in zip(tokens, probs):
            cumulative += prob
            if r <= cumulative:
                return token
        return tokens[-1]

    def _tokens_to_json(self, tokens: list[str]) -> dict[str, Any]:
        """Parse generated tokens into a JSON dictionary.

        Args:
            tokens: List of generated token strings.

        Returns:
            Parsed JSON object, or raw token dict on parse failure.
        """
        json_str = " ".join(tokens)
        # Clean up spacing around structural tokens
        for char in ["{", "}", "[", "]", ":", ","]:
            json_str = json_str.replace(f" {char} ", char)
            json_str = json_str.replace(f" {char}", char)
            json_str = json_str.replace(f"{char} ", f"{char} ")

        try:
            return json.loads(json_str)
        except json.JSONDecodeError:
            # Fallback: reconstruct from tokens
            return self._reconstruct_from_tokens(tokens)

    def _reconstruct_from_tokens(self, tokens: list[str]) -> dict[str, Any]:
        """Reconstruct JSON from tokens when direct parsing fails.

        Args:
            tokens: List of generated token strings.

        Returns:
            Best-effort dictionary from the token sequence.
        """
        result: dict[str, Any] = {}
        i = 0
        while i < len(tokens):
            if tokens[i] == "{":
                i += 1
                continue
            if tokens[i] == "}":
                break
            # Expect key : value pattern
            if i + 2 < len(tokens) and tokens[i + 1] == ":":
                key = tokens[i].strip('"')
                value_str = tokens[i + 2].strip('"')
                # Try to parse as number or bool
                try:
                    result[key] = json.loads(tokens[i + 2])
                except (json.JSONDecodeError, ValueError):
                    result[key] = value_str
                i += 3
                # Skip comma
                if i < len(tokens) and tokens[i] == ",":
                    i += 1
            else:
                i += 1
        return result


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Schema-guided JSON generation")
    parser.add_argument("--schema", type=str, required=True, help="Path to JSON schema")
    parser.add_argument("--prompt", type=str, default="", help="Generation prompt")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--temperature", type=float, default=0.7, help="Sampling temperature")
    args = parser.parse_args()

    enforcer = SchemaEnforcer.from_file(args.schema)
    config = GenerationConfig(temperature=args.temperature, seed=args.seed)
    generator = SchemaGuidedGenerator(enforcer, config)

    result = generator.generate(prompt=args.prompt)
    print("Generated JSON:")
    print(json.dumps(result, indent=2))
