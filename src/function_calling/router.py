"""Function routing for tool selection.

Given a user prompt and a set of available functions, scores each function
based on keyword overlap and description similarity, then selects the
best match. Uses TF-IDF-style scoring for fully offline operation.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from typing import Any


@dataclass
class FunctionSpec:
    """Specification of an available function.

    Attributes:
        name: Function identifier.
        description: Human-readable description of what the function does.
        parameters: Dictionary of parameter names to type/description info.
        keywords: Additional keywords for routing (extracted from description if empty).
        required_params: Set of required parameter names.
    """
    name: str
    description: str
    parameters: dict[str, dict[str, Any]] = field(default_factory=dict)
    keywords: list[str] = field(default_factory=list)
    required_params: set[str] = field(default_factory=set)

    def __post_init__(self) -> None:
        if not self.keywords:
            self.keywords = self._extract_keywords()

    def _extract_keywords(self) -> list[str]:
        """Extract keywords from the function name and description.

        Returns:
            List of lowercase keyword strings.
        """
        text = f"{self.name} {self.description}"
        # Tokenize: split on non-alphanumeric, lowercase
        tokens = re.findall(r"[a-zA-Z]+", text.lower())
        # Remove common stop words
        stop_words = {"the", "a", "an", "is", "are", "for", "to", "of", "in", "and", "or", "with"}
        return [t for t in tokens if t not in stop_words and len(t) > 2]


@dataclass
class RoutingResult:
    """Result of function routing.

    Attributes:
        function: The selected function specification.
        score: Confidence score (0 to 1).
        all_scores: Scores for all candidate functions.
    """
    function: FunctionSpec
    score: float
    all_scores: dict[str, float] = field(default_factory=dict)


class FunctionRouter:
    """Routes user prompts to the most appropriate function.

    Uses TF-IDF keyword scoring to match prompts against function
    descriptions and keywords. Fully offline — no embeddings or API calls.

    Args:
        functions: List of available function specifications.
    """

    def __init__(self, functions: list[FunctionSpec]) -> None:
        self.functions = functions
        self._idf: dict[str, float] = {}
        self._build_idf()

    def _build_idf(self) -> None:
        """Compute inverse document frequency for all keywords."""
        doc_count = len(self.functions)
        if doc_count == 0:
            return

        # Count how many functions contain each keyword
        keyword_doc_freq: dict[str, int] = {}
        for func in self.functions:
            unique_keywords = set(func.keywords)
            for kw in unique_keywords:
                keyword_doc_freq[kw] = keyword_doc_freq.get(kw, 0) + 1

        # IDF = log(N / df)
        for kw, df in keyword_doc_freq.items():
            self._idf[kw] = math.log(doc_count / df) if df > 0 else 0.0

    def route(self, prompt: str) -> RoutingResult:
        """Select the best function for a given prompt.

        Args:
            prompt: User's natural language prompt.

        Returns:
            RoutingResult with the selected function and scores.

        Raises:
            ValueError: If no functions are available.
        """
        if not self.functions:
            raise ValueError("No functions available for routing")

        prompt_tokens = self._tokenize(prompt)
        scores: dict[str, float] = {}

        for func in self.functions:
            score = self._score_function(prompt_tokens, func)
            scores[func.name] = score

        # Select highest scoring function
        best_name = max(scores, key=scores.get)  # type: ignore[arg-type]
        best_func = next(f for f in self.functions if f.name == best_name)

        # Normalize scores to 0-1 range
        max_score = max(scores.values()) if scores else 1.0
        if max_score > 0:
            normalized = {k: v / max_score for k, v in scores.items()}
        else:
            normalized = {k: 0.0 for k in scores}

        return RoutingResult(
            function=best_func,
            score=normalized[best_name],
            all_scores=normalized,
        )

    def _score_function(
        self, prompt_tokens: list[str], func: FunctionSpec
    ) -> float:
        """Score a function against prompt tokens using TF-IDF.

        Args:
            prompt_tokens: Tokenized prompt.
            func: Function to score.

        Returns:
            Relevance score (higher = better match).
        """
        score = 0.0
        func_keywords = set(func.keywords)

        for token in prompt_tokens:
            if token in func_keywords:
                tf = 1.0  # Binary TF
                idf = self._idf.get(token, 1.0)
                score += tf * idf

        # Bonus for exact name match
        func_name_tokens = set(re.findall(r"[a-z]+", func.name.lower()))
        name_overlap = len(set(prompt_tokens) & func_name_tokens)
        score += name_overlap * 2.0

        # Bonus for parameter name matches
        param_tokens = set()
        for param_name in func.parameters:
            param_tokens.update(re.findall(r"[a-z]+", param_name.lower()))
        param_overlap = len(set(prompt_tokens) & param_tokens)
        score += param_overlap * 1.5

        return score

    def _tokenize(self, text: str) -> list[str]:
        """Tokenize text into lowercase words.

        Args:
            text: Input text.

        Returns:
            List of lowercase word tokens.
        """
        tokens = re.findall(r"[a-zA-Z]+", text.lower())
        stop_words = {"the", "a", "an", "is", "are", "for", "to", "of", "in", "and", "or", "what", "how"}
        return [t for t in tokens if t not in stop_words and len(t) > 1]

    def route_top_k(self, prompt: str, k: int = 3) -> list[RoutingResult]:
        """Return top-k function matches for a prompt.

        Args:
            prompt: User's natural language prompt.
            k: Number of top matches to return.

        Returns:
            List of RoutingResults sorted by score (descending).
        """
        prompt_tokens = self._tokenize(prompt)
        scored: list[tuple[FunctionSpec, float]] = []

        for func in self.functions:
            score = self._score_function(prompt_tokens, func)
            scored.append((func, score))

        scored.sort(key=lambda x: x[1], reverse=True)
        top = scored[:k]

        max_score = top[0][1] if top and top[0][1] > 0 else 1.0
        results: list[RoutingResult] = []
        for func, score in top:
            results.append(RoutingResult(
                function=func,
                score=score / max_score,
                all_scores={},
            ))
        return results


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Function router demo")
    parser.add_argument("--prompt", type=str, required=True, help="User prompt")
    args = parser.parse_args()

    # Demo functions
    functions = [
        FunctionSpec(
            name="get_weather",
            description="Get current weather for a city",
            parameters={"city": {"type": "string"}, "units": {"type": "string"}},
        ),
        FunctionSpec(
            name="search_web",
            description="Search the web for information",
            parameters={"query": {"type": "string"}, "num_results": {"type": "integer"}},
        ),
        FunctionSpec(
            name="send_email",
            description="Send an email message to a recipient",
            parameters={"to": {"type": "string"}, "subject": {"type": "string"}, "body": {"type": "string"}},
        ),
        FunctionSpec(
            name="calculate",
            description="Perform mathematical calculation",
            parameters={"expression": {"type": "string"}},
        ),
    ]

    router = FunctionRouter(functions)
    result = router.route(args.prompt)

    print(f"Prompt: {args.prompt}")
    print(f"Selected: {result.function.name} (score={result.score:.3f})")
    print(f"All scores: {result.all_scores}")
