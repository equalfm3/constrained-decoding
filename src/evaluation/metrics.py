"""Constraint satisfaction metrics for structured generation.

Measures how well constrained decoding enforces output validity across
different modes: JSON schema, grammar, regex, and function calling.
Reports satisfaction rate, latency overhead, and failure analysis.
"""

from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass, field
from typing import Any


@dataclass
class MetricsResult:
    """Aggregated metrics from an evaluation run.

    Attributes:
        mode: Evaluation mode (json, grammar, regex, function_calling).
        total_samples: Number of samples generated.
        valid_count: Number of samples that passed validation.
        satisfaction_rate: Fraction of valid samples (0 to 1).
        avg_latency_ms: Average generation latency in milliseconds.
        max_latency_ms: Maximum generation latency.
        min_latency_ms: Minimum generation latency.
        retry_count: Total number of retries across all samples.
        retry_rate: Average retries per sample.
        failure_reasons: Categorized failure reasons with counts.
    """
    mode: str = ""
    total_samples: int = 0
    valid_count: int = 0
    satisfaction_rate: float = 0.0
    avg_latency_ms: float = 0.0
    max_latency_ms: float = 0.0
    min_latency_ms: float = float("inf")
    retry_count: int = 0
    retry_rate: float = 0.0
    failure_reasons: dict[str, int] = field(default_factory=dict)

    def summary(self) -> str:
        """Generate a human-readable metrics summary.

        Returns:
            Formatted string with all metrics.
        """
        lines = [
            f"=== {self.mode.upper()} Evaluation ===",
            f"Samples: {self.total_samples}",
            f"Valid: {self.valid_count}/{self.total_samples} "
            f"({self.satisfaction_rate:.1%})",
            f"Latency: avg={self.avg_latency_ms:.1f}ms, "
            f"min={self.min_latency_ms:.1f}ms, max={self.max_latency_ms:.1f}ms",
            f"Retries: {self.retry_count} total ({self.retry_rate:.2f}/sample)",
        ]
        if self.failure_reasons:
            lines.append("Failure reasons:")
            for reason, count in sorted(
                self.failure_reasons.items(), key=lambda x: -x[1]
            ):
                lines.append(f"  {reason}: {count}")
        return "\n".join(lines)


class ConstraintMetrics:
    """Evaluates constraint satisfaction across generation modes.

    Runs generation pipelines and measures validity, latency, and
    failure characteristics.
    """

    def evaluate_json(
        self,
        schema_path: str,
        num_samples: int = 20,
        seed: int = 42,
    ) -> MetricsResult:
        """Evaluate JSON schema constraint satisfaction.

        Args:
            schema_path: Path to the JSON schema file.
            num_samples: Number of samples to generate and validate.
            seed: Random seed for reproducibility.

        Returns:
            MetricsResult with JSON-mode evaluation metrics.
        """
        from src.json_mode.schema_enforcer import SchemaEnforcer
        from src.json_mode.generator import SchemaGuidedGenerator, GenerationConfig
        from src.json_mode.validator import SchemaValidator

        enforcer = SchemaEnforcer.from_file(schema_path)
        with open(schema_path) as f:
            schema = json.load(f)
        validator = SchemaValidator(schema)

        result = MetricsResult(mode="json", total_samples=num_samples)
        latencies: list[float] = []

        for i in range(num_samples):
            config = GenerationConfig(seed=seed + i)
            generator = SchemaGuidedGenerator(enforcer, config)

            start = time.time()
            output = generator.generate()
            elapsed = (time.time() - start) * 1000
            latencies.append(elapsed)

            validation = validator.validate(output)
            if validation.is_valid:
                result.valid_count += 1
            else:
                for v in validation.violations:
                    reason = v.message.split(",")[0]
                    result.failure_reasons[reason] = (
                        result.failure_reasons.get(reason, 0) + 1
                    )

        self._compute_latency_stats(result, latencies)
        result.satisfaction_rate = (
            result.valid_count / result.total_samples
            if result.total_samples > 0
            else 0.0
        )
        return result

    def evaluate_regex(
        self,
        pattern: str,
        num_samples: int = 20,
        seed: int = 42,
    ) -> MetricsResult:
        """Evaluate regex constraint satisfaction.

        Args:
            pattern: Regex pattern to enforce.
            num_samples: Number of samples to generate.
            seed: Random seed.

        Returns:
            MetricsResult with regex evaluation metrics.
        """
        from src.regex.constrained import RegexConstrainedGenerator, RegexGenConfig

        result = MetricsResult(mode="regex", total_samples=num_samples)
        latencies: list[float] = []

        for i in range(num_samples):
            config = RegexGenConfig(seed=seed + i)
            gen = RegexConstrainedGenerator(pattern, config)

            start = time.time()
            output = gen.generate()
            elapsed = (time.time() - start) * 1000
            latencies.append(elapsed)

            if gen.validate(output):
                result.valid_count += 1
            else:
                result.failure_reasons["pattern_mismatch"] = (
                    result.failure_reasons.get("pattern_mismatch", 0) + 1
                )

        self._compute_latency_stats(result, latencies)
        result.satisfaction_rate = (
            result.valid_count / result.total_samples
            if result.total_samples > 0
            else 0.0
        )
        return result

    def evaluate_function_calling(
        self,
        prompts: list[str] | None = None,
        seed: int = 42,
    ) -> MetricsResult:
        """Evaluate function calling accuracy.

        Args:
            prompts: List of test prompts. Uses defaults if None.
            seed: Random seed.

        Returns:
            MetricsResult with function calling evaluation metrics.
        """
        from src.function_calling.router import FunctionSpec
        from src.function_calling.executor import FunctionExecutor

        if prompts is None:
            prompts = [
                "What is the weather in Seattle?",
                "Search for Python tutorials",
                "Send an email to [email] about the meeting",
                "Calculate 15 * 23 + 7",
                "What's the temperature in Tokyo in fahrenheit?",
                "Find information about machine learning",
                "Email [email] with subject 'Hello'",
                "Compute 100 / 4",
            ]

        functions = [
            FunctionSpec(
                name="get_weather",
                description="Get current weather for a city",
                parameters={"city": {"type": "string"}, "units": {"type": "string"}},
                required_params={"city"},
            ),
            FunctionSpec(
                name="search_web",
                description="Search the web for information",
                parameters={"query": {"type": "string"}},
                required_params={"query"},
            ),
            FunctionSpec(
                name="send_email",
                description="Send an email message",
                parameters={
                    "to": {"type": "string"},
                    "subject": {"type": "string"},
                    "body": {"type": "string"},
                },
                required_params={"to"},
            ),
            FunctionSpec(
                name="calculate",
                description="Perform mathematical calculation",
                parameters={"expression": {"type": "string"}},
                required_params={"expression"},
            ),
        ]

        executor = FunctionExecutor(functions)
        result = MetricsResult(
            mode="function_calling", total_samples=len(prompts)
        )
        latencies: list[float] = []

        for prompt in prompts:
            start = time.time()
            exec_result = executor.execute(prompt)
            elapsed = (time.time() - start) * 1000
            latencies.append(elapsed)

            if exec_result.success:
                result.valid_count += 1
            else:
                reason = exec_result.error.split(":")[0] if exec_result.error else "unknown"
                result.failure_reasons[reason] = (
                    result.failure_reasons.get(reason, 0) + 1
                )
            result.retry_count += max(0, exec_result.attempts - 1)

        self._compute_latency_stats(result, latencies)
        result.satisfaction_rate = (
            result.valid_count / result.total_samples
            if result.total_samples > 0
            else 0.0
        )
        result.retry_rate = (
            result.retry_count / result.total_samples
            if result.total_samples > 0
            else 0.0
        )
        return result

    @staticmethod
    def _compute_latency_stats(result: MetricsResult, latencies: list[float]) -> None:
        """Compute latency statistics from measurements."""
        if latencies:
            result.avg_latency_ms = sum(latencies) / len(latencies)
            result.max_latency_ms = max(latencies)
            result.min_latency_ms = min(latencies)
        else:
            result.min_latency_ms = 0.0


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Evaluate constrained decoding")
    parser.add_argument("--mode", type=str, choices=["json", "regex", "function_calling", "all"], default="all")
    parser.add_argument("--schema", type=str, default=None)
    parser.add_argument("--pattern", type=str, default=None)
    parser.add_argument("--num-samples", type=int, default=20)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    metrics = ConstraintMetrics()
    if args.mode in ("json", "all") and args.schema:
        print(metrics.evaluate_json(args.schema, args.num_samples, args.seed).summary(), "\n")
    if args.mode in ("regex", "all"):
        print(metrics.evaluate_regex(args.pattern or r"\d{3}-\d{3}-\d{4}", args.num_samples, args.seed).summary(), "\n")
    if args.mode in ("function_calling", "all"):
        print(metrics.evaluate_function_calling(seed=args.seed).summary())
