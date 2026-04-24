"""Argument extraction from LLM output.

Parses structured or semi-structured LLM output into typed function
arguments. Handles JSON extraction, key-value parsing, and type coercion
based on function parameter specifications.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Any

from src.function_calling.router import FunctionSpec


@dataclass
class ExtractionResult:
    """Result of argument extraction.

    Attributes:
        arguments: Extracted and typed arguments.
        raw_text: Original text that was parsed.
        missing_params: Required parameters that could not be extracted.
        type_errors: Parameters with type coercion failures.
        success: Whether all required parameters were extracted.
    """
    arguments: dict[str, Any] = field(default_factory=dict)
    raw_text: str = ""
    missing_params: list[str] = field(default_factory=list)
    type_errors: list[str] = field(default_factory=list)
    success: bool = False


class ArgumentExtractor:
    """Extracts typed function arguments from text.

    Tries multiple extraction strategies in order: JSON parsing,
    key-value pair extraction, and positional extraction. Validates
    extracted values against the function's parameter types.

    Args:
        function_spec: The function whose arguments we're extracting.
    """

    def __init__(self, function_spec: FunctionSpec) -> None:
        self.spec = function_spec

    def extract(self, text: str) -> ExtractionResult:
        """Extract arguments from text using multiple strategies.

        Tries JSON extraction first, then key-value parsing, then
        heuristic extraction. Returns the first successful result.

        Args:
            text: LLM output text to parse.

        Returns:
            ExtractionResult with extracted arguments and metadata.
        """
        result = ExtractionResult(raw_text=text)

        # Strategy 1: Try JSON extraction
        json_args = self._extract_json(text)
        if json_args is not None:
            result.arguments = json_args
            self._validate_and_coerce(result)
            return result

        # Strategy 2: Try key-value extraction
        kv_args = self._extract_key_value(text)
        if kv_args:
            result.arguments = kv_args
            self._validate_and_coerce(result)
            return result

        # Strategy 3: Heuristic extraction from natural language
        heuristic_args = self._extract_heuristic(text)
        if heuristic_args:
            result.arguments = heuristic_args
            self._validate_and_coerce(result)
            return result

        # All strategies failed
        result.missing_params = list(self.spec.required_params)
        result.success = False
        return result

    def _extract_json(self, text: str) -> dict[str, Any] | None:
        """Try to extract arguments from JSON in the text.

        Args:
            text: Text potentially containing JSON.

        Returns:
            Extracted dictionary or None if no valid JSON found.
        """
        # Try the whole text as JSON
        try:
            data = json.loads(text.strip())
            if isinstance(data, dict):
                return data
        except json.JSONDecodeError:
            pass

        # Try to find JSON object in the text
        json_pattern = re.compile(r"\{[^{}]*\}")
        matches = json_pattern.findall(text)
        for match in matches:
            try:
                data = json.loads(match)
                if isinstance(data, dict):
                    return data
            except json.JSONDecodeError:
                continue

        return None

    def _extract_key_value(self, text: str) -> dict[str, Any]:
        """Extract arguments from key=value or key: value patterns.

        Args:
            text: Text with key-value pairs.

        Returns:
            Dictionary of extracted key-value pairs.
        """
        args: dict[str, Any] = {}

        # Pattern: key=value or key: value
        patterns = [
            re.compile(r"(\w+)\s*=\s*[\"']([^\"']+)[\"']"),  # key="value"
            re.compile(r"(\w+)\s*=\s*(\S+)"),                 # key=value
            re.compile(r"(\w+)\s*:\s*[\"']([^\"']+)[\"']"),   # key: "value"
            re.compile(r"(\w+)\s*:\s*(\S+)"),                 # key: value
        ]

        param_names = set(self.spec.parameters.keys())

        for pattern in patterns:
            for match in pattern.finditer(text):
                key = match.group(1).lower()
                value = match.group(2)
                # Match against known parameter names
                for param_name in param_names:
                    if key == param_name.lower() or key in param_name.lower():
                        args[param_name] = value
                        break

        return args

    def _extract_heuristic(self, text: str) -> dict[str, Any]:
        """Extract arguments using heuristic pattern matching.

        Looks for quoted strings, numbers, and known patterns (emails,
        URLs) and maps them to function parameters by type.

        Args:
            text: Natural language text.

        Returns:
            Dictionary of heuristically extracted arguments.
        """
        args: dict[str, Any] = {}
        text_lower = text.lower()

        # Extract quoted strings
        quoted = re.findall(r'["\']([^"\']+)["\']', text)

        # Extract numbers
        numbers = re.findall(r"\b(\d+(?:\.\d+)?)\b", text)

        # Map to parameters by type
        string_params: list[str] = []
        number_params: list[str] = []

        for name, info in self.spec.parameters.items():
            param_type = info.get("type", "string")
            if param_type == "string":
                string_params.append(name)
            elif param_type in ("integer", "number"):
                number_params.append(name)

        # Assign quoted strings to string parameters
        for i, param in enumerate(string_params):
            if i < len(quoted):
                args[param] = quoted[i]
            elif param not in args:
                # Try to find the value in the text near the param name
                value = self._find_near_keyword(text_lower, param)
                if value:
                    args[param] = value

        # Assign numbers to number parameters
        for i, param in enumerate(number_params):
            if i < len(numbers):
                args[param] = numbers[i]

        return args

    def _find_near_keyword(self, text: str, keyword: str) -> str | None:
        """Find a value near a keyword in the text.

        Args:
            text: Lowercase text to search.
            keyword: Parameter name to look for.

        Returns:
            Extracted value string or None.
        """
        # Look for "keyword word" or "keyword is word" patterns
        patterns = [
            re.compile(rf"{keyword}\s+(?:is\s+)?(\w+(?:\s+\w+)?)"),
            re.compile(rf"(\w+(?:\s+\w+)?)\s+{keyword}"),
        ]
        for pattern in patterns:
            match = pattern.search(text)
            if match:
                return match.group(1).strip()
        return None

    def _validate_and_coerce(self, result: ExtractionResult) -> None:
        """Validate and type-coerce extracted arguments.

        Checks required parameters are present and coerces values to
        their expected types. Updates the result in place.

        Args:
            result: ExtractionResult to validate and update.
        """
        coerced: dict[str, Any] = {}

        for name, info in self.spec.parameters.items():
            expected_type = info.get("type", "string")

            if name in result.arguments:
                value = result.arguments[name]
                coerced_value = self._coerce_type(value, expected_type)
                if coerced_value is not None:
                    coerced[name] = coerced_value
                else:
                    result.type_errors.append(
                        f"Cannot coerce '{value}' to {expected_type} for '{name}'"
                    )
                    coerced[name] = value  # Keep original
            elif name in self.spec.required_params:
                result.missing_params.append(name)

        result.arguments = coerced
        result.success = (
            len(result.missing_params) == 0 and len(result.type_errors) == 0
        )

    @staticmethod
    def _coerce_type(value: Any, target_type: str) -> Any | None:
        """Coerce a value to the target type.

        Args:
            value: Value to coerce.
            target_type: Target JSON schema type.

        Returns:
            Coerced value or None if coercion fails.
        """
        try:
            if target_type == "string":
                return str(value)
            if target_type == "integer":
                return int(float(str(value)))
            if target_type == "number":
                return float(str(value))
            if target_type == "boolean":
                if isinstance(value, bool):
                    return value
                return str(value).lower() in ("true", "1", "yes")
            if target_type == "array":
                if isinstance(value, list):
                    return value
                return [value]
            return value
        except (ValueError, TypeError):
            return None


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Argument extractor demo")
    parser.add_argument("--text", type=str, required=True)
    args = parser.parse_args()
    spec = FunctionSpec(name="get_weather", description="Get weather for a city",
                        parameters={"city": {"type": "string"}, "units": {"type": "string"}},
                        required_params={"city"})
    result = ArgumentExtractor(spec).extract(args.text)
    print(f"Success: {result.success}, Arguments: {result.arguments}")
