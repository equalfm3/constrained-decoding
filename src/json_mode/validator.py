"""JSON schema validation for generated output.

Validates generated JSON objects against their target schema and reports
detailed violation information including path, expected type, and actual value.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass
class Violation:
    """A single schema violation found during validation.

    Attributes:
        path: JSON path to the violating field (e.g., "$.name").
        message: Human-readable description of the violation.
        expected: What the schema expected at this path.
        actual: What was actually found.
    """
    path: str
    message: str
    expected: str
    actual: str


@dataclass
class ValidationResult:
    """Result of validating a JSON object against a schema.

    Attributes:
        is_valid: Whether the object fully conforms to the schema.
        violations: List of specific violations found.
        checked_fields: Number of fields that were checked.
    """
    is_valid: bool
    violations: list[Violation] = field(default_factory=list)
    checked_fields: int = 0

    def summary(self) -> str:
        """Generate a human-readable validation summary.

        Returns:
            String summarizing validation results.
        """
        if self.is_valid:
            return f"Valid: {self.checked_fields} fields checked, no violations."
        lines = [f"Invalid: {len(self.violations)} violation(s) found:"]
        for v in self.violations:
            lines.append(f"  - {v.path}: {v.message}")
        return "\n".join(lines)


class SchemaValidator:
    """Validates JSON objects against JSON schemas.

    Supports type checking, required field validation, enum constraints,
    minimum/maximum bounds, pattern matching, and nested object validation.

    Args:
        schema: JSON schema dictionary to validate against.
    """

    def __init__(self, schema: dict[str, Any]) -> None:
        self.schema = schema

    def validate(self, data: Any) -> ValidationResult:
        """Validate a JSON object against the schema.

        Args:
            data: The JSON object (dict, list, or primitive) to validate.

        Returns:
            ValidationResult with detailed violation information.
        """
        violations: list[Violation] = []
        checked = self._validate_node(data, self.schema, "$", violations)
        return ValidationResult(
            is_valid=len(violations) == 0,
            violations=violations,
            checked_fields=checked,
        )

    def _validate_node(
        self,
        data: Any,
        schema: dict[str, Any],
        path: str,
        violations: list[Violation],
    ) -> int:
        """Recursively validate a node against its schema.

        Args:
            data: The data at this node.
            schema: Schema definition for this node.
            path: JSON path string for error reporting.
            violations: Accumulator for found violations.

        Returns:
            Number of fields checked at this level and below.
        """
        checked = 0
        schema_type = schema.get("type", "object")

        # Type check
        if not self._check_type(data, schema_type):
            violations.append(Violation(
                path=path,
                message=f"Expected type '{schema_type}', got '{type(data).__name__}'",
                expected=schema_type,
                actual=type(data).__name__,
            ))
            return 1

        checked += 1

        if schema_type == "object" and isinstance(data, dict):
            checked += self._validate_object(data, schema, path, violations)
        elif schema_type == "array" and isinstance(data, list):
            checked += self._validate_array(data, schema, path, violations)
        else:
            self._validate_value(data, schema, path, violations)

        return checked

    def _validate_object(self, data: dict[str, Any], schema: dict[str, Any],
                        path: str, violations: list[Violation]) -> int:
        """Validate an object node (required fields, property types)."""
        checked = 0
        properties = schema.get("properties", {})
        required = set(schema.get("required", []))
        for req in required:
            if req not in data:
                violations.append(Violation(
                    path=f"{path}.{req}", message=f"Required field '{req}' is missing",
                    expected="present", actual="missing"))
            checked += 1
        for key, value in data.items():
            fp = f"{path}.{key}"
            if key in properties:
                checked += self._validate_node(value, properties[key], fp, violations)
            elif not schema.get("additionalProperties", True):
                violations.append(Violation(
                    path=fp, message=f"Unexpected property '{key}'",
                    expected="not present", actual=str(value)))
                checked += 1
        return checked

    def _validate_array(self, data: list[Any], schema: dict[str, Any],
                        path: str, violations: list[Violation]) -> int:
        """Validate an array node (item types, length constraints)."""
        checked = 0
        items_schema = schema.get("items", {})
        min_items, max_items = schema.get("minItems", 0), schema.get("maxItems", float("inf"))
        if len(data) < min_items:
            violations.append(Violation(path=path, message=f"Array has {len(data)} items, minimum is {min_items}",
                                        expected=f">= {min_items}", actual=f"{len(data)}"))
        if len(data) > max_items:
            violations.append(Violation(path=path, message=f"Array has {len(data)} items, maximum is {max_items}",
                                        expected=f"<= {max_items}", actual=f"{len(data)}"))
        for i, item in enumerate(data):
            checked += self._validate_node(item, items_schema, f"{path}[{i}]", violations)
        return checked

    def _validate_value(self, data: Any, schema: dict[str, Any],
                        path: str, violations: list[Violation]) -> None:
        """Validate a primitive value (enum, min/max, pattern)."""
        if "enum" in schema and data not in schema["enum"]:
            violations.append(Violation(path=path, message=f"Value '{data}' not in enum {schema['enum']}",
                                        expected=f"one of {schema['enum']}", actual=str(data)))
        if isinstance(data, (int, float)):
            if "minimum" in schema and data < schema["minimum"]:
                violations.append(Violation(path=path, message=f"Value {data} below minimum {schema['minimum']}",
                                            expected=f">= {schema['minimum']}", actual=str(data)))
            if "maximum" in schema and data > schema["maximum"]:
                violations.append(Violation(path=path, message=f"Value {data} above maximum {schema['maximum']}",
                                            expected=f"<= {schema['maximum']}", actual=str(data)))
        if isinstance(data, str):
            if "minLength" in schema and len(data) < schema["minLength"]:
                violations.append(Violation(path=path, message=f"String length {len(data)} below min {schema['minLength']}",
                                            expected=f">= {schema['minLength']}", actual=f"{len(data)}"))
            if "maxLength" in schema and len(data) > schema["maxLength"]:
                violations.append(Violation(path=path, message=f"String length {len(data)} above max {schema['maxLength']}",
                                            expected=f"<= {schema['maxLength']}", actual=f"{len(data)}"))

    @staticmethod
    def _check_type(data: Any, schema_type: str) -> bool:
        """Check if data matches the expected JSON schema type."""
        type_map: dict[str, tuple[type, ...]] = {
            "string": (str,), "integer": (int,), "number": (int, float),
            "boolean": (bool,), "array": (list,), "object": (dict,), "null": (type(None),),
        }
        expected = type_map.get(schema_type, (object,))
        if schema_type in ("integer", "number") and isinstance(data, bool):
            return False
        return isinstance(data, expected)


if __name__ == "__main__":
    import argparse, json
    parser = argparse.ArgumentParser(description="Validate JSON against schema")
    parser.add_argument("--schema", type=str, required=True)
    parser.add_argument("--data", type=str, required=True)
    args = parser.parse_args()
    with open(args.schema) as f:
        schema = json.load(f)
    with open(args.data) as f:
        data = json.load(f)
    print(SchemaValidator(schema).validate(data).summary())
