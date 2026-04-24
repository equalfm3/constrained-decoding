"""JSON schema enforcement for constrained decoding.

Parses a JSON schema and tracks generation state to compute which tokens
are valid at each decoding step. Handles object structure, required fields,
type constraints, and enum restrictions.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from enum import Enum, auto
from typing import Any


class GenerationPhase(Enum):
    """Tracks where we are in JSON structure generation."""
    OBJECT_START = auto()       # Expecting {
    KEY = auto()                # Expecting a property key
    COLON = auto()              # Expecting :
    VALUE = auto()              # Expecting a value (type-dependent)
    STRING_VALUE = auto()       # Inside a string value
    NUMBER_VALUE = auto()       # Inside a number value
    BOOL_VALUE = auto()         # Expecting true/false
    ARRAY_START = auto()        # Expecting [
    ARRAY_VALUE = auto()        # Inside array element
    ARRAY_SEPARATOR = auto()    # Expecting , or ]
    FIELD_SEPARATOR = auto()    # Expecting , or }
    OBJECT_END = auto()         # Expecting }
    COMPLETE = auto()           # Generation finished


@dataclass
class SchemaState:
    """Mutable state tracking progress through JSON generation.

    Attributes:
        phase: Current generation phase.
        current_key: Property key being generated.
        remaining_required: Required fields not yet emitted.
        emitted_keys: Fields already generated.
        depth: Nesting depth for nested objects.
        schema: The JSON schema being enforced.
        array_count: Number of elements in current array.
    """
    phase: GenerationPhase = GenerationPhase.OBJECT_START
    current_key: str | None = None
    remaining_required: set[str] = field(default_factory=set)
    emitted_keys: set[str] = field(default_factory=set)
    depth: int = 0
    schema: dict[str, Any] = field(default_factory=dict)
    array_count: int = 0


class SchemaEnforcer:
    """Enforces JSON schema constraints during token-by-token generation.

    Parses a JSON schema and provides methods to compute valid tokens
    at each generation step based on the current state.

    Args:
        schema: JSON schema dictionary defining the expected structure.
    """

    def __init__(self, schema: dict[str, Any]) -> None:
        self.schema = schema
        self.properties: dict[str, dict[str, Any]] = schema.get("properties", {})
        self.required: set[str] = set(schema.get("required", []))
        self.all_keys: list[str] = list(self.properties.keys())

    @classmethod
    def from_file(cls, path: str) -> SchemaEnforcer:
        """Load schema from a JSON file.

        Args:
            path: Path to the JSON schema file.

        Returns:
            SchemaEnforcer instance configured with the loaded schema.
        """
        with open(path, "r") as f:
            schema = json.load(f)
        return cls(schema)

    def initial_state(self) -> SchemaState:
        """Create the initial generation state.

        Returns:
            Fresh SchemaState ready for generation start.
        """
        return SchemaState(
            phase=GenerationPhase.OBJECT_START,
            remaining_required=set(self.required),
            schema=self.schema,
        )

    def get_valid_tokens(self, state: SchemaState) -> list[str]:
        """Compute the set of valid next tokens given current state.

        Args:
            state: Current generation state.

        Returns:
            List of string tokens that are valid at this position.
        """
        phase = state.phase

        if phase == GenerationPhase.OBJECT_START:
            return ["{"]

        if phase == GenerationPhase.KEY:
            available = [k for k in self.all_keys if k not in state.emitted_keys]
            return [f'"{k}"' for k in available] if available else ["}"]

        if phase == GenerationPhase.COLON:
            return [":"]

        if phase == GenerationPhase.VALUE:
            return self._valid_value_tokens(state)

        if phase == GenerationPhase.STRING_VALUE:
            prop = self.properties.get(state.current_key or "", {})
            if "enum" in prop:
                return [f'"{v}"' for v in prop["enum"]]
            return ["<string>"]

        if phase == GenerationPhase.NUMBER_VALUE:
            prop = self.properties.get(state.current_key or "", {})
            minimum = prop.get("minimum", 0)
            maximum = prop.get("maximum", 999)
            return [str(i) for i in range(int(minimum), int(maximum) + 1)]

        if phase == GenerationPhase.BOOL_VALUE:
            return ["true", "false"]

        if phase == GenerationPhase.ARRAY_START:
            return ["["]

        if phase == GenerationPhase.ARRAY_VALUE:
            prop = self.properties.get(state.current_key or "", {})
            items_type = prop.get("items", {}).get("type", "string")
            if items_type == "string":
                return ["<string>"]
            if items_type in ("number", "integer"):
                return ["<number>"]
            return ["<value>"]

        if phase == GenerationPhase.ARRAY_SEPARATOR:
            return [",", "]"]

        if phase == GenerationPhase.FIELD_SEPARATOR:
            if state.remaining_required:
                return [","]
            remaining_optional = [
                k for k in self.all_keys if k not in state.emitted_keys
            ]
            if remaining_optional:
                return [",", "}"]
            return ["}"]

        if phase == GenerationPhase.OBJECT_END:
            return ["}"]

        if phase == GenerationPhase.COMPLETE:
            return []

        return []

    def _valid_value_tokens(self, state: SchemaState) -> list[str]:
        """Determine valid value tokens based on property type.

        Args:
            state: Current generation state with current_key set.

        Returns:
            List of valid value start tokens.
        """
        prop = self.properties.get(state.current_key or "", {})
        prop_type = prop.get("type", "string")

        if prop_type == "string":
            if "enum" in prop:
                return [f'"{v}"' for v in prop["enum"]]
            return ['"']
        if prop_type in ("number", "integer"):
            return [str(d) for d in range(10)] + ["-"]
        if prop_type == "boolean":
            return ["true", "false"]
        if prop_type == "array":
            return ["["]
        if prop_type == "object":
            return ["{"]
        return ['"']

    def advance(self, state: SchemaState, token: str) -> SchemaState:
        """Advance the generation state after emitting a token.

        Args:
            state: Current state before the token.
            token: The token that was just emitted.

        Returns:
            Updated SchemaState reflecting the new position.
        """
        phase = state.phase

        if phase == GenerationPhase.OBJECT_START and token == "{":
            state.phase = GenerationPhase.KEY
            state.depth += 1

        elif phase == GenerationPhase.KEY:
            key = token.strip('"')
            state.current_key = key
            state.emitted_keys.add(key)
            state.remaining_required.discard(key)
            state.phase = GenerationPhase.COLON

        elif phase == GenerationPhase.COLON and token == ":":
            prop = self.properties.get(state.current_key or "", {})
            prop_type = prop.get("type", "string")
            if prop_type == "string":
                state.phase = GenerationPhase.STRING_VALUE
            elif prop_type in ("number", "integer"):
                state.phase = GenerationPhase.NUMBER_VALUE
            elif prop_type == "boolean":
                state.phase = GenerationPhase.BOOL_VALUE
            elif prop_type == "array":
                state.phase = GenerationPhase.ARRAY_START
            elif prop_type == "object":
                state.phase = GenerationPhase.OBJECT_START
            else:
                state.phase = GenerationPhase.STRING_VALUE

        elif phase in (
            GenerationPhase.STRING_VALUE,
            GenerationPhase.NUMBER_VALUE,
            GenerationPhase.BOOL_VALUE,
        ):
            state.phase = GenerationPhase.FIELD_SEPARATOR

        elif phase == GenerationPhase.ARRAY_START and token == "[":
            state.phase = GenerationPhase.ARRAY_VALUE
            state.array_count = 0

        elif phase == GenerationPhase.ARRAY_VALUE:
            state.array_count += 1
            state.phase = GenerationPhase.ARRAY_SEPARATOR

        elif phase == GenerationPhase.ARRAY_SEPARATOR:
            if token == ",":
                state.phase = GenerationPhase.ARRAY_VALUE
            elif token == "]":
                state.phase = GenerationPhase.FIELD_SEPARATOR

        elif phase == GenerationPhase.FIELD_SEPARATOR:
            if token == ",":
                state.phase = GenerationPhase.KEY
            elif token == "}":
                state.depth -= 1
                if state.depth <= 0:
                    state.phase = GenerationPhase.COMPLETE
                else:
                    state.phase = GenerationPhase.FIELD_SEPARATOR

        elif phase == GenerationPhase.OBJECT_END and token == "}":
            state.depth -= 1
            state.phase = GenerationPhase.COMPLETE

        return state


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="JSON Schema Enforcer demo")
    parser.add_argument("--schema", type=str, required=True, help="Path to JSON schema")
    args = parser.parse_args()

    enforcer = SchemaEnforcer.from_file(args.schema)
    state = enforcer.initial_state()

    print(f"Schema properties: {list(enforcer.properties.keys())}")
    print(f"Required fields: {enforcer.required}")
    print(f"Initial valid tokens: {enforcer.get_valid_tokens(state)}")

    # Walk through a few steps
    for token in ["{", f'"{enforcer.all_keys[0]}"', ":"]:
        state = enforcer.advance(state, token)
        valid = enforcer.get_valid_tokens(state)
        print(f"After '{token}': phase={state.phase.name}, valid={valid[:5]}...")
