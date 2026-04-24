"""Function execution with error handling and retries.

Executes the selected function with extracted arguments. Handles type
validation, execution errors, and retry logic with feedback.
"""

from __future__ import annotations

import time
import traceback
from dataclasses import dataclass, field
from typing import Any, Callable

from src.function_calling.router import FunctionRouter, FunctionSpec, RoutingResult
from src.function_calling.arg_extractor import ArgumentExtractor, ExtractionResult


@dataclass
class ExecutionResult:
    """Result of function execution.

    Attributes:
        function_name: Name of the executed function.
        arguments: Arguments passed to the function.
        result: Return value from the function.
        success: Whether execution completed without error.
        error: Error message if execution failed.
        attempts: Number of execution attempts.
        latency_ms: Total execution time in milliseconds.
    """
    function_name: str = ""
    arguments: dict[str, Any] = field(default_factory=dict)
    result: Any = None
    success: bool = False
    error: str = ""
    attempts: int = 0
    latency_ms: float = 0.0


@dataclass
class ExecutorConfig:
    """Configuration for function execution.

    Attributes:
        max_retries: Maximum number of retry attempts.
        retry_delay_ms: Delay between retries in milliseconds.
        timeout_ms: Maximum execution time per attempt.
    """
    max_retries: int = 3
    retry_delay_ms: float = 100.0
    timeout_ms: float = 5000.0


class FunctionExecutor:
    """Executes functions with routing, extraction, and error handling.

    Combines the router (function selection), extractor (argument parsing),
    and execution with retry logic into a single pipeline.

    Args:
        functions: List of available function specifications.
        implementations: Map of function names to callable implementations.
        config: Execution configuration.
    """

    def __init__(
        self,
        functions: list[FunctionSpec],
        implementations: dict[str, Callable[..., Any]] | None = None,
        config: ExecutorConfig | None = None,
    ) -> None:
        self.functions = functions
        self.implementations = implementations or {}
        self.config = config or ExecutorConfig()
        self.router = FunctionRouter(functions)
        self._register_defaults()

    def _register_defaults(self) -> None:
        """Register default mock implementations for demo functions."""
        defaults: dict[str, Callable[..., Any]] = {
            "get_weather": self._mock_weather,
            "search_web": self._mock_search,
            "send_email": self._mock_email,
            "calculate": self._mock_calculate,
        }
        for name, impl in defaults.items():
            if name not in self.implementations:
                self.implementations[name] = impl

    def execute(self, prompt: str) -> ExecutionResult:
        """Execute the full function calling pipeline.

        Routes the prompt to a function, extracts arguments, and executes.

        Args:
            prompt: User's natural language prompt.

        Returns:
            ExecutionResult with the function output or error details.
        """
        start_time = time.time()
        result = ExecutionResult()

        # Step 1: Route to function
        routing = self.router.route(prompt)
        result.function_name = routing.function.name

        # Step 2: Extract arguments
        extractor = ArgumentExtractor(routing.function)
        extraction = extractor.extract(prompt)
        result.arguments = extraction.arguments

        # Step 3: Execute with retries
        for attempt in range(1, self.config.max_retries + 1):
            result.attempts = attempt

            try:
                impl = self.implementations.get(routing.function.name)
                if impl is None:
                    result.error = f"No implementation for '{routing.function.name}'"
                    result.success = False
                    break

                output = impl(**extraction.arguments)
                result.result = output
                result.success = True
                break

            except TypeError as e:
                result.error = f"Argument error: {e}"
                # Try re-extraction with feedback
                feedback = f"Error calling {routing.function.name}: {e}. "
                feedback += f"Expected parameters: {list(routing.function.parameters.keys())}"
                extraction = extractor.extract(f"{prompt}\n{feedback}")
                result.arguments = extraction.arguments

            except Exception as e:
                result.error = f"Execution error: {e}"
                if attempt < self.config.max_retries:
                    time.sleep(self.config.retry_delay_ms / 1000.0)

        elapsed = (time.time() - start_time) * 1000
        result.latency_ms = round(elapsed, 2)
        return result

    def execute_with_spec(
        self, function_name: str, arguments: dict[str, Any]
    ) -> ExecutionResult:
        """Execute a specific function with given arguments.

        Bypasses routing and extraction — useful when arguments are
        already known.

        Args:
            function_name: Name of the function to execute.
            arguments: Pre-extracted arguments.

        Returns:
            ExecutionResult with the function output.
        """
        start_time = time.time()
        result = ExecutionResult(
            function_name=function_name,
            arguments=arguments,
        )

        impl = self.implementations.get(function_name)
        if impl is None:
            result.error = f"No implementation for '{function_name}'"
            result.success = False
            result.latency_ms = round((time.time() - start_time) * 1000, 2)
            return result

        try:
            output = impl(**arguments)
            result.result = output
            result.success = True
            result.attempts = 1
        except Exception as e:
            result.error = str(e)
            result.success = False
            result.attempts = 1

        result.latency_ms = round((time.time() - start_time) * 1000, 2)
        return result

    def register(self, name: str, impl: Callable[..., Any]) -> None:
        """Register a function implementation.

        Args:
            name: Function name matching a FunctionSpec.
            impl: Callable implementation.
        """
        self.implementations[name] = impl

    # --- Mock implementations for demo ---

    @staticmethod
    def _mock_weather(city: str = "Unknown", units: str = "celsius") -> dict[str, Any]:
        """Mock weather function.

        Args:
            city: City name.
            units: Temperature units.

        Returns:
            Mock weather data.
        """
        temps = {"celsius": 22, "fahrenheit": 72}
        return {
            "city": city,
            "temperature": temps.get(units, 22),
            "units": units,
            "condition": "partly cloudy",
            "humidity": 65,
        }

    @staticmethod
    def _mock_search(query: str = "", num_results: int = 3) -> dict[str, Any]:
        """Mock web search function.

        Args:
            query: Search query.
            num_results: Number of results to return.

        Returns:
            Mock search results.
        """
        results = [
            {"title": f"Result {i+1} for '{query}'", "url": f"https://example.com/{i+1}"}
            for i in range(min(num_results, 5))
        ]
        return {"query": query, "results": results, "total": len(results)}

    @staticmethod
    def _mock_email(
        to: str = "", subject: str = "", body: str = ""
    ) -> dict[str, Any]:
        """Mock email sending function.

        Args:
            to: Recipient email.
            subject: Email subject.
            body: Email body.

        Returns:
            Mock send confirmation.
        """
        return {
            "status": "sent",
            "to": to,
            "subject": subject,
            "message_id": "msg_mock_12345",
        }

    @staticmethod
    def _mock_calculate(expression: str = "0") -> dict[str, Any]:
        """Mock calculator function.

        Args:
            expression: Mathematical expression string.

        Returns:
            Calculation result.
        """
        # Safe evaluation of simple math expressions
        allowed = set("0123456789+-*/.() ")
        if all(c in allowed for c in expression):
            try:
                value = eval(expression)  # Safe: only math chars allowed
                return {"expression": expression, "result": value}
            except Exception:
                pass
        return {"expression": expression, "result": None, "error": "Invalid expression"}


if __name__ == "__main__":
    import argparse, json
    parser = argparse.ArgumentParser(description="Function executor demo")
    parser.add_argument("--prompt", type=str, required=True)
    args = parser.parse_args()
    functions = [
        FunctionSpec(name="get_weather", description="Get current weather for a city",
                     parameters={"city": {"type": "string"}, "units": {"type": "string"}},
                     required_params={"city"}),
        FunctionSpec(name="search_web", description="Search the web for information",
                     parameters={"query": {"type": "string"}}, required_params={"query"}),
        FunctionSpec(name="calculate", description="Perform mathematical calculation",
                     parameters={"expression": {"type": "string"}}, required_params={"expression"}),
    ]
    executor = FunctionExecutor(functions)
    result = executor.execute(args.prompt)
    print(f"Function: {result.function_name}, Success: {result.success}")
    print(f"Result: {json.dumps(result.result, indent=2) if result.result else result.error}")
