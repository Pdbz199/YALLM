"""Assertion evaluation for `yallm test`."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Iterable

from jsonschema import ValidationError as JsonSchemaValidationError
from jsonschema import validate as validate_json_schema

from yallm.errors import AssertionEvaluationError
from yallm.spec import AssertionSpec


@dataclass
class AssertionResult:
    """Result of evaluating one assertion against workflow output."""

    spec: AssertionSpec
    passed: bool
    message: str | None = None


class _PathResolutionError(Exception):
    """Raised when an assertion path cannot be resolved in the model output."""


def evaluate_assertions(
    output: Any,
    assertions: Iterable[AssertionSpec],
    default_schema: dict[str, Any] | None = None,
) -> list[AssertionResult]:
    """Evaluate every assertion declared by a test case."""
    results: list[AssertionResult] = []
    for spec in assertions:
        results.append(_evaluate_assertion(output, spec, default_schema))
    return results


def _evaluate_assertion(
    output: Any,
    spec: AssertionSpec,
    default_schema: dict[str, Any] | None,
) -> AssertionResult:
    """Evaluate one assertion against the provided output value."""
    if spec.path:
        try:
            subject = _resolve_path(output, spec.path)
        except _PathResolutionError as exc:
            return AssertionResult(spec=spec, passed=False, message=str(exc))
    else:
        subject = output
    location = f'path "{spec.path}"' if spec.path else "output"

    if spec.type == "contains":
        expected = _require_value(spec)
        actual_text = _as_text(subject)
        if expected in actual_text:
            return AssertionResult(spec=spec, passed=True)
        return AssertionResult(
            spec=spec,
            passed=False,
            message=f'Expected {location} to contain "{expected}".',
        )

    if spec.type == "not_contains":
        expected = _require_value(spec)
        actual_text = _as_text(subject)
        if expected not in actual_text:
            return AssertionResult(spec=spec, passed=True)
        return AssertionResult(
            spec=spec,
            passed=False,
            message=f'Expected {location} not to contain "{expected}".',
        )

    if spec.type == "regex":
        pattern = _require_value(spec)
        actual_text = _as_text(subject)
        if re.search(str(pattern), actual_text):
            return AssertionResult(spec=spec, passed=True)
        return AssertionResult(
            spec=spec,
            passed=False,
            message=f'Expected {location} to match regex "{pattern}".',
        )

    if spec.type == "max_words":
        limit = int(_require_value(spec))
        count = _word_count(_as_text(subject))
        if count <= limit:
            return AssertionResult(spec=spec, passed=True)
        return AssertionResult(
            spec=spec,
            passed=False,
            message=f"Expected {location} to contain at most {limit} words, got {count}.",
        )

    if spec.type == "min_words":
        minimum = int(_require_value(spec))
        count = _word_count(_as_text(subject))
        if count >= minimum:
            return AssertionResult(spec=spec, passed=True)
        return AssertionResult(
            spec=spec,
            passed=False,
            message=f"Expected {location} to contain at least {minimum} words, got {count}.",
        )

    if spec.type == "json_schema":
        schema = spec.value or default_schema
        if not isinstance(schema, dict):
            raise AssertionEvaluationError(
                'Assertion type "json_schema" requires a schema.'
            )
        try:
            validate_json_schema(subject, schema)
        except JsonSchemaValidationError as exc:
            return AssertionResult(
                spec=spec,
                passed=False,
                message=f"Expected {location} to match the JSON schema: {exc.message}",
            )
        return AssertionResult(spec=spec, passed=True)

    if spec.type == "array_length":
        expected_length = int(_require_value(spec))
        if not hasattr(subject, "__len__"):
            return AssertionResult(
                spec=spec,
                passed=False,
                message=f"Expected {location} to have length {expected_length}.",
            )
        actual_length = len(subject)
        if actual_length == expected_length:
            return AssertionResult(spec=spec, passed=True)
        return AssertionResult(
            spec=spec,
            passed=False,
            message=f"Expected {location} to have length {expected_length}, got {actual_length}.",
        )

    if spec.type == "equals":
        expected = _require_value(spec)
        if subject == expected:
            return AssertionResult(spec=spec, passed=True)
        return AssertionResult(
            spec=spec,
            passed=False,
            message=f"Expected {location} to equal {expected!r}, got {subject!r}.",
        )

    if spec.type == "not_empty":
        if _is_non_empty(subject):
            return AssertionResult(spec=spec, passed=True)
        return AssertionResult(
            spec=spec,
            passed=False,
            message=f"Expected {location} to be non-empty.",
        )

    raise AssertionEvaluationError(f'Unsupported assertion type: "{spec.type}"')


def _resolve_path(value: Any, path: str) -> Any:
    """Resolve a dotted path into nested dict/list output."""
    current = value
    for part in path.split("."):
        if isinstance(current, dict):
            if part not in current:
                raise _PathResolutionError(f'Path "{path}" was not found in output.')
            current = current[part]
            continue

        if isinstance(current, list):
            if not part.isdigit():
                raise _PathResolutionError(
                    f'Path "{path}" is invalid for list output.'
                )
            index = int(part)
            if index >= len(current):
                raise _PathResolutionError(f'Path "{path}" was not found in output.')
            current = current[index]
            continue

        raise _PathResolutionError(f'Path "{path}" was not found in output.')

    return current


def _require_value(spec: AssertionSpec) -> Any:
    """Return an assertion value or raise if the assertion was misconfigured."""
    if spec.value is None:
        raise AssertionEvaluationError(
            f'Assertion type "{spec.type}" requires a value.'
        )
    return spec.value


def _as_text(value: Any) -> str:
    """Normalize arbitrary values into text for string-based assertions."""
    if isinstance(value, str):
        return value
    return str(value)


def _word_count(value: str) -> int:
    """Count non-empty whitespace-separated tokens in a string."""
    return len([token for token in value.split() if token])


def _is_non_empty(value: Any) -> bool:
    """Apply YALLM's notion of emptiness across common JSON value types."""
    if value is None:
        return False
    if isinstance(value, str):
        return bool(value.strip())
    if isinstance(value, (list, tuple, dict, set)):
        return bool(value)
    return True
