"""Model output parsing and validation."""

from __future__ import annotations

import json
import re
from typing import Any

from jsonschema import ValidationError as JsonSchemaValidationError
from jsonschema import validate as validate_json_schema

from yallm.errors import OutputValidationError
from yallm.spec import OutputConfig


def parse_output(raw_output: str, output_config: OutputConfig | None) -> Any:
    """Parse provider text into the workflow's declared output format."""
    if output_config is None or output_config.format in {"text", "markdown"}:
        return raw_output.strip()

    if output_config.format == "json":
        parsed = _parse_json(raw_output)
        if output_config.json_schema:
            _validate_schema(parsed, output_config.json_schema)
        return parsed

    raise OutputValidationError(f"Unsupported output format: {output_config.format}")


def format_output(value: Any, output_config: OutputConfig | None) -> str:
    """Convert parsed output into the CLI representation shown to the user."""
    if output_config and output_config.format == "json":
        return json.dumps(value, indent=2, ensure_ascii=False)
    return str(value)


def _parse_json(text: str) -> Any:
    """Parse JSON from either raw text, fenced code, or embedded snippets.

    Real model responses often wrap JSON in Markdown fences or surround it with
    explanatory prose. This function tries a few common recovery strategies
    before giving up with a workflow-friendly error.
    """
    candidates: list[str] = []
    stripped = text.strip()
    if stripped:
        candidates.append(stripped)

    fenced_blocks = re.findall(r"```(?:json)?\s*(.*?)```", text, re.DOTALL | re.IGNORECASE)
    candidates.extend(block.strip() for block in fenced_blocks if block.strip())

    extracted = _extract_balanced_json(text)
    if extracted:
        candidates.append(extracted)

    seen: set[str] = set()
    for candidate in candidates:
        if candidate in seen:
            continue
        seen.add(candidate)
        try:
            return json.loads(candidate)
        except json.JSONDecodeError:
            continue

    raise OutputValidationError(
        "Expected JSON output, but the model returned invalid JSON."
    )


def _extract_balanced_json(text: str) -> str | None:
    """Return the first balanced JSON object or array embedded in text."""
    for start_index, character in enumerate(text):
        if character not in "{[":
            continue

        opening = character
        closing = "}" if opening == "{" else "]"
        depth = 0
        in_string = False
        escaped = False

        for index in range(start_index, len(text)):
            current = text[index]
            if in_string:
                if escaped:
                    escaped = False
                elif current == "\\":
                    escaped = True
                elif current == '"':
                    in_string = False
                continue

            if current == '"':
                in_string = True
                continue

            if current == opening:
                depth += 1
            elif current == closing:
                depth -= 1
                if depth == 0:
                    return text[start_index : index + 1].strip()

    return None


def _validate_schema(value: Any, schema: dict[str, Any]) -> None:
    """Validate parsed JSON against the workflow's JSON schema."""
    try:
        validate_json_schema(value, schema)
    except JsonSchemaValidationError as exc:
        raise OutputValidationError(
            f"Output schema validation failed: {exc.message}"
        ) from exc
