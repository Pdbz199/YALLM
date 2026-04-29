"""Runtime input parsing and type coercion for workflows."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from yallm.errors import InputResolutionError
from yallm.spec import InputSpec, TestCase


def parse_assignments(items: list[str] | None, label: str) -> dict[str, str]:
    """Parse repeated `key=value` CLI flags into a mapping."""
    assignments: dict[str, str] = {}
    for item in items or []:
        if "=" not in item or item.startswith("="):
            raise InputResolutionError(
                f'Invalid {label} assignment: "{item}". Expected key=value.'
            )
        key, value = item.split("=", 1)
        key = key.strip()
        if not key:
            raise InputResolutionError(
                f'Invalid {label} assignment: "{item}". Expected key=value.'
            )
        assignments[key] = value
    return assignments


def resolve_cli_inputs(
    input_specs: dict[str, InputSpec],
    inline_assignments: dict[str, Any],
    file_assignments: dict[str, str],
    cwd: Path | None = None,
) -> dict[str, Any]:
    """Resolve CLI inputs from `--var` and `--input` assignments.

    `--var` values are passed through as strings until type coercion. `--input`
    reads file contents immediately so prompt variables receive the file text
    instead of the file path.
    """
    base_dir = cwd or Path.cwd()
    loaded_values: dict[str, Any] = {}
    loaded_from_file: set[str] = set()

    for key, relative_path in file_assignments.items():
        file_path = (base_dir / relative_path).expanduser()
        loaded_values[key] = _read_text_file(file_path)
        loaded_from_file.add(key)

    values = {**inline_assignments, **loaded_values}
    return _resolve_inputs(input_specs, values, loaded_from_file, base_dir)


def resolve_test_inputs(
    input_specs: dict[str, InputSpec],
    provided: dict[str, Any],
    base_dir: Path,
) -> dict[str, Any]:
    """Resolve inputs for a test case.

    Test inputs support explicit file fixtures via `{file: relative/path.txt}`.
    Plain scalar values remain literal values even if a same-named file exists.
    """
    values: dict[str, Any] = {}
    loaded_from_file: set[str] = set()

    for key, raw_value in provided.items():
        if isinstance(raw_value, dict):
            if set(raw_value) != {"file"} or not isinstance(raw_value["file"], str):
                raise InputResolutionError(
                    f'Test input "{key}" must be a literal value or a {{file: "path"}} mapping.'
                )
            candidate = (base_dir / raw_value["file"]).expanduser()
            values[key] = _read_text_file(candidate)
            loaded_from_file.add(key)
            continue
        values[key] = raw_value

    return _resolve_inputs(input_specs, values, loaded_from_file, base_dir)


def validate_workflow_inputs(
    input_specs: dict[str, InputSpec],
    tests: list[TestCase],
    base_dir: Path,
) -> None:
    """Validate defaults and test fixtures without executing the workflow."""
    for name, spec in input_specs.items():
        if spec.default is None:
            continue
        try:
            _coerce_value(
                name=name,
                raw_value=spec.default,
                spec=spec,
                loaded_from_file=False,
                base_dir=base_dir,
            )
        except InputResolutionError as exc:
            raise InputResolutionError(
                f'Invalid default for input "{name}": {exc}'
            ) from exc

    for test_case in tests:
        try:
            resolve_test_inputs(input_specs, test_case.input, base_dir=base_dir)
        except InputResolutionError as exc:
            raise InputResolutionError(
                f'Invalid test "{test_case.name}": {exc}'
            ) from exc


def _resolve_inputs(
    input_specs: dict[str, InputSpec],
    provided: dict[str, Any],
    loaded_from_file: set[str],
    base_dir: Path,
) -> dict[str, Any]:
    """Validate provided values and coerce them to the declared input types."""
    unknown_inputs = sorted(set(provided) - set(input_specs))
    if unknown_inputs:
        raise InputResolutionError(
            f"Unknown input(s): {', '.join(unknown_inputs)}"
        )

    resolved: dict[str, Any] = {}
    for name, spec in input_specs.items():
        if name in provided:
            raw_value = provided[name]
        elif spec.default is not None:
            raw_value = spec.default
        elif spec.required:
            raise InputResolutionError(f"Missing required input: {name}")
        else:
            continue

        resolved[name] = _coerce_value(
            name=name,
            raw_value=raw_value,
            spec=spec,
            loaded_from_file=name in loaded_from_file,
            base_dir=base_dir,
        )

    return resolved


def _coerce_value(
    name: str,
    raw_value: Any,
    spec: InputSpec,
    loaded_from_file: bool,
    base_dir: Path,
) -> Any:
    """Convert one raw input value into the type declared by the workflow."""
    if spec.type == "string":
        return str(raw_value)

    if spec.type == "number":
        return _parse_number(name, raw_value)

    if spec.type == "boolean":
        return _parse_boolean(name, raw_value)

    if spec.type == "file":
        if loaded_from_file:
            return str(raw_value)
        if not isinstance(raw_value, str):
            raise InputResolutionError(
                f'Input "{name}" must be a file path string.'
            )
        return _read_text_file((base_dir / raw_value).expanduser())

    raise InputResolutionError(f'Unsupported input type "{spec.type}" for input "{name}".')


def _parse_number(name: str, value: Any) -> int | float:
    """Parse either an integer or float while rejecting booleans."""
    if isinstance(value, bool):
        raise InputResolutionError(f'Input "{name}" must be a number.')
    if isinstance(value, (int, float)):
        return value
    if isinstance(value, str):
        stripped = value.strip()
        try:
            if any(token in stripped.lower() for token in (".", "e")):
                return float(stripped)
            return int(stripped)
        except ValueError as exc:
            raise InputResolutionError(f'Input "{name}" must be a number.') from exc
    raise InputResolutionError(f'Input "{name}" must be a number.')


def _parse_boolean(name: str, value: Any) -> bool:
    """Parse common string forms of booleans used in CLI and YAML input."""
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        normalized = value.strip().lower()
        if normalized in {"true", "1", "yes", "y"}:
            return True
        if normalized in {"false", "0", "no", "n"}:
            return False
    raise InputResolutionError(f'Input "{name}" must be a boolean.')


def _read_text_file(path: Path) -> str:
    """Read a UTF-8 fixture or input file with a consistent error message."""
    if not path.exists() or not path.is_file():
        raise InputResolutionError(f"Input file not found: {path}")
    return path.read_text(encoding="utf-8")
