"""Workflow file loading, validation, and starter generation."""

from __future__ import annotations

import json
from pathlib import Path

import yaml
from pydantic import ValidationError

from yallm.errors import InputResolutionError, WorkflowValidationError
from yallm.inputs import validate_workflow_inputs
from yallm.spec import WorkflowSpec

SUPPORTED_SPEC_VERSION = "0.1"


def load_workflow(path: str | Path) -> WorkflowSpec:
    """Load a workflow file from disk and validate it against the spec."""
    workflow_path = Path(path)
    if not workflow_path.exists():
        raise WorkflowValidationError(f"Workflow file not found: {workflow_path}")

    try:
        raw = yaml.safe_load(workflow_path.read_text(encoding="utf-8"))
    except yaml.YAMLError as exc:
        raise WorkflowValidationError(
            f"Failed to parse YAML in {workflow_path}: {exc}"
        ) from exc

    if raw is None:
        raise WorkflowValidationError("Workflow file is empty.")
    if not isinstance(raw, dict):
        raise WorkflowValidationError("Workflow file must define a YAML object.")

    try:
        workflow = WorkflowSpec.model_validate(raw)
    except ValidationError as exc:
        raise WorkflowValidationError(_format_validation_error(exc)) from exc

    if workflow.version != SUPPORTED_SPEC_VERSION:
        raise WorkflowValidationError(
            f"Unsupported YALLM version: {workflow.version}. Expected {SUPPORTED_SPEC_VERSION}."
        )

    try:
        validate_workflow_inputs(
            workflow.inputs,
            workflow.tests,
            base_dir=workflow_path.parent,
        )
    except InputResolutionError as exc:
        raise WorkflowValidationError(f"Workflow validation failed:\n- {exc}") from exc

    return workflow


def validate_workflow(path: str | Path) -> WorkflowSpec:
    """Validate a workflow path and return the parsed workflow object."""
    return load_workflow(path)


def starter_workflow(name: str) -> str:
    """Build the default workflow body used by `yallm init`."""
    normalized_name = name.strip().replace("-", "_").replace(" ", "_")
    description = f"Starter YALLM workflow for {normalized_name}."
    return f"""version: "0.1"

name: {json.dumps(normalized_name)}
description: {json.dumps(description)}

model:
  provider: openai
  name: gpt-4.1-mini
  temperature: 0.2
  max_tokens: 700

inputs:
  text:
    type: string
    required: true
    description: Text to process.

prompt:
  system: |
    You are a concise assistant.
    Return only valid JSON.
  user: |
    Process the following text:

    {{{{ text }}}}

output:
  format: json
  schema:
    type: object
    required:
      - summary
    properties:
      summary:
        type: string

tests:
  - name: summary is not empty
    input:
      text: This is example input text for the starter workflow.
    assert:
      - type: not_empty
        path: summary
"""


def _format_validation_error(exc: ValidationError) -> str:
    """Collapse Pydantic validation errors into a CLI-friendly message."""
    parts: list[str] = []
    for error in exc.errors():
        location = ".".join(str(item) for item in error["loc"])
        if location:
            parts.append(f"{location}: {error['msg']}")
        else:
            parts.append(error["msg"])
    return "Workflow validation failed:\n- " + "\n- ".join(parts)
