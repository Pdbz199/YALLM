from pathlib import Path

import pytest

from yallm.errors import WorkflowValidationError
from yallm.parser import load_workflow, starter_workflow


def test_loads_example_workflow() -> None:
    workflow = load_workflow(Path("examples/summarize.yallm"))
    assert workflow.name == "summarize_article"
    assert workflow.model.provider == "openai"
    assert workflow.output is not None
    assert workflow.output.format == "json"


def test_all_example_workflows_load() -> None:
    for workflow_path in sorted(Path("examples").glob("*.yallm")):
        workflow = load_workflow(workflow_path)
        assert workflow.name


def test_invalid_provider_is_rejected(tmp_path: Path) -> None:
    workflow_path = tmp_path / "invalid.yallm"
    workflow_path.write_text(
        """version: "0.1"
name: invalid
model:
  provider: anthropic
  name: claude-test
prompt:
  user: Hello
""",
        encoding="utf-8",
    )

    with pytest.raises(WorkflowValidationError, match="Unsupported model provider"):
        load_workflow(workflow_path)


def test_assertions_missing_required_value_are_rejected(tmp_path: Path) -> None:
    workflow_path = tmp_path / "invalid-assertion.yallm"
    workflow_path.write_text(
        """version: "0.1"
name: invalid_assertion
model:
  provider: openai
  name: gpt-4.1-mini
prompt:
  user: Hello
output:
  format: json
  schema:
    type: object
    properties:
      summary:
        type: string
tests:
  - name: missing max_words value
    assert:
      - type: max_words
        path: summary
""",
        encoding="utf-8",
    )

    with pytest.raises(WorkflowValidationError, match='Assertion type "max_words" requires a value.'):
        load_workflow(workflow_path)


def test_assertions_with_unknown_fields_are_rejected(tmp_path: Path) -> None:
    workflow_path = tmp_path / "invalid-assertion-field.yallm"
    workflow_path.write_text(
        """version: "0.1"
name: invalid_assertion_field
model:
  provider: openai
  name: gpt-4.1-mini
prompt:
  user: Hello
output:
  format: json
  schema:
    type: object
    properties:
      summary:
        type: string
tests:
  - name: typo in assertion field
    assert:
      - type: max_words
        path: summary
        valeu: 5
""",
        encoding="utf-8",
    )

    with pytest.raises(WorkflowValidationError, match="Extra inputs are not permitted"):
        load_workflow(workflow_path)


def test_invalid_input_default_is_rejected(tmp_path: Path) -> None:
    workflow_path = tmp_path / "invalid-default.yallm"
    workflow_path.write_text(
        """version: "0.1"
name: invalid_default
model:
  provider: openai
  name: gpt-4.1-mini
inputs:
  count:
    type: number
    default: not-a-number
prompt:
  user: Hello
""",
        encoding="utf-8",
    )

    with pytest.raises(WorkflowValidationError, match='Invalid default for input "count"'):
        load_workflow(workflow_path)


def test_test_cases_missing_required_inputs_are_rejected(tmp_path: Path) -> None:
    workflow_path = tmp_path / "invalid-test-input.yallm"
    workflow_path.write_text(
        """version: "0.1"
name: invalid_test_input
model:
  provider: openai
  name: gpt-4.1-mini
inputs:
  article:
    type: string
    required: true
prompt:
  user: Hello {{ article }}
tests:
  - name: missing article
    assert:
      - type: not_empty
""",
        encoding="utf-8",
    )

    with pytest.raises(WorkflowValidationError, match='Invalid test "missing article"'):
        load_workflow(workflow_path)


def test_invalid_output_schema_is_rejected(tmp_path: Path) -> None:
    workflow_path = tmp_path / "invalid-output-schema.yallm"
    workflow_path.write_text(
        """version: "0.1"
name: invalid_output_schema
model:
  provider: openai
  name: gpt-4.1-mini
prompt:
  user: Hello
output:
  format: json
  schema:
    type: object
    required: nope
""",
        encoding="utf-8",
    )

    with pytest.raises(WorkflowValidationError, match="Invalid JSON Schema"):
        load_workflow(workflow_path)


def test_invalid_json_schema_assertion_is_rejected(tmp_path: Path) -> None:
    workflow_path = tmp_path / "invalid-assertion-schema.yallm"
    workflow_path.write_text(
        """version: "0.1"
name: invalid_assertion_schema
model:
  provider: openai
  name: gpt-4.1-mini
prompt:
  user: Hello
output:
  format: json
tests:
  - name: malformed assertion schema
    assert:
      - type: json_schema
        value:
          type: object
          required: nope
""",
        encoding="utf-8",
    )

    with pytest.raises(WorkflowValidationError, match="Invalid JSON Schema"):
        load_workflow(workflow_path)


def test_starter_workflow_handles_yaml_sensitive_names(tmp_path: Path) -> None:
    for name in ("true", "yes", "123"):
        workflow_path = tmp_path / f"{name}.yallm"
        workflow_path.write_text(starter_workflow(name), encoding="utf-8")

        workflow = load_workflow(workflow_path)

        assert workflow.name == name
