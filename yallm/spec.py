"""Pydantic models for the YALLM workflow specification.

These models are the semantic contract for `.yallm` files. Parsing happens in
`parser.py`, but the field-level and cross-field validation rules live here so
the CLI, runner, and tests all share the same behavior.
"""

from __future__ import annotations

from typing import Any, Literal

from jsonschema.exceptions import SchemaError
from jsonschema.validators import validator_for
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

SUPPORTED_PROVIDERS = {"openai"}
SUPPORTED_OUTPUT_FORMATS = {"text", "json", "markdown"}
SUPPORTED_ASSERTIONS = {
    "contains",
    "not_contains",
    "regex",
    "max_words",
    "min_words",
    "json_schema",
    "array_length",
    "equals",
    "not_empty",
}

ASSERTION_TYPES_REQUIRING_VALUE = {
    "contains",
    "not_contains",
    "regex",
    "max_words",
    "min_words",
    "array_length",
    "equals",
}
ASSERTION_TYPES_REQUIRING_STRING_VALUE = {
    "contains",
    "not_contains",
    "regex",
}
ASSERTION_TYPES_REQUIRING_INTEGER_VALUE = {
    "max_words",
    "min_words",
    "array_length",
}

InputType = Literal["string", "number", "boolean", "file"]
OutputFormat = Literal["text", "json", "markdown"]
AssertionType = Literal[
    "contains",
    "not_contains",
    "regex",
    "max_words",
    "min_words",
    "json_schema",
    "array_length",
    "equals",
    "not_empty",
]


class InputSpec(BaseModel):
    """Declares one prompt variable that can be provided at runtime."""

    model_config = ConfigDict(extra="forbid")

    type: InputType = "string"
    required: bool = False
    description: str | None = None
    default: Any = None


class ModelConfig(BaseModel):
    """Provider selection plus provider-specific model options."""

    model_config = ConfigDict(extra="allow")

    provider: str
    name: str
    temperature: float | None = None
    max_tokens: int | None = None
    json_response_format: bool = True

    @field_validator("provider")
    @classmethod
    def validate_provider(cls, value: str) -> str:
        normalized = value.strip().lower()
        if normalized not in SUPPORTED_PROVIDERS:
            raise ValueError(f"Unsupported model provider: {value}")
        return normalized

    @field_validator("name")
    @classmethod
    def validate_name(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("Model name cannot be empty.")
        return value

    @field_validator("max_tokens")
    @classmethod
    def validate_max_tokens(cls, value: int | None) -> int | None:
        if value is not None and value <= 0:
            raise ValueError("max_tokens must be greater than 0.")
        return value


class PromptConfig(BaseModel):
    """System and user prompt templates sent to the model."""

    model_config = ConfigDict(extra="forbid")

    system: str | None = None
    user: str

    @field_validator("user")
    @classmethod
    def validate_user(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("prompt.user cannot be empty.")
        return value


class OutputConfig(BaseModel):
    """Expected model response format and optional JSON schema."""

    model_config = ConfigDict(populate_by_name=True, extra="forbid")

    format: OutputFormat = "text"
    json_schema: dict[str, Any] | None = Field(default=None, alias="schema")

    @field_validator("json_schema")
    @classmethod
    def validate_json_schema(cls, value: dict[str, Any] | None) -> dict[str, Any] | None:
        if value is None:
            return value
        _ensure_valid_json_schema(value)
        return value


class AssertionSpec(BaseModel):
    """One test assertion applied to workflow output."""

    model_config = ConfigDict(extra="forbid")

    type: AssertionType
    path: str | None = None
    value: Any = None

    @field_validator("path")
    @classmethod
    def validate_path(cls, value: str | None) -> str | None:
        if value is None:
            return value
        normalized = value.strip()
        if not normalized:
            raise ValueError("Assertion path cannot be empty.")
        if any(not part for part in normalized.split(".")):
            raise ValueError("Assertion path must use simple dot notation.")
        return normalized

    @model_validator(mode="after")
    def validate_value(self) -> "AssertionSpec":
        if self.type in ASSERTION_TYPES_REQUIRING_VALUE and self.value is None:
            raise ValueError(f'Assertion type "{self.type}" requires a value.')

        if self.type in ASSERTION_TYPES_REQUIRING_STRING_VALUE and not isinstance(
            self.value, str
        ):
            raise ValueError(f'Assertion type "{self.type}" requires a string value.')

        if self.type in ASSERTION_TYPES_REQUIRING_INTEGER_VALUE and self.value is not None:
            try:
                int(self.value)
            except (TypeError, ValueError) as exc:
                raise ValueError(
                    f'Assertion type "{self.type}" requires an integer value.'
                ) from exc

        if self.type == "json_schema" and self.value is not None and not isinstance(
            self.value, dict
        ):
            raise ValueError('Assertion type "json_schema" requires a schema object.')

        if self.type == "json_schema" and isinstance(self.value, dict):
            _ensure_valid_json_schema(self.value)

        return self


class TestCase(BaseModel):
    """A named workflow evaluation with fixture input and assertions."""

    model_config = ConfigDict(populate_by_name=True, extra="forbid")

    name: str
    input: dict[str, Any] = Field(default_factory=dict)
    assertions: list[AssertionSpec] = Field(alias="assert", min_length=1)

    @field_validator("name")
    @classmethod
    def validate_name(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("Test name cannot be empty.")
        return value


class WorkflowSpec(BaseModel):
    """Top-level workflow document loaded from a `.yallm` file."""

    model_config = ConfigDict(extra="forbid")

    version: str
    name: str
    description: str | None = None
    metadata: dict[str, Any] | None = None
    model: ModelConfig
    inputs: dict[str, InputSpec] = Field(default_factory=dict)
    prompt: PromptConfig
    output: OutputConfig | None = None
    tests: list[TestCase] = Field(default_factory=list)

    @field_validator("version")
    @classmethod
    def validate_version(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("Workflow version cannot be empty.")
        return value

    @field_validator("name")
    @classmethod
    def validate_name(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("Workflow name cannot be empty.")
        return value

    @model_validator(mode="after")
    def validate_output_schema(self) -> "WorkflowSpec":
        """Validate output-related cross-field constraints.

        `output.schema` only makes sense for JSON outputs, and a `json_schema`
        assertion must either refer to the workflow's default output schema or
        define its own inline schema.
        """
        if self.output and self.output.json_schema and self.output.format != "json":
            raise ValueError("output.schema is only supported when output.format is json.")
        default_schema = self.output.json_schema if self.output else None
        for test_case in self.tests:
            for assertion in test_case.assertions:
                if assertion.type == "json_schema" and assertion.value is None and default_schema is None:
                    raise ValueError(
                        f'Test "{test_case.name}" uses json_schema without output.schema or assertion value.'
                    )
        return self


def _ensure_valid_json_schema(schema: dict[str, Any]) -> None:
    """Reject malformed JSON Schema definitions during workflow validation."""
    try:
        validator_for(schema).check_schema(schema)
    except SchemaError as exc:
        raise ValueError(f"Invalid JSON Schema: {exc.message}") from exc
