import pytest

from yallm.errors import OutputValidationError
from yallm.outputs import parse_output
from yallm.spec import OutputConfig


def test_parse_output_handles_fenced_json() -> None:
    output = parse_output(
        """```json
{"title":"Hello","items":["a","b"]}
```""",
        OutputConfig(format="json"),
    )

    assert output["title"] == "Hello"
    assert output["items"] == ["a", "b"]


def test_parse_output_validates_schema() -> None:
    config = OutputConfig(
        format="json",
        schema={
            "type": "object",
            "required": ["title"],
            "properties": {"title": {"type": "string"}},
        },
    )

    output = parse_output('{"title":"Hello"}', config)
    assert output["title"] == "Hello"


def test_parse_output_raises_for_invalid_json() -> None:
    with pytest.raises(OutputValidationError, match="Expected JSON output"):
        parse_output("not json", OutputConfig(format="json"))

