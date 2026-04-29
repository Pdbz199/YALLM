import pytest

from yallm.errors import TemplateRenderError
from yallm.spec import PromptConfig
from yallm.templating import render_messages


def test_render_messages_renders_variables() -> None:
    prompt = PromptConfig(
        system="You are helpful.",
        user="Summarize {{ article }}",
    )

    messages = render_messages(prompt, {"article": "this text"}, output_format="json")

    assert messages[0]["role"] == "system"
    assert "Return only valid JSON." in messages[0]["content"]
    assert messages[1]["content"] == "Summarize this text"


def test_render_messages_raises_for_missing_variable() -> None:
    prompt = PromptConfig(user="Hello {{ missing_value }}")

    with pytest.raises(TemplateRenderError, match="Missing required input: missing_value"):
        render_messages(prompt, {})

