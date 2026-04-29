from yallm.providers.openai_compatible import OpenAICompatibleProvider
from yallm.errors import ProviderError
from yallm.spec import ModelConfig, OutputConfig


def test_json_output_requests_response_format_by_default() -> None:
    provider = OpenAICompatibleProvider(api_key="test-key")

    payload = provider._build_payload(
        [{"role": "user", "content": "Hello"}],
        ModelConfig(provider="openai", name="gpt-4.1-mini"),
        OutputConfig(format="json"),
    )

    assert payload["response_format"] == {"type": "json_object"}


def test_json_response_format_can_be_disabled_for_compatible_backends() -> None:
    provider = OpenAICompatibleProvider(api_key="test-key")

    payload = provider._build_payload(
        [{"role": "user", "content": "Hello"}],
        ModelConfig(
            provider="openai",
            name="gpt-4.1-mini",
            json_response_format=False,
        ),
        OutputConfig(format="json"),
    )

    assert "response_format" not in payload


def test_extract_text_supports_content_block_responses() -> None:
    provider = OpenAICompatibleProvider(api_key="test-key")

    payload = {
        "choices": [
            {
                "message": {
                    "content": [
                        {"type": "text", "text": "hello "},
                        {"type": "text", "text": "world"},
                    ]
                }
            }
        ]
    }

    assert provider._extract_text(payload) == "hello world"


def test_extract_text_rejects_missing_choices() -> None:
    provider = OpenAICompatibleProvider(api_key="test-key")

    try:
        provider._extract_text({})
    except ProviderError as exc:
        assert "did not contain any choices" in str(exc)
        return

    raise AssertionError("Expected ProviderError for missing choices.")
