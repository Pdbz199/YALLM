"""OpenAI-compatible provider implementation.

This adapter targets chat-completions style APIs that accept OpenAI-shaped
payloads and authentication. The `provider: openai` workflow setting therefore
covers both OpenAI itself and compatible gateways that expose the same surface.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from urllib import error, request

from yallm.config import resolve_openai_settings
from yallm.errors import ProviderError
from yallm.providers.base import Provider
from yallm.spec import ModelConfig, OutputConfig

DEFAULT_BASE_URL = "https://api.openai.com/v1"


class OpenAICompatibleProvider(Provider):
    """Provider backed by an OpenAI-compatible `/chat/completions` endpoint.

    Credential resolution uses this precedence order:
    1. Explicit constructor arguments.
    2. Existing process environment variables.
    3. Auto-loaded `.env`.
    4. Persistent `yallm config` settings.
    """

    def __init__(
        self,
        api_key: str | None = None,
        base_url: str | None = None,
        timeout: int = 120,
        workflow_path: Path | None = None,
        cwd: Path | None = None,
    ) -> None:
        resolved_settings = (
            resolve_openai_settings(workflow_path=workflow_path, cwd=cwd)
            if api_key is None or base_url is None
            else None
        )
        self.api_key = (
            api_key
            or (resolved_settings.api_key if resolved_settings else None)
            or os.getenv("OPENAI_API_KEY")
        )
        self.base_url = (
            base_url
            or (resolved_settings.base_url if resolved_settings else None)
            or os.getenv("OPENAI_BASE_URL")
            or DEFAULT_BASE_URL
        ).rstrip("/")
        self.timeout = timeout

    def complete(
        self,
        messages: list[dict[str, str]],
        model_config: ModelConfig,
        output_config: OutputConfig | None = None,
    ) -> str:
        """Send one chat-completions request and return extracted text content."""
        if not self.api_key:
            raise ProviderError("OPENAI_API_KEY is not set.")

        payload = self._build_payload(messages, model_config, output_config)
        url = f"{self.base_url}/chat/completions"
        http_request = request.Request(
            url,
            data=json.dumps(payload).encode("utf-8"),
            method="POST",
            headers={
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json",
            },
        )

        try:
            with request.urlopen(http_request, timeout=self.timeout) as response:
                raw_response = response.read().decode("utf-8")
        except error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")
            raise ProviderError(
                f"Provider request failed with HTTP {exc.code}: {detail}"
            ) from exc
        except error.URLError as exc:
            raise ProviderError(f"Provider request failed: {exc.reason}") from exc

        try:
            parsed = json.loads(raw_response)
        except json.JSONDecodeError as exc:
            raise ProviderError("Provider returned invalid JSON.") from exc

        return self._extract_text(parsed)

    def _build_payload(
        self,
        messages: list[dict[str, str]],
        model_config: ModelConfig,
        output_config: OutputConfig | None,
    ) -> dict[str, object]:
        """Translate a workflow model config into provider request payload."""
        model_data = model_config.model_dump(exclude_none=True)
        model_name = model_data.pop("name")
        model_data.pop("provider", None)
        json_response_format = model_data.pop("json_response_format", True)

        payload: dict[str, object] = {
            "model": model_name,
            "messages": messages,
        }
        payload.update(model_data)
        if output_config and output_config.format == "json" and json_response_format:
            payload.setdefault("response_format", {"type": "json_object"})
        return payload

    def _extract_text(self, payload: dict[str, object]) -> str:
        """Extract text content from common OpenAI-style response shapes."""
        choices = payload.get("choices")
        if not isinstance(choices, list) or not choices:
            raise ProviderError("Provider response did not contain any choices.")

        first_choice = choices[0]
        if not isinstance(first_choice, dict):
            raise ProviderError("Provider response contained an invalid choice payload.")

        message = first_choice.get("message")
        if not isinstance(message, dict):
            raise ProviderError("Provider response did not contain a message.")

        content = message.get("content")
        if isinstance(content, str):
            return content
        if isinstance(content, list):
            chunks: list[str] = []
            for item in content:
                if isinstance(item, dict) and item.get("type") == "text":
                    text = item.get("text")
                    if isinstance(text, str):
                        chunks.append(text)
            if chunks:
                return "".join(chunks)

        raise ProviderError("Provider response did not contain text content.")
