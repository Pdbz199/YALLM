"""Provider lookup helpers."""

from pathlib import Path

from yallm.errors import ProviderError
from yallm.providers.base import Provider
from yallm.providers.openai_compatible import OpenAICompatibleProvider


def get_provider(
    name: str,
    workflow_path: Path | None = None,
    cwd: Path | None = None,
) -> Provider:
    """Return the provider implementation for a workflow model config."""
    normalized = name.strip().lower()
    if normalized == "openai":
        return OpenAICompatibleProvider(workflow_path=workflow_path, cwd=cwd)
    raise ProviderError(f"Unsupported provider: {name}")


__all__ = ["Provider", "OpenAICompatibleProvider", "get_provider"]
