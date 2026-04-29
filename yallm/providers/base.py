"""Provider abstraction used by the workflow runner."""

from __future__ import annotations

from abc import ABC, abstractmethod

from yallm.spec import ModelConfig, OutputConfig


class Provider(ABC):
    """Minimal interface for chat-completion style model providers."""

    @abstractmethod
    def complete(
        self,
        messages: list[dict[str, str]],
        model_config: ModelConfig,
        output_config: OutputConfig | None = None,
    ) -> str:
        """Return the model's text response for the given message list."""
        raise NotImplementedError
