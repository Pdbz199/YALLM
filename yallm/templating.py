"""Prompt rendering helpers built on top of Jinja2."""

from __future__ import annotations

import re
from typing import Any

from jinja2 import Environment, StrictUndefined, UndefinedError

from yallm.errors import TemplateRenderError
from yallm.spec import PromptConfig

_ENVIRONMENT = Environment(
    autoescape=False,
    keep_trailing_newline=True,
    undefined=StrictUndefined,
)


def render_messages(
    prompt: PromptConfig,
    variables: dict[str, Any],
    output_format: str = "text",
) -> list[dict[str, str]]:
    """Render prompt templates into provider-ready chat messages.

    JSON workflows automatically receive a system-level reminder to return valid
    JSON unless the template already contains an equivalent instruction.
    """
    system_prompt = ""
    if prompt.system:
        system_prompt = render_template(prompt.system, variables)

    if output_format == "json":
        instruction = "Return only valid JSON."
        if instruction.lower() not in system_prompt.lower():
            system_prompt = (
                f"{system_prompt.rstrip()}\n\n{instruction}".strip()
                if system_prompt
                else instruction
            )

    user_prompt = render_template(prompt.user, variables)

    messages: list[dict[str, str]] = []
    if system_prompt:
        messages.append({"role": "system", "content": system_prompt})
    messages.append({"role": "user", "content": user_prompt})
    return messages


def render_template(template: str, variables: dict[str, Any]) -> str:
    """Render one Jinja template with strict missing-variable handling."""
    try:
        return _ENVIRONMENT.from_string(template).render(**variables)
    except UndefinedError as exc:
        raise TemplateRenderError(_format_undefined_error(str(exc))) from exc


def _format_undefined_error(message: str) -> str:
    """Translate Jinja's undefined-variable errors into workflow language."""
    match = re.search(r"'([^']+)' is undefined", message)
    if match:
        return f"Missing required input: {match.group(1)}"
    return f"Template rendering failed: {message}"
