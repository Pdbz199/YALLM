class YallmError(Exception):
    """Base exception for YALLM errors."""


class WorkflowValidationError(YallmError):
    """Raised when a workflow file is invalid."""


class InputResolutionError(YallmError):
    """Raised when workflow inputs cannot be resolved."""


class TemplateRenderError(YallmError):
    """Raised when prompt templates cannot be rendered."""


class OutputValidationError(YallmError):
    """Raised when model output cannot be parsed or validated."""


class ProviderError(YallmError):
    """Raised when a model provider call fails."""


class AssertionEvaluationError(YallmError):
    """Raised when a test assertion is invalid or cannot be evaluated."""


class ConfigError(YallmError):
    """Raised when YALLM config or dotenv settings are invalid."""
