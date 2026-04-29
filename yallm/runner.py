"""Workflow execution and test-suite orchestration."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from yallm.assertions import evaluate_assertions
from yallm.inputs import parse_assignments, resolve_cli_inputs, resolve_test_inputs
from yallm.outputs import parse_output
from yallm.parser import load_workflow
from yallm.providers import Provider, get_provider
from yallm.spec import WorkflowSpec
from yallm.templating import render_messages


@dataclass
class RunResult:
    """Artifacts captured from one workflow execution."""

    workflow: WorkflowSpec
    inputs: dict[str, Any]
    messages: list[dict[str, str]]
    raw_output: str
    parsed_output: Any


@dataclass
class TestCaseResult:
    """Outcome of one named test case in a workflow."""

    name: str
    passed: bool
    failures: list[str] = field(default_factory=list)
    error: str | None = None


@dataclass
class TestSummary:
    """Aggregate test results for one workflow file."""

    workflow_name: str
    results: list[TestCaseResult]

    @property
    def passed(self) -> int:
        return sum(1 for result in self.results if result.passed)

    @property
    def failed(self) -> int:
        return sum(1 for result in self.results if not result.passed)

    @property
    def runtime_errors(self) -> int:
        return sum(1 for result in self.results if result.error is not None)


def run_workflow(
    workflow: WorkflowSpec,
    values: dict[str, Any],
    provider: Provider | None = None,
    workflow_path: Path | None = None,
    cwd: Path | None = None,
) -> RunResult:
    """Execute an already-loaded workflow with resolved input values."""
    output_format = workflow.output.format if workflow.output else "text"
    messages = render_messages(workflow.prompt, values, output_format=output_format)
    active_provider = provider or get_provider(
        workflow.model.provider,
        workflow_path=workflow_path,
        cwd=cwd,
    )
    raw_output = active_provider.complete(messages, workflow.model, workflow.output)
    parsed_output = parse_output(raw_output, workflow.output)
    return RunResult(
        workflow=workflow,
        inputs=values,
        messages=messages,
        raw_output=raw_output,
        parsed_output=parsed_output,
    )


def run_workflow_file(
    workflow_path: str | Path,
    inline_args: list[str] | None = None,
    file_args: list[str] | None = None,
    provider: Provider | None = None,
    cwd: Path | None = None,
) -> RunResult:
    """Load, resolve, and execute a workflow directly from disk.

    File-backed CLI inputs are resolved relative to the workflow file so a
    workflow can be run consistently from any current working directory.
    """
    base_cwd = cwd or Path.cwd()
    path = Path(workflow_path)
    resolved_path = path if path.is_absolute() else base_cwd / path
    workflow = load_workflow(resolved_path)
    inline_assignments = parse_assignments(inline_args, "variable")
    file_assignments = parse_assignments(file_args, "input")
    values = resolve_cli_inputs(
        workflow.inputs,
        inline_assignments=inline_assignments,
        file_assignments=file_assignments,
        cwd=resolved_path.parent,
    )
    return run_workflow(
        workflow,
        values,
        provider=provider,
        workflow_path=resolved_path,
        cwd=base_cwd,
    )


def run_test_suite(
    workflow_path: str | Path,
    provider: Provider | None = None,
) -> TestSummary:
    """Run every test case declared in a workflow file.

    Each test case resolves its own fixture input, runs the workflow once, and
    applies the configured assertions to the parsed output.
    """
    path = Path(workflow_path)
    workflow = load_workflow(path)
    results: list[TestCaseResult] = []
    default_schema = workflow.output.json_schema if workflow.output else None

    for test_case in workflow.tests:
        try:
            values = resolve_test_inputs(
                workflow.inputs,
                test_case.input,
                base_dir=path.parent,
            )
            run_result = run_workflow(
                workflow,
                values,
                provider=provider,
                workflow_path=path,
                cwd=Path.cwd(),
            )
            assertion_results = evaluate_assertions(
                run_result.parsed_output,
                test_case.assertions,
                default_schema=default_schema,
            )
            failures = [
                result.message for result in assertion_results if not result.passed and result.message
            ]
            results.append(
                TestCaseResult(
                    name=test_case.name,
                    passed=not failures,
                    failures=failures,
                )
            )
        except Exception as exc:  # noqa: BLE001
            results.append(
                TestCaseResult(
                    name=test_case.name,
                    passed=False,
                    error=str(exc),
                )
            )

    return TestSummary(workflow_name=workflow.name, results=results)
