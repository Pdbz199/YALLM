from __future__ import annotations

from pathlib import Path

import typer
from rich.console import Console

from yallm.config import get_config_path, load_config, mask_secret, set_config_value, unset_config_value
from yallm.errors import ProviderError, YallmError
from yallm.lockfile import write_lockfile
from yallm.outputs import format_output
from yallm.parser import load_workflow, starter_workflow, validate_workflow
from yallm.runner import run_test_suite, run_workflow_file

app = typer.Typer(help="YAML-based workflows for LLM prompts.")
config_app = typer.Typer(help="Manage YALLM configuration.")
console = Console()
app.add_typer(config_app, name="config")


@app.command()
def init(
    name: str = typer.Argument(..., help="Workflow name."),
    force: bool = typer.Option(False, "--force", help="Overwrite an existing file."),
) -> None:
    filename = f"{name.strip().replace(' ', '-').lower()}.yallm"
    path = Path.cwd() / filename
    if path.exists() and not force:
        _exit_error(f"File already exists: {path.name}", code=1)
    path.write_text(starter_workflow(name), encoding="utf-8")
    console.print(f"Created {path.name}")


@app.command()
def validate(
    workflow_file: Path = typer.Argument(..., help="Path to a YALLM workflow file."),
) -> None:
    try:
        workflow = validate_workflow(workflow_file)
    except YallmError as exc:
        _exit_error(str(exc), code=1)
    console.print(f"[green]Valid[/green] {workflow.name}")


@app.command()
def run(
    workflow_file: Path = typer.Argument(..., help="Path to a YALLM workflow file."),
    var: list[str] | None = typer.Option(
        None,
        "--var",
        help="Inline variable values in key=value form.",
    ),
    input_values: list[str] | None = typer.Option(
        None,
        "--input",
        help="File-backed input values in key=path form.",
    ),
    out: Path | None = typer.Option(
        None,
        "--out",
        help="Optional output file path.",
    ),
) -> None:
    try:
        result = run_workflow_file(
            workflow_file,
            inline_args=var,
            file_args=input_values,
            cwd=Path.cwd(),
        )
        rendered = format_output(result.parsed_output, result.workflow.output)
    except ProviderError as exc:
        _exit_error(str(exc), code=2)
    except YallmError as exc:
        _exit_error(str(exc), code=1)

    console.print(rendered)
    if out is not None:
        out.write_text(f"{rendered}\n", encoding="utf-8")


@app.command(name="test")
def test_workflow(
    workflow_file: Path = typer.Argument(..., help="Path to a YALLM workflow file."),
) -> None:
    try:
        summary = run_test_suite(workflow_file)
    except ProviderError as exc:
        _exit_error(str(exc), code=2)
    except YallmError as exc:
        _exit_error(str(exc), code=1)

    console.print(f"Running tests for {summary.workflow_name}\n")
    if not summary.results:
        console.print("No tests defined.")
        raise typer.Exit(code=0)

    for result in summary.results:
        if result.passed:
            console.print(f"[green]✓[/green] {result.name}")
            continue

        console.print(f"[red]✗[/red] {result.name}")
        for failure in result.failures:
            console.print(f"  {failure}")
        if result.error:
            console.print(f"  {result.error}")

    console.print(f"\n{summary.passed} passed, {summary.failed} failed")
    if summary.runtime_errors:
        raise typer.Exit(code=2)
    if summary.failed:
        raise typer.Exit(code=1)


@app.command()
def lock(
    workflow_file: Path = typer.Argument(..., help="Path to a YALLM workflow file."),
) -> None:
    try:
        workflow = load_workflow(workflow_file)
        lock_path = write_lockfile(workflow_file, workflow)
    except YallmError as exc:
        _exit_error(str(exc), code=1)
    console.print(f"Created {lock_path.name}")


@config_app.command("path")
def config_path() -> None:
    """Print the config file location used by YALLM."""
    console.print(get_config_path())


@config_app.command("show")
def config_show() -> None:
    """Show the currently saved persistent YALLM configuration."""
    config = load_config()
    path = get_config_path()
    console.print(f"Config path: {path}")
    console.print(f"OPENAI_API_KEY: {mask_secret(config.get('openai_api_key'))}")
    console.print(f"OPENAI_BASE_URL: {config.get('openai_base_url', '(not set)')}")


@config_app.command("set")
def config_set(
    key: str = typer.Argument(..., help='Config key: "api-key" or "base-url".'),
    value: str | None = typer.Argument(None, help="Value to store."),
) -> None:
    """Persist one YALLM config value."""
    normalized = key.strip().lower().replace("_", "-")
    if value is None:
        value = typer.prompt(
            "OpenAI API key" if normalized == "api-key" else "OpenAI base URL",
            hide_input=normalized == "api-key",
        )
    path = set_config_value(key, value)
    console.print(f"Saved {normalized} to {path}")


@config_app.command("unset")
def config_unset(
    key: str = typer.Argument(..., help='Config key: "api-key" or "base-url".'),
) -> None:
    """Remove one persisted YALLM config value."""
    path = unset_config_value(key)
    console.print(f"Removed {key.strip().lower().replace('_', '-')} from {path}")


def _exit_error(message: str, code: int) -> None:
    console.print(f"[red]{message}[/red]")
    raise typer.Exit(code=code)
