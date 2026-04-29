from pathlib import Path

import pytest
from typer.testing import CliRunner

import yallm.cli as cli_module
from yallm.cli import app
from yallm.errors import ProviderError
from yallm.runner import RunResult, TestCaseResult as SuiteCaseResult, TestSummary as SuiteSummary
from yallm.spec import ModelConfig, OutputConfig, PromptConfig, WorkflowSpec


runner = CliRunner()


def test_init_creates_yallm_file() -> None:
    with runner.isolated_filesystem():
        result = runner.invoke(app, ["init", "Summarize Notes"])

        assert result.exit_code == 0
        assert "Created summarize-notes.yallm" in result.stdout
        assert Path("summarize-notes.yallm").exists()


def test_validate_reports_valid_workflow() -> None:
    with runner.isolated_filesystem():
        Path("demo.yallm").write_text(
            """version: "0.1"
name: demo
model:
  provider: openai
  name: gpt-4.1-mini
prompt:
  user: Hello
""",
            encoding="utf-8",
        )

        result = runner.invoke(app, ["validate", "demo.yallm"])

        assert result.exit_code == 0
        assert "Valid" in result.stdout
        assert "demo" in result.stdout


def test_run_writes_output_file(monkeypatch: pytest.MonkeyPatch) -> None:
    workflow = WorkflowSpec(
        version="0.1",
        name="demo",
        model=ModelConfig(provider="openai", name="gpt-4.1-mini"),
        prompt=PromptConfig(user="Hello"),
        output=OutputConfig(format="json"),
    )

    def fake_run_workflow_file(*args: object, **kwargs: object) -> RunResult:
        return RunResult(
            workflow=workflow,
            inputs={},
            messages=[],
            raw_output='{"ok": true}',
            parsed_output={"ok": True},
        )

    monkeypatch.setattr(cli_module, "run_workflow_file", fake_run_workflow_file)

    with runner.isolated_filesystem():
        result = runner.invoke(app, ["run", "demo.yallm", "--out", "result.json"])

        assert result.exit_code == 0
        assert '"ok": true' in result.stdout
        assert Path("result.json").read_text(encoding="utf-8").strip() == '{\n  "ok": true\n}'


def test_run_uses_provider_error_exit_code(monkeypatch: pytest.MonkeyPatch) -> None:
    def fake_run_workflow_file(*args: object, **kwargs: object) -> RunResult:
        raise ProviderError("provider failed")

    monkeypatch.setattr(cli_module, "run_workflow_file", fake_run_workflow_file)

    result = runner.invoke(app, ["run", "demo.yallm"])

    assert result.exit_code == 2
    assert "provider failed" in result.stdout


def test_test_command_uses_failure_exit_code(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        cli_module,
        "run_test_suite",
        lambda *args, **kwargs: SuiteSummary(
            workflow_name="demo",
            results=[
                SuiteCaseResult(
                    name="fails",
                    passed=False,
                    failures=["Expected output to be non-empty."],
                )
            ],
        ),
    )

    result = runner.invoke(app, ["test", "demo.yallm"])

    assert result.exit_code == 1
    assert "Running tests for demo" in result.stdout
    assert "0 passed, 1 failed" in result.stdout


def test_test_command_uses_runtime_error_exit_code(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        cli_module,
        "run_test_suite",
        lambda *args, **kwargs: SuiteSummary(
            workflow_name="demo",
            results=[
                SuiteCaseResult(
                    name="runtime error",
                    passed=False,
                    error="OPENAI_API_KEY is not set.",
                )
            ],
        ),
    )

    result = runner.invoke(app, ["test", "demo.yallm"])

    assert result.exit_code == 2
    assert "OPENAI_API_KEY is not set." in result.stdout


def test_lock_creates_lockfile_from_cli() -> None:
    with runner.isolated_filesystem():
        Path("demo.yallm").write_text(
            """version: "0.1"
name: demo
model:
  provider: openai
  name: gpt-4.1-mini
prompt:
  user: Hello
""",
            encoding="utf-8",
        )

        result = runner.invoke(app, ["lock", "demo.yallm"])

        assert result.exit_code == 0
        assert "Created demo.yallm.lock" in result.stdout
        assert Path("demo.yallm.lock").exists()


def test_config_set_and_show_use_persistent_file(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    monkeypatch.setenv("YALLM_CONFIG_PATH", str(tmp_path / "config.json"))

    result = runner.invoke(app, ["config", "set", "api-key", "secret-value"])
    assert result.exit_code == 0

    show_result = runner.invoke(app, ["config", "show"])

    assert show_result.exit_code == 0
    assert "Config path:" in show_result.stdout
    assert "OPENAI_API_KEY:" in show_result.stdout
    assert "alue" in show_result.stdout


def test_config_unset_removes_value(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    monkeypatch.setenv("YALLM_CONFIG_PATH", str(tmp_path / "config.json"))

    runner.invoke(app, ["config", "set", "base-url", "https://example.test/v1"])
    result = runner.invoke(app, ["config", "unset", "base-url"])
    show_result = runner.invoke(app, ["config", "show"])

    assert result.exit_code == 0
    assert show_result.exit_code == 0
    assert "OPENAI_BASE_URL: (not set)" in show_result.stdout
