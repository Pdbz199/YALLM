from pathlib import Path

from yallm.providers.base import Provider
from yallm.runner import run_test_suite, run_workflow_file
from yallm.spec import ModelConfig, OutputConfig


class StubProvider(Provider):
    def complete(
        self,
        messages: list[dict[str, str]],
        model_config: ModelConfig,
        output_config: OutputConfig | None = None,
    ) -> str:
        if "Summarize the following article" in messages[-1]["content"]:
            return (
                '{"title":"YALLM","summary":"Short summary","key_points":'
                '["a","b","c","d","e"]}'
            )
        if "Create a 3-day learning sprint" in messages[-1]["content"]:
            return (
                '{"overview":"Three focused days.","daily_plan":['
                '{"day":1,"focus":"SELECT queries","exercise":"Filter rows"},'
                '{"day":2,"focus":"JOINs","exercise":"Combine tables"},'
                '{"day":3,"focus":"Aggregations","exercise":"Summarize results"}'
                '],"capstone_project":"Analyze a small sales dataset."}'
            )
        if "Write a short internal announcement" in messages[-1]["content"]:
            return (
                "## What Changed\n"
                "We updated the incident escalation policy for all teams.\n\n"
                "## Why It Matters\n"
                "Teams now have clearer ownership and faster escalation paths.\n\n"
                "## Next Steps\n"
                "Review the policy, update your on-call notes, and post blockers in the release channel."
            )
        return '{"category":"bug","priority":"high","suggested_team":"platform"}'


def test_run_workflow_file_uses_stub_provider() -> None:
    result = run_workflow_file(
        Path("examples/summarize.yallm"),
        file_args=["article=fixtures/article.txt"],
        provider=StubProvider(),
        cwd=Path("."),
    )

    assert result.parsed_output["title"] == "YALLM"
    assert len(result.parsed_output["key_points"]) == 5


def test_run_test_suite_passes_with_stub_provider() -> None:
    summary = run_test_suite(
        Path("examples/classify-support-ticket.yallm"),
        provider=StubProvider(),
    )

    assert summary.passed == 1
    assert summary.failed == 0


def test_run_workflow_file_supports_inline_only_example() -> None:
    result = run_workflow_file(
        Path("examples/plan-learning-sprint.yallm"),
        inline_args=[
            "topic=SQL fundamentals",
            "days_available=3",
            "experience_level=beginner",
            "focus_area=query basics and joins",
            "include_project=true",
        ],
        provider=StubProvider(),
        cwd=Path("."),
    )

    assert result.parsed_output["overview"] == "Three focused days."
    assert len(result.parsed_output["daily_plan"]) == 3


def test_run_test_suite_passes_for_inline_markdown_example() -> None:
    summary = run_test_suite(
        Path("examples/draft-team-announcement.yallm"),
        provider=StubProvider(),
    )

    assert summary.passed == 1
    assert summary.failed == 0


def test_run_test_suite_treats_missing_paths_as_failures(tmp_path: Path) -> None:
    workflow_path = tmp_path / "missing-path.yallm"
    workflow_path.write_text(
        """version: "0.1"
name: missing_path
model:
  provider: openai
  name: gpt-4.1-mini
prompt:
  user: Return JSON
output:
  format: json
  schema:
    type: object
    properties:
      summary:
        type: string
tests:
  - name: title is present
    assert:
      - type: not_empty
        path: title
""",
        encoding="utf-8",
    )

    class SummaryOnlyProvider(Provider):
        def complete(
            self,
            messages: list[dict[str, str]],
            model_config: ModelConfig,
            output_config: OutputConfig | None = None,
        ) -> str:
            return '{"summary":"hello"}'

    summary = run_test_suite(workflow_path, provider=SummaryOnlyProvider())

    assert summary.passed == 0
    assert summary.failed == 1
    assert summary.runtime_errors == 0
    assert summary.results[0].failures == ['Path "title" was not found in output.']
