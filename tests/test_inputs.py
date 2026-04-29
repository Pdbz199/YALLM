from pathlib import Path

import pytest

from yallm.errors import InputResolutionError
from yallm.inputs import parse_assignments, resolve_cli_inputs, resolve_test_inputs
from yallm.spec import InputSpec


def test_parse_assignments_supports_key_value_pairs() -> None:
    parsed = parse_assignments(["article=hello", "tone=concise"], "variable")
    assert parsed == {"article": "hello", "tone": "concise"}


def test_resolve_cli_inputs_reads_file_assignments(tmp_path: Path) -> None:
    article_path = tmp_path / "article.txt"
    article_path.write_text("hello from disk", encoding="utf-8")

    specs = {"article": InputSpec(type="string", required=True)}
    resolved = resolve_cli_inputs(
        specs,
        inline_assignments={},
        file_assignments={"article": "article.txt"},
        cwd=tmp_path,
    )

    assert resolved["article"] == "hello from disk"


def test_resolve_test_inputs_loads_fixture_paths(tmp_path: Path) -> None:
    fixture_path = tmp_path / "fixture.txt"
    fixture_path.write_text("fixture content", encoding="utf-8")

    specs = {"article": InputSpec(type="string", required=True)}
    resolved = resolve_test_inputs(
        specs,
        provided={"article": {"file": "fixture.txt"}},
        base_dir=tmp_path,
    )

    assert resolved["article"] == "fixture content"


def test_resolve_test_inputs_preserves_literal_strings(tmp_path: Path) -> None:
    (tmp_path / "literal.txt").write_text("fixture content", encoding="utf-8")

    specs = {"article": InputSpec(type="string", required=True)}
    resolved = resolve_test_inputs(
        specs,
        provided={"article": "literal.txt"},
        base_dir=tmp_path,
    )

    assert resolved["article"] == "literal.txt"


def test_missing_required_input_raises() -> None:
    specs = {"article": InputSpec(type="string", required=True)}

    with pytest.raises(InputResolutionError, match="Missing required input: article"):
        resolve_cli_inputs(specs, inline_assignments={}, file_assignments={})
