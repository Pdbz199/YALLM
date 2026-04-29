from yallm.assertions import evaluate_assertions
from yallm.spec import AssertionSpec


def test_assertion_suite_passes_for_valid_json_output() -> None:
    output = {
        "summary": "one two three",
        "key_points": ["a", "b", "c", "d", "e"],
        "title": "Title",
    }
    assertions = [
        AssertionSpec(type="not_empty", path="title"),
        AssertionSpec(type="max_words", path="summary", value=5),
        AssertionSpec(type="array_length", path="key_points", value=5),
    ]

    results = evaluate_assertions(output, assertions)

    assert all(result.passed for result in results)


def test_assertion_suite_returns_failure_messages() -> None:
    output = {"summary": "one two three four five six"}
    assertions = [AssertionSpec(type="max_words", path="summary", value=3)]

    results = evaluate_assertions(output, assertions)

    assert results[0].passed is False
    assert results[0].message == 'Expected path "summary" to contain at most 3 words, got 6.'

