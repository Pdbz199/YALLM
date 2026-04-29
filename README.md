# YALLM

YALLM is a YAML-based format and CLI for defining, running, testing, and versioning LLM workflows.

It lets you keep prompts, model settings, inputs, outputs, and evals in one reviewable file.

## Install

Requirements:

- Python 3.10+

Install from a clone of this repository:

```bash
python -m pip install .
```

For development:

```bash
python -m pip install ".[dev]"
```

## Configure Provider Access

YALLM currently uses an OpenAI-compatible chat completion API.

YALLM resolves provider settings in this order:

1. Existing shell environment variables.
2. The nearest `.env` file from the workflow directory or current directory.
3. Persistent settings saved with `yallm config`.

Required:

```bash
export OPENAI_API_KEY=your_api_key_here
```

Optional, for OpenAI-compatible providers or local gateways:

```bash
export OPENAI_BASE_URL=https://api.openai.com/v1
```

You can also persist settings without shell exports:

```bash
yallm config set api-key
yallm config set base-url https://api.openai.com/v1
yallm config show
```

If you prefer a project-local `.env`, YALLM will load it automatically:

```dotenv
OPENAI_API_KEY=your_api_key_here
OPENAI_BASE_URL=https://api.openai.com/v1
```

If a compatible backend rejects OpenAI's JSON `response_format` parameter, disable it per workflow:

```yaml
model:
  provider: openai
  name: your-model
  json_response_format: false
```

## Quickstart

Create a starter workflow:

```bash
yallm init summarize
```

Validate and run one of the included examples:

```bash
yallm validate examples/summarize.yallm
yallm run examples/summarize.yallm --input article=fixtures/article.txt
yallm test examples/summarize.yallm
```

Run an example that uses only inline variables:

```bash
yallm run examples/plan-learning-sprint.yallm \
  --var topic="SQL fundamentals" \
  --var days_available=3 \
  --var experience_level=beginner
```

## Example Workflow

```yaml
version: "0.1"

name: summarize_article
description: Summarize an article into five concise bullet points.

model:
  provider: openai
  name: gpt-4.1-mini
  temperature: 0.2
  max_tokens: 700

inputs:
  article:
    type: string
    required: true

prompt:
  system: |
    You are a concise technical summarizer.
    Return only valid JSON.
  user: |
    Summarize the following article in exactly five bullet points.

    Article:
    {{ article }}

output:
  format: json
  schema:
    type: object
    required:
      - title
      - summary
      - key_points
    properties:
      title:
        type: string
      summary:
        type: string
      key_points:
        type: array
        minItems: 5
        maxItems: 5
        items:
          type: string
```

## CLI Usage

```bash
yallm init summarize
yallm config set api-key
yallm config set base-url https://api.openai.com/v1
yallm validate workflow.yallm
yallm run workflow.yallm --var tone=concise --input article=article.txt
yallm run workflow.yallm --input article=article.txt --out result.json
yallm test workflow.yallm
yallm lock workflow.yallm
```

`--var` passes inline values.

`--input` reads a file from disk and passes its contents as the input value.
Relative `--input` paths are resolved from the workflow file's directory.

`yallm test` runs the configured provider calls for each test case; it is not an offline assertion runner.

Test fixtures use explicit file syntax:

```yaml
tests:
  - name: returns exactly five key points
    input:
      article:
        file: fixtures/article.txt
```

Tests can also use plain inline values with no fixture files at all:

```yaml
tests:
  - name: announcement uses required sections
    input:
      change_name: the new incident escalation policy
      tone: direct and supportive
```

## Workflow Reference

Supported input types:

- `string`
- `number`
- `boolean`
- `file`

Supported output formats:

- `text`
- `json`
- `markdown`

Model fields:

- `provider`: currently `openai`
- `name`: model identifier, such as `gpt-4.1-mini`
- `temperature`: optional sampling temperature
- `max_tokens`: optional output token cap
- `json_response_format`: optional boolean for OpenAI-compatible backends that do not support `response_format`

Assertion types:

- `contains`
- `not_contains`
- `regex`
- `max_words`
- `min_words`
- `json_schema`
- `array_length`
- `equals`
- `not_empty`

## How It Works

At a high level, YALLM runs a workflow in six steps:

1. Load and validate the `.yallm` file against the workflow spec.
2. Resolve input values from `--var`, `--input`, defaults, and test fixtures.
3. Render the `system` and `user` prompt templates with Jinja.
4. Send the rendered messages to the configured provider.
5. Parse the response as text, Markdown, or JSON and validate JSON against the schema when present.
6. For `yallm test`, apply assertions to the parsed output and report pass/fail results.

Core modules:

- `yallm/spec.py`: workflow schema and validation rules
- `yallm/parser.py`: YAML loading and starter workflow generation
- `yallm/inputs.py`: CLI and fixture input resolution
- `yallm/templating.py`: prompt rendering
- `yallm/providers/`: provider abstraction and OpenAI-compatible adapter
- `yallm/outputs.py`: output parsing and JSON schema validation
- `yallm/assertions.py`: test assertion evaluation
- `yallm/runner.py`: end-to-end execution and test orchestration

## Why This Exists

Most LLM workflows get buried in application code:

- prompts live in strings,
- model settings hide in SDK calls,
- output validation is separated from the prompt,
- tests are ad hoc,
- prompt changes are hard to review in Git.

YALLM pulls that workflow into a single `.yallm` file so it can be reviewed, versioned, tested, and run from the command line.

## Examples

- [examples/summarize.yallm](examples/summarize.yallm)
- [examples/classify-support-ticket.yallm](examples/classify-support-ticket.yallm)
- [examples/extract-invoice.yallm](examples/extract-invoice.yallm)
- [examples/code-review.yallm](examples/code-review.yallm)
- [examples/plan-learning-sprint.yallm](examples/plan-learning-sprint.yallm)
- [examples/draft-team-announcement.yallm](examples/draft-team-announcement.yallm)

## Roadmap

Version `0.1` focuses on:

- YAML workflow parsing,
- CLI validation and execution,
- OpenAI-compatible providers,
- JSON output validation,
- prompt tests and assertions,
- reproducibility lockfiles.

Future versions can add:

- richer fixture support,
- multiple provider adapters,
- streaming output,
- run history,
- cost and latency tracking.

## Contributing

1. Install the project with `python -m pip install ".[dev]"`.
2. Run the test suite with `python -m pytest`.
3. Keep workflows and tests readable.
4. Prefer small, reviewable changes.

## License

MIT
