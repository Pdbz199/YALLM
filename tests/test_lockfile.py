from pathlib import Path
from datetime import datetime

from yallm.lockfile import build_lockfile, write_lockfile
from yallm.parser import load_workflow


def test_write_lockfile_uses_yallm_lock_suffix(tmp_path: Path) -> None:
    workflow_path = tmp_path / "demo.yallm"
    workflow_path.write_text(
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

    workflow = load_workflow(workflow_path)
    lock_path = write_lockfile(workflow_path, workflow)

    assert lock_path.name == "demo.yallm.lock"


def test_build_lockfile_includes_hashes_and_metadata(tmp_path: Path) -> None:
    workflow_path = tmp_path / "demo.yallm"
    workflow_path.write_text(
        """version: "0.1"
name: demo
model:
  provider: openai
  name: gpt-4.1-mini
prompt:
  system: Return JSON
  user: Hello
output:
  format: json
  schema:
    type: object
    properties:
      message:
        type: string
""",
        encoding="utf-8",
    )

    workflow = load_workflow(workflow_path)
    data = build_lockfile(workflow_path, workflow)

    assert data["workflow_file"] == "demo.yallm"
    assert data["provider"] == "openai"
    assert data["model"] == "gpt-4.1-mini"
    assert data["package_version"]
    assert len(data["workflow_hash"]) == 64
    assert len(data["prompt_hash"]) == 64
    assert len(data["schema_hash"]) == 64
    datetime.fromisoformat(data["created_at"])
