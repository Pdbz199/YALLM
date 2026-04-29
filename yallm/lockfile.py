from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from yallm import __version__
from yallm.spec import WorkflowSpec


def build_lockfile(workflow_path: Path, workflow: WorkflowSpec) -> dict[str, Any]:
    schema = workflow.output.json_schema if workflow.output else None
    prompt_payload = {
        "system": workflow.prompt.system,
        "user": workflow.prompt.user,
    }
    return {
        "version": workflow.version,
        "workflow_file": workflow_path.name,
        "workflow_hash": _sha256_bytes(workflow_path.read_bytes()),
        "prompt_hash": _sha256_json(prompt_payload),
        "provider": workflow.model.provider,
        "model": workflow.model.name,
        "schema_hash": _sha256_json(schema) if schema is not None else None,
        "package_version": __version__,
        "created_at": datetime.now(timezone.utc).isoformat(),
    }


def write_lockfile(workflow_path: Path, workflow: WorkflowSpec) -> Path:
    lock_path = workflow_path.with_name(f"{workflow_path.name}.lock")
    data = build_lockfile(workflow_path, workflow)
    lock_path.write_text(json.dumps(data, indent=2), encoding="utf-8")
    return lock_path


def _sha256_json(value: Any) -> str:
    return _sha256_bytes(json.dumps(value, sort_keys=True).encode("utf-8"))


def _sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()
