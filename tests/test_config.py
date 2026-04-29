from pathlib import Path

from yallm.config import get_config_path, resolve_openai_settings, save_config


def test_resolve_openai_settings_reads_nearest_dotenv(
    monkeypatch,
    tmp_path: Path,
) -> None:
    root = tmp_path / "project"
    workflow_dir = root / "examples"
    workflow_dir.mkdir(parents=True)
    (root / ".env").write_text(
        "OPENAI_API_KEY=from-dotenv\nOPENAI_BASE_URL=https://dotenv.example/v1\n",
        encoding="utf-8",
    )
    workflow_path = workflow_dir / "demo.yallm"
    workflow_path.write_text("version: '0.1'\n", encoding="utf-8")

    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("OPENAI_BASE_URL", raising=False)
    monkeypatch.setenv("YALLM_CONFIG_PATH", str(tmp_path / "config.json"))

    settings = resolve_openai_settings(workflow_path=workflow_path, cwd=root)

    assert settings.api_key == "from-dotenv"
    assert settings.base_url == "https://dotenv.example/v1"


def test_resolve_openai_settings_uses_persistent_config(
    monkeypatch,
    tmp_path: Path,
) -> None:
    config_path = tmp_path / "config.json"
    monkeypatch.setenv("YALLM_CONFIG_PATH", str(config_path))
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("OPENAI_BASE_URL", raising=False)
    save_config(
        {
            "openai_api_key": "from-config",
            "openai_base_url": "https://config.example/v1",
        }
    )

    settings = resolve_openai_settings(workflow_path=tmp_path / "demo.yallm", cwd=tmp_path)

    assert settings.api_key == "from-config"
    assert settings.base_url == "https://config.example/v1"


def test_environment_variables_override_dotenv_and_config(
    monkeypatch,
    tmp_path: Path,
) -> None:
    root = tmp_path / "project"
    root.mkdir()
    (root / ".env").write_text(
        "OPENAI_API_KEY=from-dotenv\nOPENAI_BASE_URL=https://dotenv.example/v1\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("YALLM_CONFIG_PATH", str(tmp_path / "config.json"))
    save_config(
        {
            "openai_api_key": "from-config",
            "openai_base_url": "https://config.example/v1",
        }
    )
    monkeypatch.setenv("OPENAI_API_KEY", "from-env")
    monkeypatch.setenv("OPENAI_BASE_URL", "https://env.example/v1")

    settings = resolve_openai_settings(workflow_path=root / "demo.yallm", cwd=root)

    assert settings.api_key == "from-env"
    assert settings.base_url == "https://env.example/v1"


def test_get_config_path_uses_env_override(monkeypatch, tmp_path: Path) -> None:
    path = tmp_path / "custom.json"
    monkeypatch.setenv("YALLM_CONFIG_PATH", str(path))

    assert get_config_path() == path
