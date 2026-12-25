"""Regression checks for El-Klam-3la-Eh config consistency and API security defaults."""

from pathlib import Path
import importlib
import sys

import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def test_scratch_config_has_no_duplicate_char_vocab_alias():
    cfg = yaml.safe_load((ROOT / "configs" / "scratch.yaml").read_text(encoding="utf-8"))
    paths = cfg["paths"]
    assert "character_vocab" in paths
    assert "char_vocab" not in paths
    assert (ROOT / paths["character_vocab"]).exists()


def test_api_server_cors_defaults_and_lazy_init(monkeypatch):
    monkeypatch.delenv("CORS_ALLOW_ORIGINS", raising=False)
    import src.inference.api_server as api_server

    importlib.reload(api_server)
    assert api_server._CORS_ORIGINS == ["http://localhost:3000", "http://127.0.0.1:3000"]
    assert api_server._PIPELINE is None
    assert api_server.health()["status"] == "ok"

    monkeypatch.setenv("CORS_ALLOW_ORIGINS", "https://example.com, https://app.example.com")
    importlib.reload(api_server)
    assert api_server._CORS_ORIGINS == ["https://example.com", "https://app.example.com"]
