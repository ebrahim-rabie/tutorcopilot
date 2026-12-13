"""Hermetic security tests: Python sandbox, SSRF guard, and path traversal checks."""

import asyncio

import pytest
from fastapi.testclient import TestClient

from app.main import create_app
from app.memory.manager import EpisodicMemory
from app.settings import Settings
from app.tools.registry import FetchURLTool, RunPythonTool, _validate_public_url
from app.tracing import load_trace


def test_run_python_executes_safe_code():
    tool = RunPythonTool()
    res = asyncio.run(tool.execute("import math\nprint(int(math.sqrt(144)))"))
    assert res.success is True
    assert res.data["stdout"].strip() == "12"


@pytest.mark.parametrize(
    "code",
    [
        "import os\nprint(os.environ)",
        "from subprocess import run\nrun(['echo', 'hi'])",
        "open('secret.txt').read()",
        "__import__('os').listdir('.')",
        "().__class__.__base__.__subclasses__()",
        "eval('1+1')",
    ],
)
def test_run_python_blocks_dangerous_code(code):
    tool = RunPythonTool()
    res = asyncio.run(tool.execute(code))
    assert res.success is False
    assert "blocked" in (res.error or "").lower()


def test_run_python_does_not_leak_secrets(monkeypatch):
    """Even if a snippet could inspect os-like state, TC_* env vars are stripped."""
    monkeypatch.setenv("TC_LLM_API_KEY", "sk-super-secret-value")
    from app.tools.registry import _safe_python_env

    env = _safe_python_env("/tmp")
    assert "TC_LLM_API_KEY" not in env
    assert not any("secret" in str(v).lower() for v in env.values())


@pytest.mark.parametrize(
    "url",
    [
        "file:///etc/passwd",
        "ftp://example.com/data",
        "http://localhost:8000/health",
        "http://127.0.0.1:8000/",
        "http://169.254.169.254/latest/meta-data/",
        "http://10.0.0.1/admin",
        "http://192.168.1.1/",
        "http://[::1]:8000/",
        "http://service.internal/secret",
    ],
)
def test_fetch_url_blocks_ssrf_targets(url):
    with pytest.raises(ValueError):
        _validate_public_url(url)

    tool = FetchURLTool()
    res = asyncio.run(tool.execute(url))
    assert res.success is False
    assert res.error


def test_path_traversal_rejected_in_trace_and_episodic(tmp_path):
    with pytest.raises(ValueError):
        load_trace(tmp_path, "../secret")
    with pytest.raises(ValueError):
        load_trace(tmp_path, "foo/bar")

    ep = EpisodicMemory(tmp_path / "episodic")
    with pytest.raises(ValueError):
        ep.load_conversation("../outside")

    settings = Settings(llm_api_key="", use_rerank=False)
    settings.trace_dir = tmp_path / "traces"
    settings.episodic_dir = tmp_path / "episodic"
    app = create_app(settings)
    client = TestClient(app)

    assert client.get("/traces/bad.id").status_code == 400
    assert client.get("/agent/conversations/bad.id").status_code == 400
