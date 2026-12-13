"""Hermetic tests for GuardrailManager wiring, rate limiting, and app instance isolation."""

from fastapi.testclient import TestClient

from app.guardrails.manager import build_guardrails
from app.index import Index
from app.main import create_app
from app.settings import Settings
from tests.helpers import FakeGenerator, HashEmbedder


def _make_isolated_client(tmp_path, **setting_overrides):
    settings = Settings(llm_api_key="", use_rerank=False)
    settings.trace_dir = tmp_path / "traces"
    settings.episodic_dir = tmp_path / "episodic"
    settings.notes_dir = tmp_path / "notes"
    settings.chunk_strategy = "recursive"
    for k, v in setting_overrides.items():
        setattr(settings, k, v)

    app = create_app(settings)
    idx = Index(settings, HashEmbedder(dim=32))
    idx.add_documents({"hybrid-retrieval.md": "RRF combines BM25 and dense search with k=60."})
    gen = FakeGenerator(answer="RRF uses k=60 [1].", citations=[1])

    app.dependency_overrides[app.state.get_index_dep] = lambda: idx
    app.dependency_overrides[app.state.get_generator_dep] = lambda: gen
    app.state.index = idx
    app.state.generator = gen
    return app, TestClient(app)


def test_validate_input_uses_agent_max_input_chars_and_allows_code_terms(tmp_path):
    settings = Settings(llm_api_key="", agent_max_input_chars=20)
    gm = build_guardrails(settings, FakeGenerator())

    ok, err = gm.validate_input("How does eval() work?")
    assert ok is False and "max 20" in (err or "")

    settings2 = Settings(llm_api_key="", agent_max_input_chars=200)
    gm2 = build_guardrails(settings2, FakeGenerator())
    ok2, err2 = gm2.validate_input("How does Python eval() differ from ast.literal_eval()?")
    assert ok2 is True and err2 is None

    ok3, err3 = gm2.validate_input("hello <script>alert(1)</script>")
    assert ok3 is False and "suspicious" in (err3 or "").lower()


def test_ask_enforces_input_validation_and_rate_limit(tmp_path):
    _app, client = _make_isolated_client(tmp_path, rate_limit_requests=2, rate_limit_refill=0.0)

    bad = client.post("/ask", json={"question": "<script>alert(1)</script>"})
    assert bad.status_code == 400

    # Remaining token allows 1 request, next request exceeds bucket capacity
    r1 = client.post("/ask", json={"question": "What is RRF?"})
    assert r1.status_code == 200
    r2 = client.post("/ask", json={"question": "What is RRF?"})
    assert r2.status_code == 429


def test_agent_routes_enforce_guardrails_and_app_isolation(tmp_path):
    app_a, client_a = _make_isolated_client(tmp_path / "a", rate_limit_requests=50)
    _app_b, client_b = _make_isolated_client(tmp_path / "b", rate_limit_requests=50)

    # XSS rejected on /agent/ask
    bad = client_a.post("/agent/ask", json={"question": "javascript:alert(1)"})
    assert bad.status_code == 400

    # Mutate memory on app_a and verify app_b stays completely isolated (no global app leakage)
    cid = app_a.state.memory.start_conversation("conv_a")
    app_a.state.memory.add_turn("Explain RRF", "RRF merges ranks.", ["search_knowledge"], conv_id=cid)
    app_a.state.memory.end_conversation(conv_id=cid)

    convs_a = client_a.get("/agent/conversations").json()["conversations"]
    convs_b = client_b.get("/agent/conversations").json()["conversations"]
    assert len(convs_a) == 1 and convs_a[0]["conversation_id"] == "conv_a"
    assert convs_b == []
