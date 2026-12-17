"""Router por tarea: alias.yaml + passthrough a un Ollama simulado (respx, sin red)."""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import httpx
import pytest
import respx
from fastapi.testclient import TestClient

from backend import aliases, db, main
from backend.config import settings
from backend.schemas import ChatCompletionRequest, ChatMessage

OLLAMA = "http://ollama.test:11434"

YAML = f"""
ollama: {OLLAMA}
default_keep_alive: 10m
aliases:
  resumir: {{model: small:4b, keep_alive: 30m}}
  clasificar: {{model: small:4b, params: {{temperature: 0}}}}
  menu: {{model: big:26b, fallback: [small:4b]}}
  informe: {{model: big:20b, fallback: [auto]}}
  autocompletar: {{model: coder:1.5b, kind: completions}}
  embed: {{model: emb:0.6b, kind: embeddings, keep_alive: -1}}
  auto: {{route: auto}}
"""


def _chat_ok(model, text="hola"):
    return {"id": "x", "object": "chat.completion", "created": 1, "model": model,
            "choices": [{"index": 0, "message": {"role": "assistant", "content": text},
                         "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 5, "completion_tokens": 2, "total_tokens": 7}}


@pytest.fixture
def client(tmp_path, monkeypatch):
    p = tmp_path / "alias.yaml"
    p.write_text(YAML)
    monkeypatch.setattr(settings, "db_path", str(tmp_path / "t.db"))
    db.init()
    main.STATE["aliases"] = aliases.load(str(p))
    yield TestClient(main.app)          # sin `with`: no ejecuta el lifespan (sin red)
    main.STATE.pop("aliases", None)


@pytest.fixture
def ollama():
    with respx.mock(base_url=OLLAMA, assert_all_called=False) as m:
        m.post("/api/generate").respond(200, json={})
        m.post("/api/embed").respond(200, json={})
        yield m


def _sent(route, i=-1):
    return json.loads(route.calls[i].request.content)


# ------------------------- carga de alias.yaml -------------------------

def test_load_repo_alias_yaml():
    t = aliases.load()                   # el alias.yaml del repo debe ser válido
    for name in ("menu", "extraer", "clasificar", "resumir", "informe", "codigo",
                 "autocompletar", "vision", "ocr", "embed", "traducir", "auto"):
        assert name in t.aliases, name
    assert t.aliases["autocompletar"].kind == "completions"
    assert t.aliases["embed"].kind == "embeddings"
    assert t.aliases["auto"].is_auto


def test_invalid_kind(tmp_path):
    p = tmp_path / "a.yaml"
    p.write_text("aliases:\n  x: {model: m, kind: audio}\n")
    with pytest.raises(ValueError):
        aliases.load(str(p))


def test_env_overrides_ollama(tmp_path, monkeypatch):
    p = tmp_path / "a.yaml"
    p.write_text(YAML)
    monkeypatch.setenv("HIBRID_OLLAMA_URL", "http://otro:1/")
    assert aliases.load(str(p)).ollama == "http://otro:1"


# ------------------------- passthrough chat -------------------------

def test_alias_passthrough_rewrites_model_and_keeps_fields(client, ollama):
    r_chat = ollama.post("/v1/chat/completions").respond(200, json=_chat_ok("small:4b"))
    body = {
        "model": "resumir",
        "messages": [{"role": "user", "content": [
            {"type": "text", "text": "¿qué hay?"},
            {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAA"}}]}],
        "tools": [{"type": "function", "function": {"name": "f", "parameters": {}}}],
        "response_format": {"type": "json_schema", "json_schema": {"name": "s", "schema": {}}},
        "top_p": 0.9,
        "hibrid": {"force": "local"},
    }
    r = client.post("/v1/chat/completions", json=body)
    assert r.status_code == 200, r.text
    assert r.headers["x-hibrid-alias"] == "resumir"
    assert r.headers["x-hibrid-model"] == "small:4b"
    sent = _sent(r_chat)
    assert sent["model"] == "small:4b"
    assert sent["keep_alive"] == "30m"
    assert sent["tools"] == body["tools"]
    assert sent["response_format"] == body["response_format"]
    assert sent["messages"][0]["content"][1]["type"] == "image_url"
    assert sent["top_p"] == 0.9
    assert "hibrid" not in sent
    assert r.json()["choices"][0]["message"]["content"] == "hola"


def test_alias_params_are_defaults_not_overrides(client, ollama):
    route = ollama.post("/v1/chat/completions").respond(200, json=_chat_ok("small:4b"))
    client.post("/v1/chat/completions",
                json={"model": "clasificar", "messages": [{"role": "user", "content": "a"}]})
    assert _sent(route)["temperature"] == 0
    assert _sent(route)["keep_alive"] == "10m"          # default_keep_alive
    client.post("/v1/chat/completions", json={"model": "CLASIFICAR", "temperature": 0.5,
                                              "messages": [{"role": "user", "content": "a"}]})
    assert _sent(route)["temperature"] == 0.5


def test_alias_stream_sse(client, ollama):
    sse = (b'data: {"choices":[{"delta":{"content":"ho"}}]}\n\n'
           b'data: {"choices":[{"delta":{"content":"la"}}]}\n\n'
           b"data: [DONE]\n\n")
    route = ollama.post("/v1/chat/completions").respond(
        200, content=sse, headers={"content-type": "text/event-stream"})
    with client.stream("POST", "/v1/chat/completions", json={
            "model": "resumir", "stream": True,
            "messages": [{"role": "user", "content": "hola"}]}) as r:
        assert r.status_code == 200
        assert r.headers["content-type"].startswith("text/event-stream")
        data = b"".join(r.iter_bytes())
    assert data == sse
    assert _sent(route)["stream"] is True


def test_fallback_to_next_model_on_404(client, ollama):
    route = ollama.post("/v1/chat/completions")
    route.side_effect = [httpx.Response(404, json={"error": {"message": "model not found"}}),
                         httpx.Response(200, json=_chat_ok("small:4b"))]
    r = client.post("/v1/chat/completions",
                    json={"model": "menu", "messages": [{"role": "user", "content": "x"}]})
    assert r.status_code == 200
    assert r.headers["x-hibrid-model"] == "small:4b"
    assert r.headers["x-hibrid-fallback"] == "big:26b,small:4b"
    assert [json.loads(c.request.content)["model"] for c in route.calls] == ["big:26b", "small:4b"]


def test_client_error_is_not_retried(client, ollama):
    route = ollama.post("/v1/chat/completions").respond(400, json={"error": {"message": "bad"}})
    r = client.post("/v1/chat/completions",
                    json={"model": "menu", "messages": [{"role": "user", "content": "x"}]})
    assert r.status_code == 400
    assert route.call_count == 1


def test_ollama_down_returns_502(client, ollama):
    ollama.post("/v1/chat/completions").mock(side_effect=httpx.ConnectError("refused"))
    r = client.post("/v1/chat/completions",
                    json={"model": "resumir", "messages": [{"role": "user", "content": "x"}]})
    assert r.status_code == 502


def test_fallback_auto_uses_classic_route(client, ollama, monkeypatch):
    ollama.post("/v1/chat/completions").respond(500, json={"error": {"message": "oom"}})
    called = {}

    async def fake_classic(body, note=""):
        called["note"] = note
        return {"ok": True}

    monkeypatch.setattr(main, "_classic_chat", fake_classic)
    r = client.post("/v1/chat/completions",
                    json={"model": "informe", "messages": [{"role": "user", "content": "x"}]})
    assert r.status_code == 200 and r.json() == {"ok": True}
    assert "auto" in called["note"]


def test_auto_and_unknown_models_go_classic(client, ollama, monkeypatch):
    route = ollama.post("/v1/chat/completions")
    seen = []

    async def fake_classic(body, note=""):
        seen.append(body["model"])
        return {"classic": True}

    monkeypatch.setattr(main, "_classic_chat", fake_classic)
    for m in ("auto", "hibrid-auto", "qwen2.5:14b"):
        r = client.post("/v1/chat/completions",
                        json={"model": m, "messages": [{"role": "user", "content": "x"}]})
        assert r.json() == {"classic": True}
    assert seen == ["auto", "hibrid-auto", "qwen2.5:14b"]
    assert route.call_count == 0


def test_wrong_kind_alias_rejected(client, ollama):
    r = client.post("/v1/chat/completions",
                    json={"model": "embed", "messages": [{"role": "user", "content": "x"}]})
    assert r.status_code == 400


# ------------------------- embeddings / completions / models -------------------------

def test_embeddings_alias(client, ollama):
    route = ollama.post("/v1/embeddings").respond(200, json={
        "object": "list", "data": [{"object": "embedding", "index": 0, "embedding": [0.1]}],
        "model": "emb:0.6b", "usage": {"prompt_tokens": 1, "total_tokens": 1}})
    r = client.post("/v1/embeddings", json={"model": "embed", "input": ["hola"]})
    assert r.status_code == 200
    assert r.json()["data"][0]["embedding"] == [0.1]
    assert _sent(route)["model"] == "emb:0.6b"
    assert _sent(route)["keep_alive"] == -1


def test_completions_alias_and_raw_model(client, ollama):
    route = ollama.post("/v1/completions").respond(200, json={
        "choices": [{"text": "x = 1", "index": 0}], "usage": {}})
    r = client.post("/v1/completions",
                    json={"model": "autocompletar", "prompt": "def f(", "suffix": ")"})
    assert r.status_code == 200
    assert _sent(route)["model"] == "coder:1.5b"
    assert _sent(route)["suffix"] == ")"
    client.post("/v1/completions", json={"model": "otro:1b", "prompt": "a"})
    assert _sent(route)["model"] == "otro:1b"


def test_models_lists_aliases(client):
    ids = [m["id"] for m in client.get("/v1/models").json()["data"]]
    assert {"resumir", "clasificar", "menu", "embed", "auto"} <= set(ids)


def test_alias_is_logged(client, ollama):
    ollama.post("/v1/chat/completions").respond(200, json=_chat_ok("small:4b"))
    client.post("/v1/chat/completions",
                json={"model": "resumir", "messages": [{"role": "user", "content": "x"}]})
    m = db.metrics()
    assert m["by_alias"].get("resumir") == 1
    assert m["total"] >= 1


# ------------------------- esquemas tolerantes -------------------------

def test_schema_tolerant_content_and_extras():
    req = ChatCompletionRequest(**{
        "model": "auto",
        "messages": [
            {"role": "user", "content": [{"type": "text", "text": "hola"},
                                         {"type": "image_url", "image_url": {"url": "x"}}]},
            {"role": "assistant", "content": None,
             "tool_calls": [{"id": "1", "type": "function",
                             "function": {"name": "f", "arguments": "{}"}}]},
            {"role": "tool", "content": "ok", "tool_call_id": "1"},
        ],
        "tools": [], "response_format": {"type": "json_object"}})
    assert req.messages[0].text == "hola"
    assert req.messages[1].text == ""
    assert ChatMessage(role="user", content="a").text == "a"


def test_classic_route_builds_response_and_sse(client, monkeypatch):
    from backend.providers import GenerationResult
    from backend.schemas import Destination, RouteDecision, TaskFeatures

    async def fake_route(messages, opts, temperature, max_tokens):
        assert messages[0].text == "hola"
        d = Destination(kind="local", tier="local_free", model="m")
        feat = TaskFeatures(n_chars=4, n_tokens_est=1, language="es", has_code=False,
                            has_pii=False, complexity=0.1)
        return GenerationResult("resp", 1, 1, 0.1), RouteDecision(
            chosen=d, candidates=[d], features=feat), None, False

    monkeypatch.setattr(main, "_route_and_run", fake_route)
    msg = [{"role": "user", "content": [{"type": "text", "text": "hola"}]}]
    r = client.post("/v1/chat/completions", json={"model": "auto", "messages": msg})
    assert r.status_code == 200
    assert r.json()["choices"][0]["message"]["content"] == "resp"
    r = client.post("/v1/chat/completions", json={"model": "auto", "stream": True,
                                                  "messages": msg})
    assert r.text.endswith("data: [DONE]\n\n") and '"content": "resp"' in r.text
