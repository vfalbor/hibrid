"""Almacén de modelos: si Ollama responde 404 (modelo no descargado en la caché local),
hibrid ejecuta HIBRID_TRAER_CMD <modelo> (modelos.sh traer, NAS -> disco) y reintenta."""
import json
import os
import shlex
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import httpx
import pytest
import respx
from fastapi.testclient import TestClient

from backend import aliases, db, main
from backend.config import settings

OLLAMA = "http://ollama.test:11434"
YAML = f"""
ollama: {OLLAMA}
aliases:
  menu: {{model: big:26b, fallback: [small:4b]}}
  resumir: {{model: small:4b}}
  embed: {{model: emb:0.6b, kind: embeddings}}
"""
NOT_FOUND = {"error": {"message": "model 'big:26b' not found"}}


def _chat_ok(model):
    return {"id": "x", "object": "chat.completion", "created": 1, "model": model,
            "choices": [{"index": 0, "message": {"role": "assistant", "content": "ok"},
                         "finish_reason": "stop"}], "usage": {}}


def _cmd(code: int, log: str | None = None, sleep: float = 0) -> str:
    """Orden falsa de «traer»: apunta el modelo recibido y sale con `code`."""
    py = (f"import sys,time; time.sleep({sleep}); "
          + (f"open({log!r},'a').write(sys.argv[1]+'\\n'); " if log else "")
          + f"sys.exit({code})")
    return f"{shlex.quote(sys.executable)} -c {shlex.quote(py)}"


@pytest.fixture
def client(tmp_path, monkeypatch):
    p = tmp_path / "alias.yaml"
    p.write_text(YAML)
    monkeypatch.setattr(settings, "db_path", str(tmp_path / "t.db"))
    monkeypatch.delenv("HIBRID_TRAER_CMD", raising=False)
    db.init()
    main.STATE["aliases"] = aliases.load(str(p))
    yield TestClient(main.app)
    main.STATE.pop("aliases", None)


@pytest.fixture
def ollama():
    with respx.mock(base_url=OLLAMA, assert_all_called=False) as m:
        m.post("/api/generate").respond(200, json={})
        m.post("/api/embed").respond(200, json={})
        yield m


def _models(route):
    return [json.loads(c.request.content)["model"] for c in route.calls]


def test_cold_model_is_fetched_then_retried(client, ollama, tmp_path, monkeypatch):
    log = tmp_path / "traidos.txt"
    monkeypatch.setenv("HIBRID_TRAER_CMD", _cmd(0, str(log)))
    route = ollama.post("/v1/chat/completions")
    route.side_effect = [httpx.Response(404, json=NOT_FOUND),
                         httpx.Response(200, json=_chat_ok("big:26b"))]
    r = client.post("/v1/chat/completions",
                    json={"model": "menu", "messages": [{"role": "user", "content": "x"}]})
    assert r.status_code == 200
    assert r.headers["x-hibrid-model"] == "big:26b"          # no cae al respaldo
    assert _models(route) == ["big:26b", "big:26b"]
    assert log.read_text().split() == ["big:26b"]


def test_fetch_failure_falls_back(client, ollama, tmp_path, monkeypatch):
    log = tmp_path / "traidos.txt"
    monkeypatch.setenv("HIBRID_TRAER_CMD", _cmd(2, str(log)))   # 2 = no está en la NAS
    route = ollama.post("/v1/chat/completions")
    route.side_effect = [httpx.Response(404, json=NOT_FOUND),
                         httpx.Response(200, json=_chat_ok("small:4b"))]
    r = client.post("/v1/chat/completions",
                    json={"model": "menu", "messages": [{"role": "user", "content": "x"}]})
    assert r.status_code == 200
    assert r.headers["x-hibrid-model"] == "small:4b"
    assert _models(route) == ["big:26b", "small:4b"]
    assert log.read_text().split() == ["big:26b"]


def test_fetch_only_once_per_model(client, ollama, tmp_path, monkeypatch):
    """Si tras traerlo Ollama sigue dando 404, no se entra en bucle: se pasa al respaldo."""
    log = tmp_path / "traidos.txt"
    monkeypatch.setenv("HIBRID_TRAER_CMD", _cmd(0, str(log)))
    route = ollama.post("/v1/chat/completions")
    route.side_effect = [httpx.Response(404, json=NOT_FOUND), httpx.Response(404, json=NOT_FOUND),
                         httpx.Response(200, json=_chat_ok("small:4b"))]
    r = client.post("/v1/chat/completions",
                    json={"model": "menu", "messages": [{"role": "user", "content": "x"}]})
    assert r.status_code == 200
    assert _models(route) == ["big:26b", "big:26b", "small:4b"]
    assert log.read_text().split() == ["big:26b"]


def test_without_cmd_behaviour_is_unchanged(client, ollama):
    route = ollama.post("/v1/chat/completions")
    route.side_effect = [httpx.Response(404, json=NOT_FOUND),
                         httpx.Response(200, json=_chat_ok("small:4b"))]
    r = client.post("/v1/chat/completions",
                    json={"model": "menu", "messages": [{"role": "user", "content": "x"}]})
    assert r.status_code == 200
    assert _models(route) == ["big:26b", "small:4b"]


def test_other_errors_do_not_fetch(client, ollama, tmp_path, monkeypatch):
    log = tmp_path / "traidos.txt"
    monkeypatch.setenv("HIBRID_TRAER_CMD", _cmd(0, str(log)))
    route = ollama.post("/v1/chat/completions")
    route.side_effect = [httpx.Response(500, json={"error": {"message": "oom"}}),
                         httpx.Response(200, json=_chat_ok("small:4b"))]
    client.post("/v1/chat/completions",
                json={"model": "menu", "messages": [{"role": "user", "content": "x"}]})
    assert not log.exists()


def test_cold_model_stream(client, ollama, tmp_path, monkeypatch):
    monkeypatch.setenv("HIBRID_TRAER_CMD", _cmd(0))
    sse = b'data: {"choices":[{"delta":{"content":"ok"}}]}\n\ndata: [DONE]\n\n'
    route = ollama.post("/v1/chat/completions")
    route.side_effect = [httpx.Response(404, json=NOT_FOUND),
                         httpx.Response(200, content=sse,
                                        headers={"content-type": "text/event-stream"})]
    with client.stream("POST", "/v1/chat/completions",
                       json={"model": "resumir", "stream": True,
                             "messages": [{"role": "user", "content": "x"}]}) as r:
        assert r.status_code == 200
        assert b"".join(r.iter_bytes()) == sse
    assert _models(route) == ["small:4b", "small:4b"]


def test_cold_embeddings_model(client, ollama, monkeypatch):
    monkeypatch.setenv("HIBRID_TRAER_CMD", _cmd(0))
    route = ollama.post("/v1/embeddings")
    route.side_effect = [httpx.Response(404, json=NOT_FOUND),
                         httpx.Response(200, json={"object": "list", "data": [
                             {"object": "embedding", "index": 0, "embedding": [0.5]}],
                             "model": "emb:0.6b", "usage": {}})]
    r = client.post("/v1/embeddings", json={"model": "embed", "input": "hola"})
    assert r.status_code == 200
    assert r.json()["data"][0]["embedding"] == [0.5]


@pytest.mark.anyio
async def test_fetch_timeout_returns_false(monkeypatch):
    monkeypatch.setenv("HIBRID_TRAER_CMD", _cmd(0, sleep=5))
    monkeypatch.setenv("HIBRID_TRAER_TIMEOUT", "0.5")
    assert await aliases.fetch_model("x:1b") is False


@pytest.mark.anyio
async def test_fetch_missing_binary_returns_false(monkeypatch):
    monkeypatch.setenv("HIBRID_TRAER_CMD", "/no/existe/modelos.sh traer")
    assert await aliases.fetch_model("x:1b") is False


@pytest.mark.anyio
async def test_fetch_without_cmd_returns_false(monkeypatch):
    monkeypatch.delenv("HIBRID_TRAER_CMD", raising=False)
    assert await aliases.fetch_model("x:1b") is False
