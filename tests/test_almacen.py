"""Almacén de modelos: si Ollama responde 404 al modelo principal de un alias (no está en
disco), hibrid lanza en segundo plano HIBRID_ASEGURAR_CMD <modelo> (modelos.sh asegurar) y
responde con el respaldo, o espera un tiempo acotado si no lo hay (503 + Retry-After)."""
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
  codigo: {{model: big:26b, fallback: [other:20b]}}
  lento: {{model: big:26b, fallback: [small:4b], espera: 10}}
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
    monkeypatch.delenv("HIBRID_ASEGURAR_CMD", raising=False)
    monkeypatch.delenv("HIBRID_ASEGURAR_ESPERA", raising=False)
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


@pytest.fixture
def anyio_backend():
    return "asyncio"


@pytest.fixture(autouse=True)
def _reset_ensure():
    aliases._ensure_tasks.clear()
    aliases._ensure_failed.clear()
    yield
    aliases._ensure_tasks.clear()
    aliases._ensure_failed.clear()


def _msg(alias, **extra):
    return {"model": alias, "messages": [{"role": "user", "content": "x"}], **extra}


def test_cold_primary_with_fallback_answers_now(client, ollama, monkeypatch):
    """Con respaldo y sin espera: responde ya el respaldo y avisa de que el principal viene."""
    monkeypatch.setenv("HIBRID_ASEGURAR_CMD", _cmd(0, sleep=3))
    route = ollama.post("/v1/chat/completions")
    route.side_effect = [httpx.Response(404, json=NOT_FOUND),
                         httpx.Response(200, json=_chat_ok("small:4b"))]
    r = client.post("/v1/chat/completions", json=_msg("menu"))
    assert r.status_code == 200
    assert r.headers["x-hibrid-model"] == "small:4b"
    assert r.headers["x-hibrid-trayendo"] == "big:26b"
    assert r.headers["x-hibrid-fallback"] == "big:26b,small:4b"


def test_request_espera_waits_for_primary(client, ollama, tmp_path, monkeypatch):
    log = tmp_path / "traidos.txt"
    monkeypatch.setenv("HIBRID_ASEGURAR_CMD", _cmd(0, str(log)))
    route = ollama.post("/v1/chat/completions")
    route.side_effect = [httpx.Response(404, json=NOT_FOUND),
                         httpx.Response(200, json=_chat_ok("big:26b"))]
    r = client.post("/v1/chat/completions", json=_msg("menu", hibrid={"espera": 10}))
    assert r.status_code == 200
    assert r.headers["x-hibrid-model"] == "big:26b"          # no cae al respaldo
    assert "x-hibrid-trayendo" not in r.headers
    assert _models(route) == ["big:26b", "big:26b"]
    assert log.read_text().split() == ["big:26b"]


def test_alias_espera_from_yaml(client, ollama, monkeypatch):
    monkeypatch.setenv("HIBRID_ASEGURAR_CMD", _cmd(0))
    route = ollama.post("/v1/chat/completions")
    route.side_effect = [httpx.Response(404, json=NOT_FOUND),
                         httpx.Response(200, json=_chat_ok("big:26b"))]
    r = client.post("/v1/chat/completions", json=_msg("lento"))
    assert r.headers["x-hibrid-model"] == "big:26b"
    assert _models(route) == ["big:26b", "big:26b"]


def test_espera_exhausted_falls_back(client, ollama, monkeypatch):
    monkeypatch.setenv("HIBRID_ASEGURAR_CMD", _cmd(0, sleep=5))
    route = ollama.post("/v1/chat/completions")
    route.side_effect = [httpx.Response(404, json=NOT_FOUND),
                         httpx.Response(200, json=_chat_ok("small:4b"))]
    r = client.post("/v1/chat/completions", json=_msg("menu", hibrid={"espera": 0.3}))
    assert r.headers["x-hibrid-model"] == "small:4b"
    assert r.headers["x-hibrid-trayendo"] == "big:26b"


def test_no_fallback_waits_then_retries(client, ollama, tmp_path, monkeypatch):
    log = tmp_path / "traidos.txt"
    monkeypatch.setenv("HIBRID_ASEGURAR_CMD", _cmd(0, str(log), sleep=0.5))
    route = ollama.post("/v1/chat/completions")
    route.side_effect = [httpx.Response(404, json=NOT_FOUND),
                         httpx.Response(200, json=_chat_ok("small:4b"))]
    r = client.post("/v1/chat/completions", json=_msg("resumir"))
    assert r.status_code == 200
    assert _models(route) == ["small:4b", "small:4b"]
    assert log.read_text().split() == ["small:4b"]


def test_no_fallback_timeout_gives_503(client, ollama, monkeypatch):
    monkeypatch.setenv("HIBRID_ASEGURAR_CMD", _cmd(0, sleep=5))
    monkeypatch.setenv("HIBRID_ASEGURAR_ESPERA", "0.3")
    ollama.post("/v1/chat/completions").respond(404, json=NOT_FOUND)
    r = client.post("/v1/chat/completions", json=_msg("resumir"))
    assert r.status_code == 503
    assert r.headers["retry-after"] == "60"
    assert r.headers["x-hibrid-trayendo"] == "small:4b"
    assert r.json()["error"]["type"] == "model_fetching"


def test_fetch_failure_falls_back(client, ollama, tmp_path, monkeypatch):
    log = tmp_path / "traidos.txt"
    monkeypatch.setenv("HIBRID_ASEGURAR_CMD", _cmd(2, str(log)))   # 2 = no está en ningún sitio
    route = ollama.post("/v1/chat/completions")
    route.side_effect = [httpx.Response(404, json=NOT_FOUND),
                         httpx.Response(200, json=_chat_ok("small:4b"))]
    r = client.post("/v1/chat/completions", json=_msg("menu", hibrid={"espera": 10}))
    assert r.status_code == 200
    assert r.headers["x-hibrid-model"] == "small:4b"
    assert "x-hibrid-trayendo" not in r.headers
    assert _models(route) == ["big:26b", "small:4b"]
    assert log.read_text().split() == ["big:26b"]


def test_fetch_failure_without_fallback_returns_404(client, ollama, monkeypatch):
    monkeypatch.setenv("HIBRID_ASEGURAR_CMD", _cmd(2))
    ollama.post("/v1/chat/completions").respond(404, json=NOT_FOUND)
    r = client.post("/v1/chat/completions", json=_msg("resumir"))
    assert r.status_code == 404


def test_fetch_only_once_per_model(client, ollama, tmp_path, monkeypatch):
    """Si tras traerlo Ollama sigue dando 404, no se entra en bucle: se pasa al respaldo."""
    log = tmp_path / "traidos.txt"
    monkeypatch.setenv("HIBRID_ASEGURAR_CMD", _cmd(0, str(log)))
    route = ollama.post("/v1/chat/completions")
    route.side_effect = [httpx.Response(404, json=NOT_FOUND), httpx.Response(404, json=NOT_FOUND),
                         httpx.Response(200, json=_chat_ok("small:4b"))]
    r = client.post("/v1/chat/completions", json=_msg("menu", hibrid={"espera": 10}))
    assert r.status_code == 200
    assert _models(route) == ["big:26b", "big:26b", "small:4b"]
    assert log.read_text().split() == ["big:26b"]


def test_missing_fallback_is_not_fetched(client, ollama, tmp_path, monkeypatch):
    """Un respaldo ausente no se trae (echaría al pesado actual): solo el principal."""
    log = tmp_path / "traidos.txt"
    monkeypatch.setenv("HIBRID_ASEGURAR_CMD", _cmd(0, str(log), sleep=0.3))
    route = ollama.post("/v1/chat/completions")
    route.side_effect = [httpx.Response(404, json=NOT_FOUND),
                         httpx.Response(404, json={"error": {"message": "other not found"}}),
                         httpx.Response(200, json=_chat_ok("big:26b"))]
    r = client.post("/v1/chat/completions", json=_msg("codigo"))
    assert r.status_code == 200
    assert _models(route) == ["big:26b", "other:20b", "big:26b"]
    assert log.read_text().split() == ["big:26b"]


def test_without_cmd_behaviour_is_unchanged(client, ollama):
    route = ollama.post("/v1/chat/completions")
    route.side_effect = [httpx.Response(404, json=NOT_FOUND),
                         httpx.Response(200, json=_chat_ok("small:4b"))]
    r = client.post("/v1/chat/completions", json=_msg("menu"))
    assert r.status_code == 200
    assert "x-hibrid-trayendo" not in r.headers
    assert _models(route) == ["big:26b", "small:4b"]


def test_other_errors_do_not_fetch(client, ollama, tmp_path, monkeypatch):
    log = tmp_path / "traidos.txt"
    monkeypatch.setenv("HIBRID_ASEGURAR_CMD", _cmd(0, str(log)))
    route = ollama.post("/v1/chat/completions")
    route.side_effect = [httpx.Response(500, json={"error": {"message": "oom"}}),
                         httpx.Response(200, json=_chat_ok("small:4b"))]
    client.post("/v1/chat/completions", json=_msg("menu"))
    assert not log.exists()


def test_cold_model_stream(client, ollama, monkeypatch):
    monkeypatch.setenv("HIBRID_ASEGURAR_CMD", _cmd(0))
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
    monkeypatch.setenv("HIBRID_ASEGURAR_CMD", _cmd(0))
    route = ollama.post("/v1/embeddings")
    route.side_effect = [httpx.Response(404, json=NOT_FOUND),
                         httpx.Response(200, json={"object": "list", "data": [
                             {"object": "embedding", "index": 0, "embedding": [0.5]}],
                             "model": "emb:0.6b", "usage": {}})]
    r = client.post("/v1/embeddings", json={"model": "embed", "input": "hola"})
    assert r.status_code == 200
    assert r.json()["data"][0]["embedding"] == [0.5]


def test_alias_espera_is_parsed(tmp_path):
    p = tmp_path / "a.yaml"
    p.write_text(YAML)
    t = aliases.load(str(p))
    assert t.get("lento").espera == 10.0
    assert t.get("menu").espera is None
    assert t.get("lento").to_dict()["espera"] == 10.0


@pytest.mark.anyio
async def test_legacy_traer_cmd_still_works(monkeypatch, tmp_path):
    log = tmp_path / "l.txt"
    monkeypatch.delenv("HIBRID_ASEGURAR_CMD", raising=False)
    monkeypatch.setenv("HIBRID_TRAER_CMD", _cmd(0, str(log)))
    assert await aliases.fetch_model("x:1b") is True
    assert log.read_text().split() == ["x:1b"]


@pytest.mark.anyio
async def test_asegurar_cmd_preferred(monkeypatch, tmp_path):
    log = tmp_path / "l.txt"
    monkeypatch.setenv("HIBRID_TRAER_CMD", _cmd(1))
    monkeypatch.setenv("HIBRID_ASEGURAR_CMD", _cmd(0, str(log)))
    assert await aliases.fetch_model("x:1b") is True


@pytest.mark.anyio
async def test_concurrent_ensures_share_one_run(monkeypatch, tmp_path):
    log = tmp_path / "l.txt"
    monkeypatch.setenv("HIBRID_ASEGURAR_CMD", _cmd(0, str(log), sleep=0.3))
    t1 = aliases.ensure_model("x:1b")
    t2 = aliases.ensure_model("x:1b")
    assert t1 is t2
    assert aliases.ensuring() == ["x:1b"]
    assert await aliases.wait_ensure(t1, 5) is True
    assert log.read_text().split() == ["x:1b"]
    assert aliases.ensuring() == []


@pytest.mark.anyio
async def test_failed_ensure_has_cooldown(monkeypatch):
    monkeypatch.setenv("HIBRID_ASEGURAR_CMD", _cmd(2))
    assert await aliases.fetch_model("x:1b") is False
    assert aliases.ensure_model("x:1b") is None              # no se insiste enseguida
    monkeypatch.setenv("HIBRID_ASEGURAR_REINTENTO", "0")
    t = aliases.ensure_model("x:1b")
    assert t is not None
    assert await aliases.wait_ensure(t, 10) is False


@pytest.mark.anyio
async def test_wait_ensure_zero_does_not_block(monkeypatch):
    monkeypatch.setenv("HIBRID_ASEGURAR_CMD", _cmd(0, sleep=2))
    t = aliases.ensure_model("x:1b")
    assert await aliases.wait_ensure(t, 0) is None
    assert await aliases.wait_ensure(t, 0.1) is None          # shield: no se cancela
    assert not t.cancelled()
    assert await aliases.wait_ensure(t, 10) is True


@pytest.mark.anyio
async def test_fetch_timeout_returns_false(monkeypatch):
    monkeypatch.setenv("HIBRID_ASEGURAR_CMD", _cmd(0, sleep=5))
    monkeypatch.setenv("HIBRID_TRAER_TIMEOUT", "0.5")
    assert await aliases.fetch_model("x:1b") is False


@pytest.mark.anyio
async def test_fetch_missing_binary_returns_false(monkeypatch):
    monkeypatch.setenv("HIBRID_ASEGURAR_CMD", "/no/existe/modelos.sh asegurar")
    assert await aliases.fetch_model("x:1b") is False


@pytest.mark.anyio
async def test_fetch_without_cmd_returns_false(monkeypatch):
    monkeypatch.delenv("HIBRID_TRAER_CMD", raising=False)
    monkeypatch.delenv("HIBRID_ASEGURAR_CMD", raising=False)
    assert await aliases.fetch_model("x:1b") is False
