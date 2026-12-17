"""Router por TAREA: alias (menu, resumir, clasificar...) -> modelo concreto de Ollama.

Las apps piden `model: "<tarea>"` y hibrid reenvía el cuerpo tal cual (passthrough)
al endpoint OpenAI-compatible de Ollama cambiando solo `model` (y añadiendo
keep_alive y parámetros por defecto del alias). Así se soporta todo lo que Ollama
soporte —stream SSE, tools, imágenes, response_format/json_schema— sin que hibrid
tenga que modelarlo.

La tabla vive en alias.yaml (ruta configurable con HIBRID_ALIASES).
"""
from __future__ import annotations

import asyncio
import os
import shlex
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, AsyncIterator, Optional

import httpx
import yaml

DEFAULT_PATH = Path(__file__).resolve().parent.parent / "alias.yaml"
AUTO = "auto"
KINDS = ("chat", "completions", "embeddings")
_ENDPOINT = {"chat": "/v1/chat/completions", "completions": "/v1/completions",
             "embeddings": "/v1/embeddings"}


@dataclass
class Alias:
    name: str
    model: Optional[str] = None
    kind: str = "chat"
    keep_alive: Any = None
    fallback: list[str] = field(default_factory=list)
    params: dict = field(default_factory=dict)
    route: str = "passthrough"          # passthrough | auto

    @property
    def is_auto(self) -> bool:
        return self.route == AUTO

    def to_dict(self) -> dict:
        return {"alias": self.name, "model": self.model, "kind": self.kind,
                "keep_alive": self.keep_alive, "fallback": self.fallback,
                "params": self.params, "route": self.route}


@dataclass
class AliasTable:
    ollama: str = "http://localhost:11434"
    aliases: dict[str, Alias] = field(default_factory=dict)
    path: Optional[str] = None

    def get(self, name: Optional[str]) -> Optional[Alias]:
        if not name:
            return None
        return self.aliases.get(name.strip().lower())


def load(path: Optional[str] = None) -> AliasTable:
    p = Path(path or os.getenv("HIBRID_ALIASES") or DEFAULT_PATH)
    if not p.exists():
        return AliasTable(path=str(p))
    raw = yaml.safe_load(p.read_text(encoding="utf-8")) or {}
    ollama = os.getenv("HIBRID_OLLAMA_URL") or raw.get("ollama") or "http://localhost:11434"
    default_ka = raw.get("default_keep_alive")
    table = AliasTable(ollama=str(ollama).rstrip("/"), path=str(p))
    for name, spec in (raw.get("aliases") or {}).items():
        spec = spec or {}
        if isinstance(spec, str):               # forma corta: alias: modelo
            spec = {"model": spec}
        kind = spec.get("kind", "chat")
        if kind not in KINDS:
            raise ValueError(f"alias {name}: kind '{kind}' no válido ({KINDS})")
        route = spec.get("route", "passthrough")
        if str(name).lower() == AUTO:
            route = AUTO
        fb = spec.get("fallback") or []
        if isinstance(fb, str):
            fb = [fb]
        a = Alias(name=str(name).lower(), model=spec.get("model"), kind=kind,
                  keep_alive=spec.get("keep_alive", default_ka),
                  fallback=[str(x) for x in fb], params=dict(spec.get("params") or {}),
                  route=route)
        if a.route != AUTO and not a.model:
            raise ValueError(f"alias {name}: falta 'model'")
        table.aliases[a.name] = a
    return table


# ---------------------------------------------------------------------------
# Passthrough a Ollama
# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# Almacén de modelos (NAS -> caché local en disco)
# ---------------------------------------------------------------------------
# Si Ollama responde 404 (modelo no descargado), se ejecuta `HIBRID_TRAER_CMD <modelo>`
# (en el Mac: ~/Servidor/sistema/scripts/modelos.sh traer) y se reintenta UNA vez ese
# mismo modelo. Si la orden falla o tarda más de HIBRID_TRAER_TIMEOUT s se sigue con los
# respaldos como antes. Sin HIBRID_TRAER_CMD el comportamiento no cambia.
_fetch_locks: dict[str, asyncio.Lock] = {}


async def fetch_model(model: str) -> bool:
    """Trae `model` a la caché local de Ollama. True si la orden terminó con código 0.
    Peticiones simultáneas del mismo modelo esperan a una sola ejecución."""
    cmd = os.getenv("HIBRID_TRAER_CMD", "").strip()
    if not cmd or not model:
        return False
    timeout = float(os.getenv("HIBRID_TRAER_TIMEOUT", "1800"))
    lock = _fetch_locks.setdefault(model, asyncio.Lock())
    async with lock:
        t0 = time.perf_counter()
        try:
            proc = await asyncio.create_subprocess_exec(
                *shlex.split(cmd), model, stdin=asyncio.subprocess.DEVNULL,
                stdout=asyncio.subprocess.DEVNULL, stderr=asyncio.subprocess.PIPE)
        except OSError as e:
            print(f"[hibrid] traer {model}: no se pudo ejecutar ({e})")
            return False
        try:
            _, err = await asyncio.wait_for(proc.communicate(), timeout)
        except asyncio.TimeoutError:
            proc.kill()
            await proc.wait()
            print(f"[hibrid] traer {model}: sin terminar tras {timeout:.0f} s; se cancela")
            return False
        dt = time.perf_counter() - t0
        tail = (err or b"").decode("utf-8", "replace").strip().splitlines()[-1:] or [""]
        print(f"[hibrid] traer {model}: código {proc.returncode} en {dt:.1f} s {tail[0]}")
        return proc.returncode == 0


class UpstreamError(Exception):
    def __init__(self, status: int, body: Any, model: str):
        super().__init__(f"{model}: HTTP {status}")
        self.status = status
        self.body = body
        self.model = model


def build_body(alias: Alias, body: dict, model: str) -> dict:
    out = dict(body)
    for k, v in alias.params.items():
        out.setdefault(k, v)
    out["model"] = model
    out.pop("hibrid", None)                    # extensión propia: no se reenvía
    if alias.keep_alive is not None:
        out.setdefault("keep_alive", alias.keep_alive)
    return out


def candidates(alias: Alias) -> list[str]:
    """Modelo principal + respaldos de Ollama (sin 'auto', que se trata aparte)."""
    return [alias.model] + [m for m in alias.fallback if m != AUTO]


def _retryable(status: int) -> bool:
    # 404 = modelo no descargado; 5xx = Ollama caído/OOM. 4xx restantes = error del cliente.
    return status == 404 or status >= 500


async def refresh_keep_alive(base: str, alias: Alias, model: str,
                             client: Optional[httpx.AsyncClient] = None) -> None:
    """El endpoint /v1 de Ollama puede ignorar keep_alive: tras la llamada se fija vía la
    API nativa (petición vacía = solo ajusta la caducidad del modelo ya cargado)."""
    if alias.keep_alive is None:
        return
    if alias.kind == "embeddings":
        url, payload = f"{base}/api/embed", {"model": model, "input": "",
                                             "keep_alive": alias.keep_alive}
    else:
        url, payload = f"{base}/api/generate", {"model": model,
                                                "keep_alive": alias.keep_alive}
    try:
        if client is not None:
            await client.post(url, json=payload, timeout=30.0)
        else:
            async with httpx.AsyncClient(timeout=30.0) as c:
                await c.post(url, json=payload)
    except Exception:
        pass


@dataclass
class ProxyResult:
    model: str
    status: int
    json: Optional[dict] = None
    stream: Optional[AsyncIterator[bytes]] = None
    attempts: list[str] = field(default_factory=list)
    latency_s: float = 0.0

    @property
    def usage(self) -> dict:
        return (self.json or {}).get("usage") or {}


async def forward(table: AliasTable, alias: Alias, body: dict, kind: str,
                  timeout: float = 600.0) -> ProxyResult:
    """Envía `body` a Ollama con el modelo del alias, probando los respaldos en orden.
    Si `body.stream` es verdadero devuelve un iterador de bytes SSE (el cliente httpx
    se cierra al agotarlo). Lanza UpstreamError si fallan todos los candidatos."""
    url = table.ollama + _ENDPOINT[kind]
    stream = bool(body.get("stream")) and kind != "embeddings"
    attempts: list[str] = []
    last: Optional[UpstreamError] = None
    t0 = time.perf_counter()
    queue = candidates(alias)
    fetched: set[str] = set()                   # modelos ya traídos del almacén (1 vez)

    async def _cold(status: int, model: str) -> bool:
        """404 = no está en la caché local: traerlo y reintentar ese mismo modelo."""
        if status != 404 or model in fetched:
            return False
        fetched.add(model)
        if await fetch_model(model):
            queue.insert(0, model)
            return True
        return False

    while queue:
        model = queue.pop(0)
        attempts.append(model)
        payload = build_body(alias, body, model)
        client = httpx.AsyncClient(timeout=httpx.Timeout(timeout, connect=5.0))
        handed_off = False                      # el stream cierra el cliente al terminar
        try:
            if stream:
                req = client.build_request("POST", url, json=payload)
                resp = await client.send(req, stream=True)
                if resp.status_code >= 400:
                    raw = await resp.aread()
                    await resp.aclose()
                    last = UpstreamError(resp.status_code, _safe_json(raw), model)
                    if await _cold(resp.status_code, model) or _retryable(resp.status_code):
                        continue
                    raise last

                async def _iter(resp=resp, client=client, model=model):
                    try:
                        async for chunk in resp.aiter_raw():
                            yield chunk
                    finally:
                        await resp.aclose()
                        await refresh_keep_alive(table.ollama, alias, model, client)
                        await client.aclose()

                handed_off = True
                return ProxyResult(model=model, status=resp.status_code, stream=_iter(),
                                   attempts=attempts,
                                   latency_s=time.perf_counter() - t0)
            resp = await client.post(url, json=payload)
            if resp.status_code >= 400:
                last = UpstreamError(resp.status_code, _safe_json(resp.content), model)
                if await _cold(resp.status_code, model) or _retryable(resp.status_code):
                    continue
                raise last
            data = resp.json()
            asyncio.create_task(refresh_keep_alive(table.ollama, alias, model))
            return ProxyResult(model=model, status=resp.status_code, json=data,
                               attempts=attempts, latency_s=time.perf_counter() - t0)
        except httpx.HTTPError as e:            # conexión rechazada, timeout...
            last = UpstreamError(502, {"error": {"message": f"ollama: {e!r}"}}, model)
            continue
        finally:
            if not handed_off:
                await client.aclose()
    raise last or UpstreamError(502, {"error": {"message": "sin candidatos"}}, alias.name)


def _safe_json(raw: bytes) -> Any:
    import json
    try:
        return json.loads(raw)
    except Exception:
        return {"error": {"message": raw.decode("utf-8", "replace")[:500]}}
