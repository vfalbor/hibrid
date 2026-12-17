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
    espera: Optional[float] = None      # s que se espera al modelo principal si hay que traerlo

    @property
    def is_auto(self) -> bool:
        return self.route == AUTO

    def to_dict(self) -> dict:
        return {"alias": self.name, "model": self.model, "kind": self.kind,
                "keep_alive": self.keep_alive, "fallback": self.fallback,
                "params": self.params, "route": self.route, "espera": self.espera}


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
                  route=route,
                  espera=float(spec["espera"]) if spec.get("espera") is not None else None)
        if a.route != AUTO and not a.model:
            raise ValueError(f"alias {name}: falta 'model'")
        table.aliases[a.name] = a
    return table


# ---------------------------------------------------------------------------
# Passthrough a Ollama
# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# Almacén de modelos (NAS / registro -> disco): `modelos.sh asegurar`
# ---------------------------------------------------------------------------
# Si Ollama responde 404 al modelo PRINCIPAL de un alias (no está en disco), hibrid lanza en
# SEGUNDO PLANO `HIBRID_ASEGURAR_CMD <modelo>` (en el Mac: modelos.sh asegurar, que lo trae de la
# fuente más rápida y aplica la política de disco). Traer un pesado tarda 9-17 min (NAS) u horas
# (registro), más de lo que espera una app, así que:
#   - con respaldo: se espera `espera` s (alias.yaml, o `hibrid.espera` en la petición; 0 por
#     defecto) y se responde con el respaldo; la cabecera X-Hibrid-Trayendo avisa del modelo en
#     camino. Las siguientes peticiones usan el principal en cuanto esté.
#   - sin respaldo (o si fallan todos): se espera hasta HIBRID_ASEGURAR_ESPERA s (300: un auxiliar
#     ≤ 5 GB llega de la NAS en 1-4 min); si no llega, 503 + Retry-After (la descarga sigue).
# Un respaldo ausente (404) se salta SIN traerlo: traerlo echaría del disco al pesado actual por
# una petición que ya tiene servicio. Si `asegurar` falla, no se reintenta durante
# HIBRID_ASEGURAR_REINTENTO s. Sin orden configurada el comportamiento no cambia.
# (HIBRID_TRAER_CMD, nombre anterior, se sigue aceptando.)
_ensure_tasks: dict[str, asyncio.Task] = {}
_ensure_failed: dict[str, float] = {}


def _ensure_cmd() -> str:
    return (os.getenv("HIBRID_ASEGURAR_CMD") or os.getenv("HIBRID_TRAER_CMD") or "").strip()


def _envf(name: str, default: float) -> float:
    try:
        return float(os.getenv(name, default))
    except ValueError:
        return default


async def _run_ensure(cmd: str, model: str) -> bool:
    timeout = _envf("HIBRID_TRAER_TIMEOUT", 14400)
    t0 = time.perf_counter()
    ok = False
    try:
        try:
            proc = await asyncio.create_subprocess_exec(
                *shlex.split(cmd), model, stdin=asyncio.subprocess.DEVNULL,
                stdout=asyncio.subprocess.DEVNULL, stderr=asyncio.subprocess.PIPE)
        except OSError as e:
            print(f"[hibrid] asegurar {model}: no se pudo ejecutar ({e})")
            return False
        try:
            _, err = await asyncio.wait_for(proc.communicate(), timeout)
        except asyncio.TimeoutError:
            proc.kill()
            await proc.wait()
            print(f"[hibrid] asegurar {model}: sin terminar tras {timeout:.0f} s; se cancela")
            return False
        tail = (err or b"").decode("utf-8", "replace").strip().splitlines()[-1:] or [""]
        print(f"[hibrid] asegurar {model}: código {proc.returncode} en "
              f"{time.perf_counter() - t0:.1f} s {tail[0]}")
        ok = proc.returncode == 0
        return ok
    finally:
        if ok:
            _ensure_failed.pop(model, None)
        else:
            _ensure_failed[model] = time.monotonic()


def ensure_model(model: str) -> Optional[asyncio.Task]:
    """Lanza (o reutiliza, si ya está en marcha) `asegurar <model>` en segundo plano.
    None si no hay orden configurada o si falló hace menos de HIBRID_ASEGURAR_REINTENTO s."""
    cmd = _ensure_cmd()
    if not cmd or not model:
        return None
    loop = asyncio.get_running_loop()
    t = _ensure_tasks.get(model)
    if t is not None and not t.done() and t.get_loop() is loop:
        return t
    failed = _ensure_failed.get(model)
    if failed is not None and time.monotonic() - failed < _envf("HIBRID_ASEGURAR_REINTENTO", 60):
        return None
    t = loop.create_task(_run_ensure(cmd, model))
    _ensure_tasks[model] = t
    return t


def ensuring() -> list[str]:
    """Modelos que se están trayendo ahora mismo."""
    return sorted(m for m, t in _ensure_tasks.items() if not t.done())


async def wait_ensure(task: Optional[asyncio.Task], seconds: float) -> Optional[bool]:
    """True/False si `task` terminó (bien/mal) en `seconds` s; None si sigue en marcha.
    La tarea no se cancela al agotar la espera (shield): sigue trayendo el modelo."""
    if task is None:
        return False
    if not task.done():
        if seconds <= 0:
            return None
        try:
            await asyncio.wait_for(asyncio.shield(task), seconds)
        except asyncio.TimeoutError:
            return None
    try:
        return bool(task.result())
    except Exception:
        return False


async def fetch_model(model: str) -> bool:
    """Trae `model` y espera a que termine (sin límite propio, salvo HIBRID_TRAER_TIMEOUT)."""
    return bool(await wait_ensure(ensure_model(model), float("inf")))


def _espera(alias: "Alias", body: dict) -> float:
    h = body.get("hibrid")
    if isinstance(h, dict) and h.get("espera") is not None:
        try:
            return max(0.0, float(h["espera"]))
        except (TypeError, ValueError):
            pass
    return alias.espera if alias.espera is not None else 0.0


class UpstreamError(Exception):
    def __init__(self, status: int, body: Any, model: str):
        super().__init__(f"{model}: HTTP {status}")
        self.status = status
        self.body = body
        self.model = model
        self.retry_after: Optional[int] = None
        self.fetching: list[str] = []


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
    fetching: list[str] = field(default_factory=list)   # modelos trayéndose (X-Hibrid-Trayendo)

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
    primary = alias.model
    pending: Optional[asyncio.Task] = None      # `asegurar` del principal en curso
    retried = False                             # el principal se reintenta como mucho una vez
    espera = _espera(alias, body)
    sin_respaldo = max(espera, _envf("HIBRID_ASEGURAR_ESPERA", 300))

    async def _cold(status: int, model: str) -> bool:
        """404 del principal = no está en disco: asegurarlo; True si hay que reintentarlo ya."""
        nonlocal pending, retried
        if status != 404 or model != primary or retried:
            return False
        pending = pending or ensure_model(model)
        if pending is None:
            return False
        if await wait_ensure(pending, espera if queue else sin_respaldo):
            retried = True
            queue.insert(0, model)
            return True
        return False

    def _fetching() -> list[str]:
        return [primary] if pending is not None and not pending.done() else []

    while True:
        if not queue:
            # sin candidatos: si el principal se está trayendo, se le espera un poco más
            if pending is None or retried:
                break
            ok = await wait_ensure(pending, sin_respaldo)
            if ok:
                retried = True
                queue.append(primary)
                continue
            if ok is None:
                err = UpstreamError(503, {"error": {
                    "message": (f"el modelo {primary} se está trayendo al disco (puede tardar "
                                f"varios minutos); reintenta más tarde"),
                    "type": "model_fetching", "model": primary}}, primary)
                err.retry_after = 60
                err.fetching = [primary]
                raise err
            break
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
                                   attempts=attempts, fetching=_fetching(),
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
                               attempts=attempts, fetching=_fetching(),
                               latency_s=time.perf_counter() - t0)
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
