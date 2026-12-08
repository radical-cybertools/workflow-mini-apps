"""The live planner's model services: the files ``run --planner live`` and ``probe`` read, the
fleet makers of a live run, and what served its models.

    run --config C --planner live <options> --endpoints-file F --api-key-file K
    run ... --coordinator openrouter --coordinator-model M --coordinator-key-file K2 \\
        --coordinator-provider P1,P2

The endpoints file holds one OpenAI-compatible base URL per line, one per vLLM server
(``http://127.0.0.1:<port>/v1``, as the experiment's ``serve.sh`` writes it); blank lines are
skipped. A key file holds one line, the key. A key is kept out of every ``repr`` and message,
and sent only as the bearer token of its own service; nothing writes it anywhere. A message
about a bad line names the line by its number, never by its text.

Both levels' fleets are ``transports.live_fleet``s over the endpoints (Flowgentic's
``HTTPTransport``, one per endpoint), with the config's model and decoding. With
``--coordinator openrouter`` the coordinator's is ``transports.openrouter_fleet`` instead:
OpenRouter at ``transports.OPENROUTER`` (read when the fleet is made: the tests point it at a
fake server), the given model, the providers pinned in order with fallbacks off, OpenRouter's
own key. A request to OpenRouter carries only synthetic data: the mini-app's compounds, values
and observations, all made up from seeds. OpenRouter puts each reply's cost in its ``usage``
without being asked (https://openrouter.ai/docs/use-cases/usage-accounting: "No additional
parameters are required"; the older ``usage: {include: true}`` is deprecated), and the fleets'
listener keeps it in ``model/replies.jsonl``.

``describe`` says what served the models, for run.json's ``versions["model"]``: per level, on
the local servers, each server's ``GET /v1/models`` (each model's ``id``, and its ``root`` and
``revision`` when given) and vLLM's ``GET /version``; on OpenRouter, the model and the pinning.
It records no filesystem path, since run directories go into an experiment's data: an ``id``
or ``root`` that is an absolute path (vLLM's ``root`` is the path a model was loaded from) is
reduced to what names the model, ``unpathed``.

Only the standard library at the top: Flowgentic and httpx are imported where they are used,
so the command line checks its options without them."""

import asyncio
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath
from typing import Any

DESCRIBE_TIMEOUT_S = 10.0  # each of describe's requests
COORDINATORS = ("local", "openrouter")


@dataclass(frozen=True)
class LiveSetup:
    """A live run's model services: the endpoints and their key; the coordinator's service
    (``local``: the endpoints; ``openrouter``: its model, key and pinned providers)."""

    endpoints: tuple[str, ...]
    api_key: str = field(repr=False)
    coordinator: str = "local"
    openrouter_model: str | None = None
    openrouter_key: str | None = field(default=None, repr=False)
    openrouter_provider: tuple[str, ...] = ()


def _read(path, flag: str) -> str:
    try:
        return Path(path).read_text(encoding="utf-8")
    except OSError as exc:
        raise ValueError(f"{flag} {path}: {exc.strerror or type(exc).__name__}") from None
    except UnicodeDecodeError:
        raise ValueError(f"{flag} {path}: not a text file") from None


def read_endpoints(path, flag: str = "--endpoints-file") -> tuple[str, ...]:
    """The endpoints file's base URLs, in order; ValueError when it cannot be read, holds none,
    or has a line that is not one http(s) URL."""
    urls = []
    for n, line in enumerate(_read(path, flag).splitlines(), 1):
        url = line.strip()
        if not url:
            continue
        if not url.startswith(("http://", "https://")) or any(c.isspace() for c in url):
            raise ValueError(f"{flag} {path}: line {n} is not an http:// or https:// URL")
        urls.append(url.rstrip("/"))
    if not urls:
        raise ValueError(f"{flag} {path}: no endpoint in it")
    return tuple(urls)


def read_key(path, flag: str) -> str:
    """The key in a key file; ValueError when it cannot be read, is empty or holds more than
    one line."""
    lines = [line.strip() for line in _read(path, flag).splitlines() if line.strip()]
    if not lines:
        raise ValueError(f"{flag} {path}: empty")
    if len(lines) > 1:
        raise ValueError(f"{flag} {path}: {len(lines)} lines, not one line, the key")
    return lines[0]


def makers(setup: LiveSetup) -> dict[str, Any]:
    """The live run's fleet makers, ``(level, ctx) -> PlannerFleet``, for ``run_once``."""

    def local(level: str, ctx):
        from .transports import live_fleet

        endpoints = list(setup.endpoints)
        return live_fleet(endpoints, setup.api_key, ctx.cfg.model, ctx.cfg, level, ctx.emit)

    def openrouter(level: str, ctx):
        from . import transports

        return transports.openrouter_fleet(
            setup.openrouter_model,
            setup.openrouter_key,
            list(setup.openrouter_provider),
            ctx.cfg,
            ctx.emit,
            base_url=transports.OPENROUTER,
        )

    coordinator = openrouter if setup.coordinator == "openrouter" else local
    return {"coordinator": coordinator, "executor": local}


async def _get(client, url: str, headers: dict | None = None) -> tuple[Any, str | None]:
    """The JSON of ``GET url``, or None and why not (the status or the error's type: no URL,
    no key)."""
    try:
        response = await client.get(url, headers=headers)
        if response.status_code != 200:
            return None, f"HTTP {response.status_code}"
        return response.json(), None
    except Exception as exc:  # describing what served the run never stops the run
        return None, type(exc).__name__


def unpathed(name: Any) -> Any:
    """A model's ``id`` or ``root`` without its filesystem path: an absolute path becomes its
    snapshot hash when it has ``snapshots/<hash>`` (Hugging Face's cache), else its last
    component; any other value (a repository id such as ``Qwen/Qwen3-8B``) stays as it is."""
    if not isinstance(name, str) or not name.startswith("/"):
        return name
    parts = PurePosixPath(name).parts[1:]
    for i in range(len(parts) - 2, -1, -1):
        if parts[i] == "snapshots":
            return parts[i + 1]
    return parts[-1] if parts else ""


async def _server(client, url: str, key: str) -> dict:
    """What one local server reports: its models (``unpathed``) and vLLM's version."""
    out: dict[str, Any] = {"models": [], "vllm": None}
    errors = []
    models, error = await _get(client, f"{url}/models", {"Authorization": f"Bearer {key}"})
    if error is not None:
        errors.append(f"GET /models: {error}")
    data = models.get("data") if isinstance(models, dict) else None
    for model in data if isinstance(data, list) else []:
        if isinstance(model, dict):
            entry = {"id": unpathed(model.get("id"))}
            entry.update({k: model[k] for k in ("root", "revision") if model.get(k)})
            if "root" in entry:
                entry["root"] = unpathed(entry["root"])
            out["models"].append(entry)
    version, error = await _get(client, f"{url.removesuffix('/v1')}/version")
    if error is not None:
        errors.append(f"GET /version: {error}")
    elif isinstance(version, dict):
        out["vllm"] = version.get("version")
    if errors:
        out["error"] = "; ".join(errors)
    return out


async def describe(setup: LiveSetup, cfg) -> dict:
    """run.json's ``versions["model"]``: per level, what serves its model (the module's
    docstring). Each request is bounded (``DESCRIBE_TIMEOUT_S``); it never raises for a server
    that does not answer, and says so in the server's ``error``."""
    import httpx

    async with httpx.AsyncClient(timeout=DESCRIBE_TIMEOUT_S) as client:
        servers = await asyncio.gather(
            *(_server(client, url, setup.api_key) for url in setup.endpoints)
        )
    local = {"provider": "local", "model": cfg.model, "servers": list(servers)}
    out = {"coordinator": local, "executor": local}
    if setup.coordinator == "openrouter":
        out["coordinator"] = {
            "provider": "openrouter",
            "model": setup.openrouter_model,
            "pinned": list(setup.openrouter_provider),
            "allow_fallbacks": False,
        }
    return out
