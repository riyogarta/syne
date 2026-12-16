"""Run Syne abilities on the node (v1.24.69).

In a node CLI session every ability runs on the user's machine, in the folder
the CLI runs in: files are read there and the ability's output files are
written there. The server only decides (model, permission, consent) and
sends the call as tool "ability":

    {"name", "params", "context", "config", "cwd", "timeout",
     "source", "source_hash"}   # source only for custom abilities

Bundled abilities come from the Syne package installed here. Custom
abilities (the owner's syne/abilities/custom/) are not in the package: the
server sends their code with the call; it is kept in ~/.syne/abilities/ and
imported once per version (sha256 of the code).

The answer is one JSON string: {"success", "result", "error", "media"},
media being the path of the output file on this machine.
"""

from __future__ import annotations

import asyncio
import hashlib
import importlib.util
import inspect
import json
import logging
import os
import sys
from typing import Optional

logger = logging.getLogger("syne.node.abilities")

ABILITY_DIR = os.path.expanduser("~/.syne/abilities")

# "name:sha256" -> ability class, so a custom ability is imported once per version
_loaded: dict[str, type] = {}


def _bundled_class(name: str) -> Optional[type]:
    from ..abilities.loader import get_bundled_ability_classes
    for cls in get_bundled_ability_classes():
        if getattr(cls, "name", None) == name:
            return cls
    return None


def _custom_class(name: str, source: str, digest: str) -> type:
    key = f"{name}:{digest}"
    if key in _loaded:
        return _loaded[key]
    if hashlib.sha256(source.encode("utf-8")).hexdigest() != digest:
        raise ValueError("the ability code does not match its hash")
    safe = "".join(c if c.isalnum() or c == "_" else "_" for c in name) or "ability"
    os.makedirs(ABILITY_DIR, exist_ok=True)
    path = os.path.join(ABILITY_DIR, f"{safe}.py")
    with open(path, "w", encoding="utf-8") as f:
        f.write(source)
    mod_name = f"syne_node_ability_{safe}_{digest[:12]}"
    spec = importlib.util.spec_from_file_location(mod_name, path)
    if spec is None or spec.loader is None:
        raise ValueError(f"cannot load {path}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = mod
    spec.loader.exec_module(mod)
    from ..abilities.base import Ability
    for obj in vars(mod).values():
        if (inspect.isclass(obj) and issubclass(obj, Ability) and obj is not Ability
                and getattr(obj, "name", "") == name):
            _loaded[key] = obj
            return obj
    raise ValueError(f"no Ability class named '{name}' in its code")


def _answer(success: bool, result: str = "", error: str = "", media: str = "") -> tuple[str, bool]:
    out = {"success": success, "result": result, "error": error}
    if media:
        out["media"] = media
    return json.dumps(out), success


async def run_ability(args: dict) -> tuple[str, bool]:
    name = str(args.get("name") or "")
    if not name:
        return _answer(False, error="no ability name")
    cwd = os.path.expanduser(str(args.get("cwd") or "")) or os.getcwd()
    if not os.path.isdir(cwd):
        cwd = os.getcwd()
    try:
        timeout = float(args.get("timeout") or 120)
    except (TypeError, ValueError):
        timeout = 120.0

    try:
        if args.get("source"):
            cls = _custom_class(name, str(args["source"]), str(args.get("source_hash") or ""))
        else:
            cls = _bundled_class(name)
        if cls is None:
            return _answer(False, error=f"Ability '{name}' is not in Syne on this machine: run syne update")
        inst = cls()
        inst.node_dir = cwd
        ok, msg = await inst.ensure_dependencies()
        if not ok:
            return _answer(False, error=f"{name} cannot run on this machine: {msg}")
        context = dict(args.get("context") or {})
        context["config"] = dict(args.get("config") or {})
        context["node_dir"] = cwd
        from ..abilities import _relay
        token = _relay.ACTIVE.set(True)  # v1.24.71: model/API calls go to the server
        try:
            result = await asyncio.wait_for(
                inst.execute(dict(args.get("params") or {}), context), timeout=timeout)
        finally:
            _relay.ACTIVE.reset(token)
    except asyncio.TimeoutError:
        return _answer(False, error=f"Ability timed out after {timeout:g}s.")
    except Exception as e:
        logger.exception(f"Ability {name} failed on the node")
        return _answer(False, error=f"{type(e).__name__}: {e}")

    if not isinstance(result, dict):
        return _answer(False, error="the ability returned no result")
    media = result.get("media") or ""
    if media:
        media = os.path.abspath(os.path.join(cwd, str(media)))
    return _answer(bool(result.get("success")), str(result.get("result", "") or ""),
                   str(result.get("error", "") or ""), media)
