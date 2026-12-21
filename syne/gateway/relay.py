"""Server half of the node relay (v1.24.71).

An ability running on a node asks for a model or API call it cannot make
itself (the key, model, guide or chat history is on the server). Only the
ability the server sent to that node right now may ask, and only for its
own kind of call; vision may be asked by any of them (pdf reads scanned
pages with it). The server makes the call in memory: nothing is saved.
"""

from __future__ import annotations

import base64

# op -> abilities allowed to ask (None = any ability running on the node)
OPS = {
    "vision": None,
    "image_gen": {"image_gen"},
    "maps": {"maps"},
    "writing": {"writing"},
    "writing_compose": {"writing"},
}


# op -> the action that op carries out, when the node does not name one
_DEFAULT_ACTION = {"writing": "write", "writing_compose": "write", "maps": "search"}


def _err(msg: str) -> dict:
    return {"success": False, "error": msg}


def _action_mismatch(ctx: dict, op: str, args: dict) -> str:
    """'' when the relay asks for the action the server approved, else the
    error. Permission, action bits and consent were checked for that action
    only (AbilityRegistry.check before the call went to the node)."""
    default = _DEFAULT_ACTION.get(op)
    if default is None:
        return ""
    approved = str(ctx.get("action") or "").strip() or default
    if op == "writing_compose":
        asked = "write"
    else:
        asked = str(args.get("action") or "").strip() or default
    if asked != approved:
        return f"'{asked}' was not the action approved for this call ('{approved}')"
    return ""


async def run_relay(agent, ctx, op: str, args: dict) -> dict:
    if op not in OPS:
        return _err(f"unknown relay call '{op}'")
    if not isinstance(ctx, dict) or not ctx.get("ability"):
        return _err("no ability of this machine is running on the server's request")
    allowed = OPS[op]
    if allowed is not None and ctx["ability"] not in allowed:
        return _err(f"'{ctx['ability']}' may not ask for '{op}'")
    args = args if isinstance(args, dict) else {}
    bad = _action_mismatch(ctx, op, args)
    if bad:
        return _err(bad)
    reg = agent.abilities
    context = dict(ctx.get("context") or {})

    def _get(name):
        r = reg.get(name)
        if r is None:
            raise LookupError(f"ability '{name}' is not on the server")
        return r

    try:
        if op == "vision":
            from ..abilities.image_analysis import ImageAnalysisAbility
            r = _get("image_analysis")
            p = {k: args[k] for k in ("image_url", "image_base64", "mime_type", "prompt") if args.get(k)}
            return await ImageAnalysisAbility().execute(
                p, {"config": r.config or {}, "access_level": context.get("access_level"),
                    "session_id": context.get("session_id")})
        if op == "image_gen":
            r = _get("image_gen")
            res = await r.instance.generate(args, {**context, "config": r.config or {}})
            if res.get("success"):
                res = {"success": True, "result": res.get("result", ""),
                       "image_base64": base64.b64encode(res["bytes"]).decode("ascii")}
            return res
        if op == "maps":
            r = _get("maps")
            return await r.instance.execute(args, {**context, "config": r.config or {}})
        if op == "writing":
            if str(args.get("action") or "write") == "write":
                return _err("use writing_compose for write")
            r = _get("writing")
            return await r.instance.execute(args, {**context, "config": r.config or {}})
        if op == "writing_compose":
            r = _get("writing")
            last = args.get("last") if isinstance(args.get("last"), dict) else None
            return await r.instance._compose(dict(args.get("params") or {}),
                                             {**context, "config": r.config or {}}, last)
    except LookupError as e:
        return _err(str(e))
    return _err(f"unknown relay call '{op}'")
