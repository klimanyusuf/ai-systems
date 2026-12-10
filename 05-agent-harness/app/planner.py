"""Planning. The model proposes the next action as JSON; the rules planner is the offline fallback.

Action shapes:  {"tool": name, "args": {...}}   or   {"final": "answer text"}
"""
from __future__ import annotations

import json
import re

DOC_WORDS = ("policy", "refund", "shipping", "security", "leave", "retention", "how many", "how long", "how often")


def _order_total(obs: dict) -> float | None:
    out = obs.get("output", {})
    return out.get("total") if isinstance(out, dict) and "total" in out else None


def offline_plan(task: str, observations: list[dict]) -> dict:
    t = task.lower()
    if observations and isinstance(observations[-1]["output"], dict) and "error" in observations[-1]["output"]:
        return {"final": f"Could not complete: {observations[-1]['output']['error']}"}
    by_tool = {o["tool"]: o for o in observations}

    if "email" in t and "send" in t and "send_email" not in by_tool:
        to = re.search(r"[\w.+-]+@[\w-]+\.[\w.]+", task)
        return {"tool": "send_email", "args": {"to": to.group(0) if to else "", "body": task}}

    order = re.search(r"order\s+#?(\d+)", t)
    if order and "get_order_status" not in by_tool:
        return {"tool": "get_order_status", "args": {"order_id": int(order.group(1))}}

    if order and "%" in t and "calculator" not in by_tool:
        total = _order_total(by_tool["get_order_status"])
        pct = re.search(r"(\d+(?:\.\d+)?)\s*%", t)
        if total is not None and pct:
            return {"tool": "calculator", "args": {"expression": f"{total}*{pct.group(1)}/100"}}

    if ("calculate" in t or "what is" in t) and "calculator" not in by_tool:
        m = re.search(r"[\d(][\d\s.+\-*/()]*[\d)]", task)
        if m and re.search(r"[-+*/]", m.group(0)):
            return {"tool": "calculator", "args": {"expression": m.group(0).strip()}}

    if any(k in t for k in DOC_WORDS) and "docs_search" not in by_tool:
        return {"tool": "docs_search", "args": {"query": task}}

    if "get_order_status" in by_tool:
        out = by_tool["get_order_status"]["output"]
        if "calculator" in by_tool:
            return {"final": f"Order status: {out.get('status', 'unknown')}. Requested amount: {by_tool['calculator']['output'].get('result')}."}
        return {"final": f"Order {out.get('order_id')} is {out.get('status')}."}
    if "calculator" in by_tool:
        return {"final": f"Result: {by_tool['calculator']['output'].get('result')}"}
    if "docs_search" in by_tool:
        snippets = by_tool["docs_search"]["output"].get("snippets", [])
        return {"final": snippets[0] if snippets else "No matching policy found."}
    if "send_email" in by_tool:
        return {"final": "Email sent." if by_tool["send_email"]["output"].get("sent") else "Email not sent."}
    return {"final": "I can't help with that yet."}


def offline_model(system: str, user: str) -> str:
    """Router fallback. Same contract as an LLM: the user message is JSON, the reply is an action."""
    req = json.loads(user)
    return json.dumps(offline_plan(req["task"], req["observations"]))
