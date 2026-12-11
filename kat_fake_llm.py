"""A scripted stand-in for the OpenAI client, used only by tests (never by the app).

It picks a tool from keywords in the user's last message, then answers in text once
the tool result comes back. Stateless, so it works across Streamlit reruns.
"""
import json
import re
from types import SimpleNamespace

CATS = {"food": "food", "shopping": "shopping", "travel": "travel", "groceries": "groceries"}


class _Msg:
    def __init__(self, content=None, tool_calls=None):
        self.content, self.tool_calls = content, tool_calls

    def model_dump(self, exclude_none=True):
        d = {"role": "assistant", "content": self.content}
        if self.tool_calls:
            d["tool_calls"] = [{"id": t.id, "type": "function",
                                "function": {"name": t.function.name, "arguments": t.function.arguments}}
                               for t in self.tool_calls]
        return {k: v for k, v in d.items() if v is not None}


def _call(name, args):
    tc = SimpleNamespace(id=f"call_{name}", function=SimpleNamespace(name=name, arguments=json.dumps(args)))
    return _Msg(tool_calls=[tc])


def decide(messages):
    last = messages[-1]
    if last["role"] == "tool":
        result = json.loads(last["content"])
        if "error" in result:
            return _Msg(content=f"Hmm: {result['error']}")
        why = result.get("why") or (result.get("plan") or {}).get("why", "")
        return _Msg(content=f"Here's the preview. Press Confirm in my panel if it looks right. Why it matters: {why}")
    text = last["content"].lower()
    if "credit card" in text or "debt" in text:
        return _call("add_debt", {"name": "Credit card", "balance": 45000, "apr": 42, "min_payment": 2250})
    if "extend" in text:
        m = re.search(r"(\d+)\s*month", text)
        return _call("propose_budget_change", {"goal_months": int(m.group(1)) if m else 24})
    if "raise" in text or "hike" in text:
        m = re.search(r"(\d[\d,]*)", text)
        return _call("update_preferences", {"income_change_monthly": float(m.group(1).replace(",", ""))})
    if "don't touch" in text or "protect" in text:
        cats = [v for k, v in CATS.items() if k in text]
        args = {"protect": cats}
        if "till" in text or "until" in text:
            args.update(duration="temporary", until_month="2027-03")
        return _call("update_preferences", args)
    if "money go" in text or "spend" in text:
        return _call("get_report", {})
    return _Msg(content="Hi, I'm Kat. How can I help?")


class FakeClient:
    def __init__(self):
        self.requests = []
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    def _create(self, **req):
        self.requests.append(req)
        usage = SimpleNamespace(model_dump=lambda: {"prompt_tokens": 1000, "completion_tokens": 100,
                                                    "total_tokens": 1100})
        return SimpleNamespace(choices=[SimpleNamespace(message=decide(req["messages"]))], usage=usage)
