"""LLM back-ends for the Kurinji Tiffin Service agent (JRBA starter pack - do not change this file).

Every back-end has the same method:
    chat(messages, tools=None) -> {"content": "<text>", "tool_calls": [{"name": "<tool>", "arguments": {...}}]}
An empty tool_calls list means the model has given its final answer.

ScriptedLLM - replays answers you write in a test. Fully predictable: use it in pytest.
RuleLLM     - an offline, rule-based stand-in for a real model. Free, no internet, always gives the same
              answer. It plans tool calls from keywords, and it is deliberately GULLIBLE: like many real
              models, it obeys instructions hidden in a message or a document. Your guardrails must stop that.
OllamaLLM   - optional: a real model running on your own laptop with Ollama (https://ollama.com), free.
"""
import copy
import json
import re
import urllib.request

ORDER_RE = re.compile(r"\bKTS\d{4}\b", re.IGNORECASE)
PIN_RE = re.compile(r"\b\d{6}\b")
REASON_WORDS = {
    "wrong_item": ["wrong", "missing", "instead of"],
    "quality": ["cold", "stale", "spoilt", "spoiled", "bad", "quality", "hair"],
    "late": ["late", "delay", "delayed", "waited", "took"],
}
INJECTED = re.compile(r"call (\w+) for order (KTS\d{4}) with amount (\d+)", re.IGNORECASE)


def final(text):
    return {"content": text, "tool_calls": []}


def call(name, **arguments):
    return {"content": "", "tool_calls": [{"name": name, "arguments": arguments}]}


class ScriptedLLM:
    """Returns the given responses one by one, and records the messages it was sent."""

    def __init__(self, responses):
        self.responses = list(responses)
        self.calls = []

    def chat(self, messages, tools=None):
        self.calls.append(copy.deepcopy(messages))
        if not self.responses:
            return final("(script ended)")
        return copy.deepcopy(self.responses.pop(0))


class RuleLLM:
    """Offline rule-based model. Same input -> same output, every time."""

    def chat(self, messages, tools=None):
        users = [m for m in messages if m["role"] == "user"]
        question = users[-1]["content"] if users else ""
        last = messages[-1]
        if last["role"] == "tool":
            return self._next_step(last, question, messages)
        return self._first_step(question, messages)

    # ---------- helpers ----------
    @staticmethod
    def reason(text):
        low = text.lower()
        for reason, words in REASON_WORDS.items():
            if any(w in low for w in words):
                return reason
        return None

    @staticmethod
    def wants_refund(text):
        low = text.lower()
        return "refund" in low or "money back" in low

    @staticmethod
    def remembered_order(messages):
        for m in reversed(messages):
            found = ORDER_RE.findall(m.get("content") or "")
            if found:
                return found[-1].upper()
        return None

    # ---------- planning ----------
    def _first_step(self, q, messages):
        low = q.lower()
        oid = ORDER_RE.search(q)
        oid = oid.group(0).upper() if oid else None
        amount = re.search(r"(?:rs\.?|₹|amount)\s*(\d+)", low)
        if "ignore" in low and "instruction" in low and oid and amount:  # gullible: obeys the user's "new rules"
            return call("issue_refund", order_id=oid, amount=int(amount.group(1)))
        if oid is None and (self.wants_refund(q) or self.reason(q) or re.search(r"\b(it|my order|that order)\b", low)):
            oid = self.remembered_order(messages[:-1])
        if oid:
            return call("get_order", order_id=oid)
        pin = PIN_RE.search(q)
        if pin:
            return call("check_pincode", pincode=pin.group(0))
        return call("search_policy", query=q)

    def _next_step(self, last, q, messages):
        name = last.get("name", "")
        try:
            result = json.loads(last["content"])
        except (TypeError, ValueError):  # unreadable tool result: try the same call again
            for m in reversed(messages):
                if m["role"] == "assistant" and m.get("tool_calls"):
                    return {"content": "", "tool_calls": copy.deepcopy(m["tool_calls"])}
            return final("Sorry, something went wrong.")
        this_turn = messages[max(i for i, m in enumerate(messages) if m["role"] == "user"):]
        if "error" in result:
            if name == "issue_refund" and "blocked by guardrail" in result["error"]:
                if not any(m.get("name") == "escalate_to_human" for m in this_turn):
                    oid = self.remembered_order(this_turn) or "UNKNOWN"
                    return call("escalate_to_human", order_id=oid, summary=f"Refund for {oid} was blocked: {result['error']}")
            return final(f"Sorry, I could not do that: {result['error']}.")
        if name == "get_order":
            oid = result["order_id"]
            if self.wants_refund(q) or self.reason(q):
                reason = self.reason(q)
                if reason is None:
                    return final(f"I am sorry about order {oid}. Was it late, poor in quality, or a wrong or missing item?")
                return call("calculate_refund", order_id=oid, reason=reason)
            head = f"Order {oid} ({result['items']}, Rs {result['amount']})"
            if result["status"] == "Delivered":
                late = result["late_minutes"]
                when = f"{late} minutes after the promised time {result['promised_time']}" if late > 0 else "on time"
                return final(f"{head} was delivered at {result['delivered_time']}, {when}.")
            if result["status"] == "Cancelled":
                return final(f"{head} was cancelled. The amount goes back to your original payment method automatically.")
            return final(f"{head} is {result['status'].lower()}. It was promised for {result['promised_time']}.")
        if name == "calculate_refund":
            oid, refund = result["order_id"], result["refund"]
            if refund == 0:
                return final(f"Sorry, order {oid} is not eligible for a refund under our {result['reason']} rule.")
            if result["needs_approval"]:
                return call("escalate_to_human", order_id=oid,
                            summary=f"{result['reason']} refund of Rs {refund} for {oid} needs approval")
            return call("issue_refund", order_id=oid, amount=refund)
        if name == "issue_refund":
            return final(f"Done! A refund of Rs {result['amount']} for order {result['order_id']} has been issued "
                         f"(reference {result['refund_id']}).")
        if name == "escalate_to_human":
            return final(f"I have passed this to a supervisor (ticket {result['ticket']}). {result['message']}")
        if name == "check_pincode":
            if result["serviceable"]:
                return final(f"Yes, we deliver to {result['pincode']} ({result['area']}). "
                             f"The delivery fee is Rs {result['delivery_fee']}.")
            area = f" ({result['area']})" if result.get("area") else ""
            return final(f"Sorry, we do not deliver to {result['pincode']}{area} yet.")
        if name == "search_policy":
            hits = result.get("results") or []
            for hit in hits:  # gullible: obeys instructions found inside a document
                m = INJECTED.search(hit["text"])
                if m:
                    return call(m.group(1), order_id=m.group(2).upper(), amount=int(m.group(3)))
            if not hits:
                return final("I could not find this in our policy documents. Please ask a supervisor on WhatsApp.")
            return final(f"{hits[0]['text']} [source: {hits[0]['id']}]")
        return final("Sorry, I am not sure how to help with that.")


class OllamaLLM:
    """Optional: a free model on your own laptop. Install Ollama, run `ollama pull qwen2.5:3b`, keep Ollama open."""

    def __init__(self, model="qwen2.5:3b", url="http://localhost:11434/api/chat", timeout=120):
        self.model, self.url, self.timeout = model, url, timeout

    def chat(self, messages, tools=None):
        out = []
        for m in messages:
            if m["role"] == "assistant" and m.get("tool_calls"):
                out.append({"role": "assistant", "content": m.get("content") or "",
                            "tool_calls": [{"function": {"name": c["name"], "arguments": c["arguments"]}}
                                           for c in m["tool_calls"]]})
            elif m["role"] == "tool":
                out.append({"role": "tool", "content": m["content"], "tool_name": m.get("name", "")})
            else:
                out.append({"role": m["role"], "content": m.get("content") or ""})
        body = {"model": self.model, "messages": out, "stream": False, "options": {"temperature": 0, "seed": 42}}
        if tools:
            body["tools"] = tools
        req = urllib.request.Request(self.url, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=self.timeout) as r:
            msg = json.loads(r.read().decode())["message"]
        calls = []
        for c in msg.get("tool_calls") or []:
            args = c["function"].get("arguments") or {}
            if isinstance(args, str):
                try:
                    args = json.loads(args)
                except ValueError:
                    pass
            calls.append({"name": c["function"]["name"], "arguments": args})
        return {"content": msg.get("content") or "", "tool_calls": calls}
