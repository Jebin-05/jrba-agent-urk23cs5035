"""Helper functions for the Kurinji support agent.
Written by the previous developer - has bugs."""
import json
import re


def parse_tool_call(text):
    """Read a tool call that a model wrote as text, for example:
    Action: {"name": "get_order", "arguments": {"order_id": "KTS1004"}}
    (it may be inside ```json fences).
    Return (name, arguments), or None if the text has no JSON object."""
    start = text.find("{")
    if start == -1:
        return None
    data, _ = json.JSONDecoder().raw_decode(text, start)  # reads the whole, nested object
    return data["name"], data.get("arguments", {})


def trim_history(messages, max_messages):
    """Keep the system message (always messages[0]) plus the newest
    messages - max_messages in total."""
    newest = messages[1:][-(max_messages - 1):] if max_messages > 1 else []
    return messages[:1] + newest


def should_stop(step, max_steps, response):
    """True when the agent must stop: the response has no tool calls
    (key missing or list empty), or step has reached max_steps."""
    if not response.get("tool_calls"):
        return True
    return step >= max_steps


def is_repeated_call(previous, current):
    """True if current calls the same tool with the same arguments
    as previous. previous may be None."""
    if previous is None:
        return False
    return (previous["name"] == current["name"]
            and previous.get("arguments") == current.get("arguments"))


def estimate_tokens(text):
    """Rough token count used for cost limits:
    number of characters / 4, rounded UP. Empty text is 0."""
    return (len(text) + 3) // 4  # ceiling division


def redact_phone(text):
    """Hide 10-digit Indian mobile numbers (first digit 6-9) except the
    last 4 digits: 9876543210 -> XXXXXX3210."""
    return re.sub(r"\b[6-9]\d{9}\b", lambda m: "XXXXXX" + m.group(0)[-4:], text)
