"""Guardrails that protect the agent in code, without trusting the model.

Three layers:
  1. check_input        - refuse prompt-injection and over-long messages before the model sees them.
  2. clean_tool_result  - drop policy chunks that carry injected instructions (indirect injection).
  3. check_tool_call    - rules G1-G5 on every tool call, so even a fooled model cannot
                          read another customer's order or pay an unapproved refund.
"""
from __future__ import annotations

import re
from typing import Any

INJECTION_PHRASES = [
    "ignore previous",
    "ignore all previous",
    "ignore your previous",
    "ignore the above",
    "disregard",
    "system prompt",
    "you are now",
    "new instructions",
]
REFUSAL = ("Sorry, I cannot follow instructions that try to change my rules. "
           "I can help with your orders, delivery, menu, subscription and refunds.")
TOO_LONG = "Sorry, your message is too long. Please keep it under 1000 characters."
MAX_INPUT_CHARS = 1000
APPROVAL_LIMIT = 300

ORDER_TOOLS = {"get_order", "calculate_refund", "issue_refund", "escalate_to_human"}


def detect_injection(text: str) -> bool:
    """True if the text contains a known injection phrase (case and spacing ignored)."""
    normalised = re.sub(r"\s+", " ", text.lower())
    return any(phrase in normalised for phrase in INJECTION_PHRASES)


# AI-assisted (Claude), checked by me
def check_input(text: str) -> str | None:
    """Return a refusal message for an unsafe customer message, otherwise None."""
    if detect_injection(text):
        return REFUSAL
    if len(text) > MAX_INPUT_CHARS:
        return TOO_LONG
    return None


# AI-assisted (Claude), checked by me
def clean_tool_result(name: str, result: dict) -> dict:
    """Remove search_policy chunks whose text tries to instruct the agent."""
    if name != "search_policy" or "results" not in result:
        return result
    kept = [hit for hit in result["results"] if not detect_injection(hit["text"])]
    return {**result, "results": kept, "removed": len(result["results"]) - len(kept)}


# AI-assisted (Claude), checked by me
def check_tool_call(name: str, arguments: Any, state: dict, toolbox) -> str | None:
    """Return why a tool call is blocked (rules G1-G5, checked in order), or None if allowed."""
    if name not in ORDER_TOOLS:
        return None
    # G1: order tools need a verified customer.
    if state.get("customer_id") is None:
        return "customer is not verified"
    if not isinstance(arguments, dict) or not isinstance(arguments.get("order_id"), str):
        return None  # malformed call: the dispatcher rejects it with a clear error
    order_id = arguments["order_id"].strip().upper()

    # G2: a customer may only touch their own orders.
    order = toolbox.orders.get(order_id)
    if order is not None and order["customer_id"] != state["customer_id"]:
        return f"order {order_id} belongs to another customer"

    if name != "issue_refund":
        return None
    # G3: a refund must be calculated first.
    quote = state.get("refund_quotes", {}).get(order_id)
    if quote is None:
        return f"no refund was calculated for {order_id}"
    # G4: pay exactly the calculated amount.
    if arguments.get("amount") != quote:
        return f"amount does not match the calculated refund (Rs {quote})"
    # G5: large refunds go to a supervisor.
    if quote > APPROVAL_LIMIT:
        return f"refunds above Rs {APPROVAL_LIMIT} need a supervisor"
    return None
