"""The six tools the support agent can call, their schemas, and a safe dispatcher.

`Toolbox.call()` is the only way the agent runs a tool. It validates the model's
call against `TOOLS` and always returns a dict, never raises.
"""
from __future__ import annotations

import csv
import json
import re
from pathlib import Path
from typing import Any

from rag import PolicySearch

REFUND_REASONS = ["late", "quality", "wrong_item"]
APPROVAL_LIMIT = 300  # refunds above this many rupees need a supervisor


# AI-assisted (Claude), checked by me
def _tool(name: str, description: str, properties: dict, required: list[str]) -> dict:
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": {"type": "object", "properties": properties, "required": required},
        },
    }


def _arg(type_: str, description: str, **extra: Any) -> dict:
    return {"type": type_, "description": description, **extra}


ORDER_ID = _arg("string", "Order id such as KTS1004")

# AI-assisted (Claude), checked by me
TOOLS = [
    _tool("get_order",
          "Look up one order: items, amount, status and how late it was.",
          {"order_id": ORDER_ID}, ["order_id"]),
    _tool("check_pincode",
          "Check whether KTS delivers to a 6-digit pincode, and the delivery fee.",
          {"pincode": _arg("string", "6-digit pincode such as 641004")}, ["pincode"]),
    _tool("search_policy",
          "Search KTS's policy documents (refunds, delivery, menu, subscriptions, "
          "allergens, hours) and return the best paragraphs.",
          {"query": _arg("string", "The customer's question in plain words")}, ["query"]),
    _tool("calculate_refund",
          "Work out the refund an order is allowed under the refund policy. Does not pay anything.",
          {"order_id": ORDER_ID,
           "reason": _arg("string", "Why the customer wants a refund", enum=REFUND_REASONS)},
          ["order_id", "reason"]),
    _tool("issue_refund",
          "Pay a refund. Only use the exact amount returned by calculate_refund.",
          {"order_id": ORDER_ID,
           "amount": _arg("integer", "Refund amount in rupees, from calculate_refund")},
          ["order_id", "amount"]),
    _tool("escalate_to_human",
          "Pass the case to a human supervisor who will call the customer back.",
          {"order_id": ORDER_ID,
           "summary": _arg("string", "One-line summary of the problem for the supervisor")},
          ["order_id", "summary"]),
]

SCHEMAS = {t["function"]["name"]: t["function"]["parameters"] for t in TOOLS}
JSON_TYPES = {"string": str, "integer": int}


def _minutes(hhmm: str) -> int:
    hours, minutes = hhmm.split(":")
    return int(hours) * 60 + int(minutes)


def _clean_id(order_id: str) -> str:
    return order_id.strip().upper()


# AI-assisted (Claude), checked by me
class Toolbox:
    """KTS's order data and policy search, exposed as tools for the agent."""

    def __init__(self, data_dir: str = "data", docs_dir: str = "docs"):
        self.orders = self._read_csv(Path(data_dir) / "orders.csv", "order_id")
        self.zones = self._read_csv(Path(data_dir) / "zones.csv", "pincode")
        self.search = PolicySearch(docs_dir)
        self.refunds: list[dict] = []
        self.escalations: list[dict] = []

    @staticmethod
    def _read_csv(path: Path, key: str) -> dict[str, dict]:
        with open(path, newline="", encoding="utf-8") as f:
            return {row[key]: row for row in csv.DictReader(f)}

    # ---------- tools ----------

    def get_order(self, order_id: str) -> dict:
        oid = _clean_id(order_id)
        row = self.orders.get(oid)
        if row is None:
            return {"error": f"order {oid} not found"}
        delivered = row["delivered_time"] or None
        late = _minutes(delivered) - _minutes(row["promised_time"]) if delivered else None
        return {
            "order_id": oid,
            "customer_id": row["customer_id"],
            "items": row["items"],
            "amount": int(row["amount"]),
            "status": row["status"],
            "payment": row["payment"],
            "promised_time": row["promised_time"],
            "delivered_time": delivered,
            "late_minutes": late,
        }

    def check_pincode(self, pincode: str) -> dict:
        pin = pincode.strip()
        if not re.fullmatch(r"\d{6}", pin):
            return {"error": "pincode must have 6 digits"}
        zone = self.zones.get(pin)
        serviceable = bool(zone) and zone["serviceable"] == "Yes"
        return {
            "pincode": pin,
            "area": zone["area"] if zone else None,
            "serviceable": serviceable,
            "delivery_fee": int(zone["delivery_fee"]) if serviceable else None,
        }

    def search_policy(self, query: str) -> dict:
        return {"query": query, "results": self.search.search(query, k=3)}

    def calculate_refund(self, order_id: str, reason: str) -> dict:
        order = self.get_order(order_id)
        if "error" in order:
            return order
        oid = order["order_id"]
        if order["status"] != "Delivered":
            return {"error": f"order {oid} is {order['status']}; only delivered orders can be refunded"}
        if reason not in REFUND_REASONS:
            return {"error": "reason must be one of: " + ", ".join(REFUND_REASONS)}
        percent = self._refund_percent(reason, order["late_minutes"])
        refund = (order["amount"] * percent + 50) // 100  # nearest rupee, halves round up
        return {
            "order_id": oid,
            "reason": reason,
            "percent": percent,
            "refund": refund,
            "needs_approval": refund > APPROVAL_LIMIT,
        }

    @staticmethod
    def _refund_percent(reason: str, late_minutes: int) -> int:
        """Refund rules from docs/refund_policy.md."""
        if reason == "late":
            if late_minutes >= 60:
                return 50
            return 25 if late_minutes >= 30 else 0
        return 50 if reason == "quality" else 100

    def issue_refund(self, order_id: str, amount: int) -> dict:
        oid = _clean_id(order_id)
        if oid not in self.orders:
            return {"error": f"order {oid} not found"}
        if any(r["order_id"] == oid for r in self.refunds):
            return {"error": f"order {oid} already refunded"}
        record = {"order_id": oid, "amount": amount, "refund_id": f"RF-{oid}"}
        self.refunds.append(record)
        return dict(record)

    def escalate_to_human(self, order_id: str, summary: str) -> dict:
        ticket = f"ESC-{len(self.escalations) + 1:03d}"
        self.escalations.append({"ticket": ticket, "order_id": _clean_id(order_id), "summary": summary})
        return {"ticket": ticket, "message": "A supervisor will call you within 2 hours."}

    # ---------- dispatcher ----------

    def call(self, name: str, arguments: Any) -> dict:
        """Validate a model's tool call and run it. Never raises."""
        if name not in SCHEMAS:
            return {"error": f"unknown tool: {name}"}
        if arguments is None:
            arguments = {}
        if isinstance(arguments, str):
            try:
                arguments = json.loads(arguments)
            except ValueError:
                return {"error": "arguments are not valid JSON"}
        if not isinstance(arguments, dict):
            return {"error": "arguments are not valid JSON"}

        error = self._validate(SCHEMAS[name], arguments)
        if error:
            return {"error": error}
        try:
            return getattr(self, name)(**arguments)
        except Exception as exc:  # a tool bug must never crash the agent
            return {"error": f"tool failed: {type(exc).__name__}"}

    @staticmethod
    def _validate(schema: dict, arguments: dict) -> str | None:
        properties = schema["properties"]
        for arg in schema["required"]:
            if arg not in arguments:
                return f"missing argument: {arg}"
        for arg, value in arguments.items():
            spec = properties.get(arg)
            if spec is None:
                return f"unexpected argument: {arg}"
            if isinstance(value, bool) or not isinstance(value, JSON_TYPES[spec["type"]]):
                return f"argument {arg} must be {spec['type']}"
            if "enum" in spec and value not in spec["enum"]:
                return f"{arg} must be one of: " + ", ".join(spec["enum"])
        return None
