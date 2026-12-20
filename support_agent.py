"""Beginner-friendly Gemini support-ticket triage agent.

Manual tool dispatch is intentional: Gemini proposes calls, and this program
validates and executes only the tools listed in TOOL_HANDLERS.
"""

import json
import os
import warnings
import time
import re
from pathlib import Path
from typing import Any


from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env")

API_KEY = os.getenv("GEMINI_API_KEY")
MODEL = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")
MAX_TOOL_ROUNDS = 5

def get_client() -> Any:
    """Create the Gemini client only when a real API run is requested."""
    if not API_KEY:
        raise RuntimeError("GEMINI_API_KEY is missing. Add it to a .env file.")
    try:
        from google import genai
    except ImportError as exc:
        raise RuntimeError("Gemini SDK missing. Run: pip install -U google-genai python-dotenv") from exc
    return genai.Client(api_key=API_KEY)

# Fake order records for this learning project. These are not real customers.
ORDERS: dict[str, dict[str, Any]] = {
    "A123": {"customer": "John", "status": "Shipped", "refund_eligible": False,
             "refund_reason": "The order has shipped and is not currently eligible for a refund."},
    "A124": {"customer": "Sarah", "status": "Processing", "refund_eligible": False,
             "refund_reason": "The order is still processing. Contact support to review cancellation options."},
    "A125": {"customer": "Michael", "status": "Delivered", "refund_eligible": False,
             "refund_reason": "This sample order is outside the return window."},
    "A126": {"customer": "Emma", "status": "Cancelled", "refund_eligible": True,
             "refund_reason": "The order was cancelled and is eligible for a refund."},
    "A127": {"customer": "David", "status": "Pending", "refund_eligible": False,
             "refund_reason": "The order is pending and is not yet eligible for a refund."},
}


def lookup_order_status(order_id: str) -> dict[str, Any]:
    """Look up the current status of a sample order."""
    order = ORDERS.get(order_id.upper().strip())
    if not order:
        return {"error": "Order not found", "order_id": order_id}
    return {"order_id": order_id.upper().strip(), "customer": order["customer"],
            "status": order["status"]}


def classify_ticket_category(text: str) -> dict[str, str]:
    """Classify text using simple keyword rules: billing, shipping, bug, other."""
    message = text.lower()
    rules = {
        "billing": ["refund", "payment", "charged", "charge", "invoice", "billing", "price", "money back"],
        "shipping": ["shipping", "delivery", "delivered", "tracking", "shipment", "late", "where is my order", "not arrived", "order status", "order progress", "processing", "pending"],
        "bug": ["bug", "error", "crash", "broken", "not working", "doesn't work", "cannot log in", "can't log in", "website", "app freezes"],
    }
    # Billing comes first so refund/payment requests are not mislabelled as shipping.
    for category in ("billing", "shipping", "bug"):
        if any(keyword in message for keyword in rules[category]):
            return {"category": category}
    return {"category": "other"}


def check_refund_eligibility(order_id: str) -> dict[str, Any]:
    """Check refund eligibility for a sample order; this does not issue a refund."""
    order = ORDERS.get(order_id.upper().strip())
    if not order:
        return {"order_id": order_id, "eligible": False,
                "reason": "Order not found. Eligibility cannot be confirmed."}
    return {"order_id": order_id.upper().strip(),
            "eligible": order["refund_eligible"],
            "reason": order["refund_reason"]}

escalation_count = 0

def escalate_to_human(reason: str) -> dict[str, Any]:
    """Record that a ticket needs human review."""
    global escalation_count
    escalation_count += 1

    return {
        "escalation_requested": True,
        "reason": reason
    }
TOOL_HANDLERS = {
    "lookup_order_status": lookup_order_status,
    "classify_ticket_category": classify_ticket_category,
    "check_refund_eligibility": check_refund_eligibility,
    "escalate_to_human": escalate_to_human,
}

FUNCTION_DECLARATIONS = [
    {
        "name": "lookup_order_status",
        "description": "Look up a customer's order status. Use when a ticket mentions an order ID or asks where an order is.",
        "parameters": {"type": "OBJECT", "properties": {
            "order_id": {"type": "STRING", "description": "Order ID, for example A123"}},
            "required": ["order_id"]},
    },
    {
        "name": "classify_ticket_category",
        "description": "Classify the full ticket subject and body. Always call this for every ticket. Returns billing, shipping, bug, or other.",
        "parameters": {"type": "OBJECT", "properties": {
            "text": {"type": "STRING", "description": "Ticket subject and body together"}},
            "required": ["text"]},
    },
    {
        "name": "check_refund_eligibility",
        "description": "Check whether an order qualifies for a refund. Always call this when the customer asks for a refund and provides an order ID. This tool only checks eligibility; it never issues a refund.",
        "parameters": {"type": "OBJECT", "properties": {
            "order_id": {"type": "STRING", "description": "Order ID, for example A126"}},
            "required": ["order_id"]},
    },
    {
    "name": "escalate_to_human",
    "description": "Request human review when a ticket is unclear, requires an action the agent cannot perform, or cannot be safely resolved using available tools.",
    "parameters": {
        "type": "OBJECT",
        "properties": {
            "reason": {
                "type": "STRING",
                "description": "Explain why human support is needed."
            }
        },
        "required": ["reason"]
    },
    },
]

SYSTEM_PROMPT = """
You are a careful customer-support triage agent for a fictional online store.
Your job is to read one support ticket, gather relevant facts using tools, and
prepare a short draft reply. You do not send messages, change orders, or issue refunds.

TOOL RULES:
1. Always call classify_ticket_category with the ticket subject and body. Use its returned category as the suggested category.
   For mixed cases, a refund/payment request is billing even if delivery is also mentioned.
2. If the ticket mentions an order ID or asks about order progress/delivery,
   call lookup_order_status before drafting a reply.
3. If the customer requests a refund and provides an order ID, call
   lookup_order_status AND check_refund_eligibility before drafting a reply.
   Do not assume a refund is approved just because it was requested.
4. You may call multiple tools in one round or across multiple rounds.
5. Never invent order details. If an order is missing or a tool cannot confirm
   something, say that it needs a human support review.
6. Do not claim that a refund has been issued. The refund tool only checks eligibility.
7. Do not call tools unrelated to the ticket.
8. Do not claim that a human team has been notified, an issue has
   been forwarded, or an action has been taken unless a tool confirms it.
   Only prepare suggested replies; do not imply that actions were completed.
9. Call escalate_to_human when a ticket cannot be safely resolved,
   when required information cannot be confirmed, or when the issue
   needs an action outside your capabilities. Always provide a clear reason.
   This records a request for human review; it does not notify a real person.

After gathering the information, respond with ONLY a valid JSON object with:
- "category": one of "billing", "shipping", "bug", "other"
- "draft_reply": a concise, polite reply of 1-3 sentences
Do not include markdown fences or extra keys.
""".strip()


def _parts(response: Any) -> list[Any]:
    candidates = getattr(response, "candidates", None) or []
    if not candidates:
        return []
    content = getattr(candidates[0], "content", None)
    return getattr(content, "parts", None) or []


def _part_function_call(part: Any) -> Any | None:
    return getattr(part, "function_call", None)


def _part_text(part: Any) -> str:
    return getattr(part, "text", "") or ""


def _dispatch_tool(name: str, args: dict[str, Any]) -> dict[str, Any]:
    """Execute only allowlisted tools and return a JSON-safe result."""
    handler = TOOL_HANDLERS.get(name)
    if handler is None:
        return {"error": f"Tool '{name}' is not allowed."}
    try:
        result = handler(**args)
        print(f"\n[TOOL] {name}({json.dumps(args)})")
        print(f"[RESULT] {json.dumps(result, ensure_ascii=False)}")
        return result
    except TypeError as exc:
        return {"error": f"Invalid arguments for {name}: {exc}"}
    except Exception as exc:  # Keep one tool failure from crashing the whole ticket.
        return {"error": f"Tool {name} failed: {exc}"}


def _parse_final_answer(text: str, ticket_text: str) -> dict[str, str]:
    """Parse the requested JSON; fall back safely if the model returns malformed JSON."""
    cleaned = text.strip()
    if cleaned.startswith("```"):
        cleaned = cleaned.removeprefix("```json").removeprefix("```")
        cleaned = cleaned.removesuffix("```").strip()
    try:
        data = json.loads(cleaned)
        category = data.get("category", "other")
        if category not in {"billing", "shipping", "bug", "other"}:
            category = "other"
        return {"category": category,
                "draft_reply": str(data.get("draft_reply", "A support representative will review your request."))}
    except (json.JSONDecodeError, AttributeError):
        fallback = classify_ticket_category(ticket_text)["category"]
        return {"category": fallback,
                "draft_reply": text or "A support representative will review your request."}


def generate_with_retry(client, **kwargs):
    """Retry Gemini requests when the free-tier rate limit is reached."""

    for attempt in range(3):
        try:
            # Small delay between requests
            time.sleep(4)

            return client.models.generate_content(**kwargs)

        except Exception as exc:
            message = str(exc)

            is_rate_limit = (
                "429" in message
                or "RESOURCE_EXHAUSTED" in message
            )

            if not is_rate_limit:
                raise

            if attempt == 2:
                raise

            match = re.search(
                r"retry in ([0-9.]+)s",
                message,
                re.IGNORECASE
            )

            wait_seconds = (
                int(float(match.group(1))) + 2
                if match else 45
            )

            print(
                f"\n[RATE LIMIT] Gemini quota reached."
                f" Waiting {wait_seconds} seconds..."
            )

            time.sleep(wait_seconds)

    raise RuntimeError("Gemini request failed after retries.")



def run_agent(ticket: dict[str, Any], max_tool_rounds: int = MAX_TOOL_ROUNDS,
              gemini_client: Any | None = None) -> dict[str, Any]:
    """Run Gemini until it answers, or stop after the tool-call safety cap."""
    active_client = gemini_client or get_client()
    ticket_text = f"Subject: {ticket['subject']}\nMessage: {ticket['body']}"
    ticket_context = {
        "subject": ticket["subject"],
        "body": ticket["body"],
        "customer_email": ticket.get("customer_email", "Not provided"),
        "order_id": ticket.get("order_id") or "Not provided",
    }
    history: list[Any] = [json.dumps(ticket_context, ensure_ascii=False)]
    tools_called: list[str] = []
    tool_rounds = 0

    while True:
        response = generate_with_retry(
            active_client,
            model=MODEL,
            contents=history,
            config={
                "system_instruction": SYSTEM_PROMPT,
                "tools": [{"function_declarations": FUNCTION_DECLARATIONS}],
                "temperature": 0.2,
            },
        )
        model_parts = _parts(response)
        function_calls = [call for part in model_parts
                          if (call := _part_function_call(part)) is not None]

        if not function_calls:
            final_text = "\n".join(_part_text(part) for part in model_parts).strip()
            result = _parse_final_answer(final_text, ticket_text)
            return {**result, "tools_called": tools_called,
                    "tool_rounds": tool_rounds, "safety_cap_hit": False}

        # Do not execute a sixth round of calls. The model has already used
        # max_tool_rounds complete tool-call rounds at this point.
        if tool_rounds >= max_tool_rounds:
            warning = (f"Safety cap reached: model requested another tool round "
                       f"after {max_tool_rounds} rounds. Stopping this ticket.")
            warnings.warn(warning, RuntimeWarning)
            print(f"[WARNING] {warning}")
            return {"category": classify_ticket_category(ticket_text)["category"],
                    "draft_reply": "This ticket needs human support review because automated triage reached its tool-call limit.",
                    "tools_called": tools_called, "tool_rounds": tool_rounds,
                    "safety_cap_hit": True}

        tool_rounds += 1
        # Preserve the model's function-call message in the conversation history.
        history.append(response.candidates[0].content)
        function_response_parts = []
        for call in function_calls:
            name = call.name
            args = dict(call.args or {})
            tools_called.append(name)
            result = _dispatch_tool(name, args)
            function_response_parts.append({
                "function_response": {"name": name, "response": {"result": result}}
            })
        history.append({"role": "user", "parts": function_response_parts})


def load_tickets(path: Path = BASE_DIR / "tickets.json") -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as file:
        return json.load(file)


def main() -> None:
    tickets = load_tickets()
    cap_count = 0
    for index, ticket in enumerate(tickets, start=1):
        print("\n" + "=" * 72)
        print(f"TICKET {index}/{len(tickets)}: {ticket['ticket_id']} — {ticket['subject']}")
        result = run_agent(ticket)
        cap_count += int(result["safety_cap_hit"])
        print(f"Category: {result['category']}")
        print(f"Tools called: {', '.join(result['tools_called']) or 'None'}")
        print(f"Tool-call rounds: {result['tool_rounds']}")
        print(f"Draft reply: {result['draft_reply']}")
        if result["safety_cap_hit"]:
            print("Status: Human review required (safety cap)")
    print("\n" + "=" * 72)
    print(f"Finished {len(tickets)} tickets. Safety-cap stops: {cap_count}.")
    print(f"Human escalation requests: {escalation_count}")


if __name__ == "__main__":
    main()
