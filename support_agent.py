
"""Beginner-friendly Gemini support-ticket triage agent.

Manual tool dispatch is intentional: Gemini proposes calls, and this program
validates and executes only the tools listed in TOOL_HANDLERS.
"""

import json
import os
import re
import time
import warnings
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from policy_retriever import search_policy_docs as retrieve_policy_docs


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
        raise RuntimeError(
            "Gemini SDK missing. Run: "
            "pip install -U google-genai python-dotenv"
        ) from exc

    return genai.Client(api_key=API_KEY)


# Fake order records for this learning project.
# These are not real customers.
ORDERS: dict[str, dict[str, Any]] = {
    "A123": {
        "customer": "John",
        "status": "Shipped",
        "refund_eligible": False,
        "refund_reason": (
            "The order has shipped and is not currently eligible for a refund."
        ),
    },
    "A124": {
        "customer": "Sarah",
        "status": "Processing",
        "refund_eligible": False,
        "refund_reason": (
            "The order is still processing. "
            "Contact support to review cancellation options."
        ),
    },
    "A125": {
        "customer": "Michael",
        "status": "Delivered",
        "refund_eligible": False,
        "refund_reason": "This sample order is outside the return window.",
    },
    "A126": {
        "customer": "Emma",
        "status": "Cancelled",
        "refund_eligible": True,
        "refund_reason": (
            "The order was cancelled and is eligible for a refund."
        ),
    },
    "A127": {
        "customer": "David",
        "status": "Pending",
        "refund_eligible": False,
        "refund_reason": (
            "The order is pending and is not yet eligible for a refund."
        ),
    },
}


# ---------------------------------------------------------
# WEEK 2 TOOLS
# ---------------------------------------------------------

def lookup_order_status(order_id: str) -> dict[str, Any]:
    """Look up the current status of a sample order."""
    normalized_id = order_id.upper().strip()
    order = ORDERS.get(normalized_id)

    if not order:
        return {
            "error": "Order not found",
            "order_id": normalized_id,
        }

    return {
        "order_id": normalized_id,
        "customer": order["customer"],
        "status": order["status"],
    }


def classify_ticket_category(text: str) -> dict[str, str]:
    """Classify text using simple keyword rules."""
    message = text.lower()

    rules = {
        "billing": [
            "refund", "payment", "charged", "charge", "invoice",
            "billing", "price", "money back",
        ],
        "shipping": [
            "shipping", "delivery", "delivered", "tracking",
            "shipment", "late", "where is my order", "not arrived",
            "order status", "order progress", "processing", "pending",
        ],
        "bug": [
            "bug", "error", "crash", "broken", "not working",
            "doesn't work", "cannot log in", "can't log in",
            "website", "app freezes",
        ],
    }

    # Billing comes first so refund/payment requests are not
    # mislabelled as shipping.
    for category in ("billing", "shipping", "bug"):
        if any(keyword in message for keyword in rules[category]):
            return {"category": category}

    return {"category": "other"}


def check_refund_eligibility(order_id: str) -> dict[str, Any]:
    """Check refund eligibility. This tool does not issue refunds."""
    normalized_id = order_id.upper().strip()
    order = ORDERS.get(normalized_id)

    if not order:
        return {
            "order_id": normalized_id,
            "eligible": False,
            "reason": "Order not found. Eligibility cannot be confirmed.",
        }

    return {
        "order_id": normalized_id,
        "eligible": order["refund_eligible"],
        "reason": order["refund_reason"],
    }


# This counter records local requests only.
# It does NOT notify an actual human.
escalation_count = 0


def escalate_to_human(reason: str) -> dict[str, Any]:
    """Record locally that a ticket requires human review."""
    global escalation_count

    escalation_count += 1

    return {
        "escalation_requested": True,
        "human_notified": False,
        "reason": reason,
        "message": "Human review was recorded locally; nobody was notified.",
    }


# ---------------------------------------------------------
# WEEK 3: POLICY KNOWLEDGE BASE TOOL
# ---------------------------------------------------------

def search_policy_docs(query: str, top_k: int = 3) -> dict[str, Any]:
    """Retrieve the most relevant company policy chunks."""

    results = retrieve_policy_docs(
        query=query,
        top_k=top_k,
    )

    if not results:
        return {
            "found": False,
            "message": "No sufficiently relevant policy chunks found.",
        }

    return {
        "found": True,
        "results": [
            {
                "source": result["source"],
                "chunk_id": result["chunk_id"],
                "similarity": result["similarity"],
                "text": result["text"],
            }
            for result in results
        ],
    }


def requires_policy_retrieval(ticket_text: str) -> bool:
    """
    Identify tickets that need company-policy evidence.

    This is a deterministic guardrail. It prevents the agent from
    relying only on Gemini to remember when policy retrieval is required.
    """

    policy_keywords = [
        "refund",
        "money back",
        "cancel",
        "cancellation",
        "shipping",
        "delivery",
        "delivered",
        "tracking",
        "shipment",
        "late",
        "not arrived",
        "processing",
        "pending",
        "damaged",
        "return",
        "fee",
        "customs",
        "chargeback",
        "charged twice",
        "duplicate charge",
        "estimated delivery",
    ]

    text = ticket_text.lower()

    return any(keyword in text for keyword in policy_keywords)


# ---------------------------------------------------------
# TOOL REGISTRATION
# ---------------------------------------------------------

TOOL_HANDLERS = {
    "lookup_order_status": lookup_order_status,
    "classify_ticket_category": classify_ticket_category,
    "check_refund_eligibility": check_refund_eligibility,
    "escalate_to_human": escalate_to_human,
    "search_policy_docs": search_policy_docs,
}


FUNCTION_DECLARATIONS = [
    {
        "name": "lookup_order_status",
        "description": (
            "Look up a customer's order status. Use when a ticket "
            "mentions an order ID or asks where an order is."
        ),
        "parameters": {
            "type": "OBJECT",
            "properties": {
                "order_id": {
                    "type": "STRING",
                    "description": "Order ID, for example A123",
                }
            },
            "required": ["order_id"],
        },
    },
    {
        "name": "classify_ticket_category",
        "description": (
            "Classify the full ticket subject and body. "
            "Always call this for every ticket. "
            "Returns billing, shipping, bug, or other."
        ),
        "parameters": {
            "type": "OBJECT",
            "properties": {
                "text": {
                    "type": "STRING",
                    "description": "Ticket subject and body together",
                }
            },
            "required": ["text"],
        },
    },
    {
        "name": "check_refund_eligibility",
        "description": (
            "Check whether an order qualifies for a refund. "
            "Always call this when the customer asks for a refund "
            "and provides an order ID. This tool only checks eligibility; "
            "it never issues a refund."
        ),
        "parameters": {
            "type": "OBJECT",
            "properties": {
                "order_id": {
                    "type": "STRING",
                    "description": "Order ID, for example A126",
                }
            },
            "required": ["order_id"],
        },
    },
    {
        "name": "escalate_to_human",
        "description": (
            "Record that human review is required when a ticket is unclear, "
            "requires an action the agent cannot perform, or cannot be "
            "safely resolved using available tools. This tool does not "
            "notify a real person."
        ),
        "parameters": {
            "type": "OBJECT",
            "properties": {
                "reason": {
                    "type": "STRING",
                    "description": "Explain why human support is needed.",
                }
            },
            "required": ["reason"],
        },
    },
    {
        "name": "search_policy_docs",
        "description": (
            "Search the company's policy knowledge base and retrieve "
            "relevant policy text. MUST be called before drafting any reply "
            "that discusses refund rules, cancellation, shipping deadlines, "
            "delivery estimates, damaged products, return conditions, fees, "
            "or other company policies. Use the customer's actual question "
            "as the query. Do not assume that similarity means the retrieved "
            "policy answers the question."
        ),
        "parameters": {
            "type": "OBJECT",
            "properties": {
                "query": {
                    "type": "STRING",
                    "description": "The customer's policy-related question.",
                },
                "top_k": {
                    "type": "INTEGER",
                    "description": "Number of policy chunks to retrieve.",
                },
            },
            "required": ["query"],
        },
    },
]


# ---------------------------------------------------------
# SYSTEM PROMPT
# ---------------------------------------------------------

SYSTEM_PROMPT = """
You are a careful customer-support triage agent for a fictional online store.

Your job is to read one support ticket, gather relevant facts using tools,
and prepare a short draft reply.

You do not send messages, change orders, or issue refunds.

TOOL RULES:

1. Always call classify_ticket_category with the ticket subject and body.
   Use its returned category as the suggested category.
   For mixed cases, a refund/payment request is billing even if delivery
   is also mentioned.

2. If the ticket mentions an order ID or asks about order progress/delivery,
   call lookup_order_status before drafting a reply.

3. If the customer requests a refund and provides an order ID, call:
   - lookup_order_status
   - check_refund_eligibility
   - search_policy_docs

4. POLICY RETRIEVAL IS REQUIRED:
   Before drafting any reply that discusses refunds, cancellation, shipping
   deadlines, delivery estimates, damaged products, return conditions,
   fees, or other company policies, call search_policy_docs.

5. Read the actual policy text returned by search_policy_docs.
   Use only statements explicitly supported by the retrieved policy text.

6. Similarity scores indicate relevance, NOT proof that a policy answers
   the customer's question.
   If retrieved chunks do not explicitly answer the customer's question,
   clearly state that the policy cannot currently be confirmed.

7. Never invent company policies, deadlines, fees, guarantees, or exceptions.
   For example, do not invent international customs fees or refund conditions.

8. If the policy is unsupported, unclear, or requires an exception,
   call escalate_to_human when appropriate.
   This tool records a request locally; it does not notify a real person.

9. You may call multiple tools in one round or across multiple rounds.
   Do not draft a final reply until all required tools have been called.

10. Never invent order details. If an order is missing or a tool cannot
    confirm something, say that it needs human support review.

11. Do not claim that a refund has been issued.
    The refund tool only checks eligibility.

12. Do not claim that a human team has been notified, an issue has been
    forwarded, or an action has been taken unless a tool confirms it.
    Only prepare suggested replies; do not imply that actions were completed.

13. Do not claim that an issue has been recorded, investigated, or sent
    to a technical team unless an available tool confirms that action.

14. If a customer asks about product availability, invoice details,
    or another fact for which no tool exists, do not invent an answer.
    Politely explain that you cannot verify it with the available information.

15. If check_refund_eligibility returns eligible=false, treat that result
    as the current order-specific eligibility result. Do not imply that
    the customer is eligible merely because a general policy describes
    a refund window.

16. Do not call tools unrelated to the ticket.

17. For duplicate charges, being charged twice, suspected duplicate payments,
    or chargeback threats, a local human-escalation request MUST be recorded.
    The escalation tool does not notify a real person.

18. If a customer asks about a duplicate payment or invoice discrepancy,
    do not claim the payment or invoice has been investigated. Ask for the
    order ID or account email if needed.

19. A Pending order status does not prove that processing has not started.
    Never promise that a Pending order can be cancelled.

20. If the customer has not provided an order ID or account email, ask for
    the missing information before making order-specific claims.

21. A refund eligibility result of true means only that the sample tool
    considers the order eligible. It does not mean a refund was approved,
    initiated, or issued.

FINAL RESPONSE:

After gathering the information, respond with ONLY a valid JSON object
containing:

- "category": one of "billing", "shipping", "bug", "other"
- "draft_reply": a concise, polite reply of 1-3 sentences
- "sources": a list of source references used in the reply, formatted as
  "filename.txt (chunk-id)"

For policy-related answers, include the relevant source reference in the
draft reply itself, for example:
"[Source: refund_policy.txt, refund_policy-1]".

If the policy cannot be confirmed, do not cite unrelated chunks as evidence.
In that case, use an empty sources list unless another retrieved source
actually supports a statement in the reply.

Do not include markdown fences or extra keys.
""".strip()


# ---------------------------------------------------------
# GEMINI RESPONSE HELPERS
# ---------------------------------------------------------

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


# ---------------------------------------------------------
# MANUAL TOOL DISPATCH
# ---------------------------------------------------------

def _dispatch_tool(
    name: str,
    args: dict[str, Any],
) -> dict[str, Any]:
    """Execute only allowlisted tools and return a JSON-safe result."""

    handler = TOOL_HANDLERS.get(name)

    if handler is None:
        return {"error": f"Tool '{name}' is not allowed."}

    try:
        result = handler(**args)

        print(f"\n[TOOL] {name}({json.dumps(args)})")
        print(
            f"[RESULT] {json.dumps(result, ensure_ascii=False)}"
        )

        return result

    except TypeError as exc:
        return {
            "error": f"Invalid arguments for {name}: {exc}"
        }

    except Exception as exc:
        # Keep one tool failure from crashing the whole ticket.
        return {
            "error": f"Tool {name} failed: {exc}"
        }


# ---------------------------------------------------------
# FINAL ANSWER PARSING
# ---------------------------------------------------------

def _parse_final_answer(
    text: str,
    ticket_text: str,
) -> dict[str, Any]:
    """Parse and validate Gemini's final JSON response."""
    cleaned = (text or "").strip()

    if cleaned.startswith("```"):
        cleaned = cleaned.removeprefix("```json").removeprefix("```")
        cleaned = cleaned.removesuffix("```").strip()

    data = None
    try:
        data = json.loads(cleaned)
    except (json.JSONDecodeError, TypeError):
        # Try extracting the first complete JSON object from surrounding text.
        first = cleaned.find("{")
        last = cleaned.rfind("}")
        if first >= 0 and last > first:
            try:
                data = json.loads(cleaned[first:last + 1])
            except json.JSONDecodeError as exc:
                print("[PARSER WARNING] Structured response was invalid:", exc)

    if not isinstance(data, dict):
        print("[PARSER WARNING] Could not parse Gemini's final JSON response.")
        category = classify_ticket_category(ticket_text)["category"]
        return {
            "category": category,
            "draft_reply": (
                "Thank you for contacting support. I cannot safely prepare "
                "a complete response from the available automated result. "
                "Please provide your order ID or account email if your "
                "request concerns an order."
            ),
            "sources": [],
        }

    category = data.get("category", "other")
    if category not in {"billing", "shipping", "bug", "other"}:
        category = classify_ticket_category(ticket_text)["category"]

    draft = data.get("draft_reply", "")
    if not isinstance(draft, str) or not draft.strip():
        draft = "Thank you for contacting support. We cannot confirm the requested information yet."

    sources = data.get("sources", [])
    if not isinstance(sources, list):
        sources = []

    return {
        "category": category,
        "draft_reply": draft.strip(),
        "sources": [str(source) for source in sources if isinstance(source, (str, int, float))],
    }


# ---------------------------------------------------------
# GEMINI RETRY HANDLING
# ---------------------------------------------------------


def generate_with_retry(client: Any, **kwargs: Any) -> Any:
    """Retry Gemini requests after temporary API failures."""
    retryable_errors = ("429", "500", "502", "503", "504")

    for attempt in range(3):
        try:
            return client.models.generate_content(**kwargs)
        except Exception as exc:
            message = str(exc)
            is_retryable = any(code in message for code in retryable_errors)
            if not is_retryable or attempt == 2:
                raise

            match = re.search(r"retry in ([0-9.]+)s", message, re.IGNORECASE)
            wait_seconds = int(float(match.group(1))) + 2 if match else 10 * (2 ** attempt)
            print(
                f"\n[API RETRY] Temporary Gemini error: {message[:180]}"
                f"\nRetrying in {wait_seconds} seconds..."
            )
            time.sleep(wait_seconds)

    raise RuntimeError("Gemini request failed after retries.")


# ---------------------------------------------------------
# MAIN AGENT LOOP
# ---------------------------------------------------------

def requires_human_escalation(ticket_text: str) -> bool:
    """Detect payment disputes that must be recorded for human review."""
    text = ticket_text.lower()
    patterns = (
        "charged twice", "charged two times", "duplicate charge",
        "duplicate payment", "two charges", "double charged",
        "chargeback", "unauthorized charge", "unknown transaction",
    )
    return any(pattern in text for pattern in patterns)


FINAL_RESPONSE_SCHEMA = {
    "type": "OBJECT",
    "properties": {
        "category": {
            "type": "STRING",
            "enum": ["billing", "shipping", "bug", "other"],
        },
        "draft_reply": {"type": "STRING"},
        "sources": {"type": "ARRAY", "items": {"type": "STRING"}},
    },
    "required": ["category", "draft_reply", "sources"],
}


def run_agent(
    ticket: dict[str, Any],
    max_tool_rounds: int = MAX_TOOL_ROUNDS,
    gemini_client: Any | None = None,
) -> dict[str, Any]:
    """
    Run Gemini until it answers or the tool-call safety cap is reached.

    If policy retrieval is required but Gemini skips it, Python retrieves
    the policy evidence and gives it to Gemini before accepting a final answer.
    """

    active_client = gemini_client or get_client()

    ticket_text = (
        f"Subject: {ticket['subject']}\n"
        f"Message: {ticket['body']}"
    )

    ticket_context = {
        "subject": ticket["subject"],
        "body": ticket["body"],
        "customer_email": ticket.get(
            "customer_email",
            "Not provided",
        ),
        "order_id": ticket.get("order_id") or "Not provided",
    }

    history: list[Any] = [
        json.dumps(ticket_context, ensure_ascii=False)
    ]

    tools_called: list[str] = []
    tool_rounds = 0

    policy_required = requires_policy_retrieval(ticket_text)
    policy_retrieval_done = False
    policy_evidence_found = False
    retrieved_source_refs: set[str] = set()
    escalation_result = None
    refund_check_result = None
    order_status_result = None

    # Deterministic guardrail: duplicate-payment disputes are always recorded
    # for human review, even if Gemini forgets to request escalation.
    if requires_human_escalation(ticket_text):
        escalation_result = _dispatch_tool(
            "escalate_to_human",
            {"reason": "Duplicate-payment or chargeback dispute requires human review."},
        )
        tools_called.append("escalate_to_human")
        history.append(
            "AUTOMATED ESCALATION RESULT (local record only; no human was notified):\n"
            + json.dumps(escalation_result, ensure_ascii=False)
        )

    while True:

        response = generate_with_retry(
            active_client,
            model=MODEL,
            contents=history,
            config={
                "system_instruction": SYSTEM_PROMPT,
                "tools": [
                    {
                        "function_declarations": FUNCTION_DECLARATIONS
                    }
                ],
                "temperature": 0.2,
            },
        )

        model_parts = _parts(response)

        function_calls = [
            call
            for part in model_parts
            if (
                call := _part_function_call(part)
            ) is not None
        ]

        # -------------------------------------------------
        # NO FUNCTION CALLS: MODEL IS TRYING TO FINISH
        # -------------------------------------------------

        if not function_calls:

            # Guardrail: Gemini cannot finish a policy-related
            # ticket without policy retrieval.
            if policy_required and not policy_retrieval_done:

                print(
                    "\n[GUARDRAIL] Policy retrieval was required "
                    "but Gemini skipped it."
                )

                policy_result = _dispatch_tool(
                    "search_policy_docs",
                    {
                        "query": ticket_text,
                        "top_k": 3,
                    },
                )

                tools_called.append("search_policy_docs")
                policy_retrieval_done = True
                policy_evidence_found = bool(
                    policy_result.get("found")
                    and policy_result.get("results")
                )
                for item in policy_result.get("results", []):
                    if item.get("source") and item.get("chunk_id"):
                        retrieved_source_refs.add(
                            f"{item['source']} ({item['chunk_id']})"
                        )

                # Do not accept Gemini's premature answer.
                # Give it the retrieved evidence and ask it to answer again.
                history.append(
                    "REQUIRED POLICY RETRIEVAL RESULT:\n"
                    + json.dumps(
                        policy_result,
                        ensure_ascii=False,
                        indent=2,
                    )
                    + "\n\nUse this evidence to prepare your final answer. "
                    "If it does not explicitly answer the customer's "
                    "question, say that the policy cannot currently be "
                    "confirmed. Do not cite unrelated policy chunks."
                )

                continue

            # Policy retrieval is complete. Ask for the final answer in a
            # separate call WITHOUT tools, so structured JSON mode is used
            # only for the final response and cannot interfere with tool calls.
            final_response = generate_with_retry(
                active_client,
                model=MODEL,
                contents=history + [
                    "All required tool calls are complete. Produce the final "
                    "customer-support draft now. Return only the required JSON "
                    "object. Do not request or call any more tools."
                ],
                config={
                    "system_instruction": SYSTEM_PROMPT,
                    "temperature": 0.2,
                    "response_mime_type": "application/json",
                    "response_schema": FINAL_RESPONSE_SCHEMA,
                },
            )
            final_text = "\n".join(
                _part_text(part) for part in _parts(final_response)
            ).strip()
            if not final_text:
                final_text = getattr(final_response, "text", "") or ""

            result = _parse_final_answer(final_text, ticket_text)

            # Deterministic business-rule validation: tool results outrank
            # generated wording for order-specific refund/cancellation facts.
            if refund_check_result is not None and not refund_check_result.get("error"):
                order_id = refund_check_result.get("order_id", "the order")
                if refund_check_result.get("eligible") is False:
                    result["draft_reply"] = (
                        f"I checked {order_id}. It is not currently eligible "
                        f"for a refund: {refund_check_result.get('reason', 'eligibility could not be confirmed')}"
                    )
                elif refund_check_result.get("eligible") is True:
                    result["draft_reply"] = (
                        f"I checked {order_id}. The eligibility tool indicates "
                        "that it qualifies for a refund. This is an eligibility "
                        "check only; it does not confirm that a refund has been "
                        "approved, initiated, or issued."
                    )

            # Pending is not proof that processing has not started.
            if (
                order_status_result is not None
                and order_status_result.get("status", "").lower() == "pending"
                and re.search(r"\b(cancel|cancellation)\b", ticket_text, re.IGNORECASE)
            ):
                result["draft_reply"] = (
                    f"I checked {order_status_result.get('order_id', 'your order')}; "
                    "its current status is Pending. Pending alone does not confirm "
                    "whether processing has started, so we cannot confirm that "
                    "the order can be cancelled yet."
                )

            # A model may only cite chunks actually returned by retrieval.
            valid_sources = [
                source for source in result["sources"]
                if source in retrieved_source_refs
            ]
            result["sources"] = valid_sources

            # Remove unsupported source annotations from the reply.
            def keep_valid_citation(match):
                citation = match.group(1).strip()
                normalized = citation.replace(", ", " (")
                if normalized.endswith(")") and normalized in retrieved_source_refs:
                    return match.group(0)
                if citation in retrieved_source_refs:
                    return match.group(0)
                return ""

            result["draft_reply"] = re.sub(
                r"\[Source:\s*(.*?)\]", keep_valid_citation,
                result["draft_reply"], flags=re.IGNORECASE,
            ).strip()

            if policy_required:
                if not policy_evidence_found or not valid_sources:
                    result["draft_reply"] = (
                        "I cannot confirm the applicable policy from the "
                        "available policy documents. Please contact customer "
                        "support to review your question."
                    )
                    result["sources"] = []
                else:
                    existing_citations = {
                        match.group(1).strip().replace(", ", " (").rstrip(")")
                        for match in re.finditer(
                            r"\[Source:\s*(.*?)\]",
                            result["draft_reply"],
                            flags=re.IGNORECASE,
                        )
                    }
                    for source in valid_sources:
                        citation = source.replace(" (", ", ").rstrip(")")
                        normalized_citation = citation.replace(", ", " (")
                        if normalized_citation not in existing_citations:
                            result["draft_reply"] += f" [Source: {citation}]"

            # Never claim that a locally recorded escalation notified a person.
            if escalation_result and "human_notified" in escalation_result:
                if "notified" in result["draft_reply"].lower():
                    result["draft_reply"] = (
                        "I understand this is a duplicate-payment concern. "
                        "Please provide your order ID or the email associated "
                        "with your purchase so the payment details can be checked."
                    )

            return {
                **result,
                "tools_called": tools_called,
                "tool_rounds": tool_rounds,
                "safety_cap_hit": False,
            }

        # -------------------------------------------------
        # SAFETY CAP
        # -------------------------------------------------

        if tool_rounds >= max_tool_rounds:

            warning = (
                f"Safety cap reached: model requested another "
                f"tool round after {max_tool_rounds} rounds. "
                "Stopping this ticket."
            )

            warnings.warn(warning, RuntimeWarning)
            print(f"[WARNING] {warning}")

            return {
                "category": classify_ticket_category(
                    ticket_text
                )["category"],
                "draft_reply": (
                    "This ticket needs human support review "
                    "because automated triage reached its tool-call limit."
                ),
                "sources": [],
                "tools_called": tools_called,
                "tool_rounds": tool_rounds,
                "safety_cap_hit": True,
            }

        # -------------------------------------------------
        # EXECUTE GEMINI'S REQUESTED TOOL CALLS
        # -------------------------------------------------

        tool_rounds += 1

        # Preserve Gemini's function-call message in history.
        history.append(response.candidates[0].content)

        function_response_parts = []

        for call in function_calls:

            name = call.name
            args = dict(call.args or {})

            tools_called.append(name)

            if name == "search_policy_docs":
                policy_retrieval_done = True

            if name == "escalate_to_human" and escalation_result is not None:
                result = escalation_result
            else:
                result = _dispatch_tool(name, args)

            if name == "check_refund_eligibility":
                refund_check_result = result

            if name == "lookup_order_status":
                order_status_result = result

            if name == "search_policy_docs":
                policy_evidence_found = bool(
                    result.get("found")
                    and result.get("results")
                )
                for item in result.get("results", []):
                    if item.get("source") and item.get("chunk_id"):
                        retrieved_source_refs.add(
                            f"{item['source']} ({item['chunk_id']})"
                        )

            if name == "escalate_to_human" and escalation_result is None:
                escalation_result = result

            function_response_parts.append(
                {
                    "function_response": {
                        "name": name,
                        "response": {
                            "result": result
                        },
                    }
                }
            )

        # Send tool results back to Gemini.
        history.append(
            {
                "role": "user",
                "parts": function_response_parts,
            }
        )


# ---------------------------------------------------------
# LOAD AND PROCESS TICKETS
# ---------------------------------------------------------

def load_tickets(
    path: Path = BASE_DIR / "tickets.json",
) -> list[dict[str, Any]]:
    """Load sample support tickets from JSON."""
    with path.open("r", encoding="utf-8") as file:
        return json.load(file)


def main() -> None:
    """Run the agent against all sample tickets."""

    tickets = load_tickets()
    cap_count = 0
    failed_count = 0

    for index, ticket in enumerate(tickets, start=1):

        print("\n" + "=" * 72)

        print(
            f"TICKET {index}/{len(tickets)}: "
            f"{ticket['ticket_id']} — {ticket['subject']}"
        )


        try:
            result = run_agent(ticket)
        except Exception as exc:
            print(f"\n[ERROR] Could not process {ticket['ticket_id']}: {exc}")
            failed_count += 1
            continue

        cap_count += int(result["safety_cap_hit"])

        print(f"Category: {result['category']}")

        print(
            "Tools called: "
            f"{', '.join(result['tools_called']) or 'None'}"
        )

        print(f"Tool-call rounds: {result['tool_rounds']}")

        print(f"Draft reply: {result['draft_reply']}")

        print(f"Policy sources: {result.get('sources', [])}")

        if result["safety_cap_hit"]:
            print("Status: Human review required (safety cap)")

    print("\n" + "=" * 72)

    print(
        f"Finished {len(tickets)} tickets. "
        f"Safety-cap stops: {cap_count}. "
        f"Failed tickets: {failed_count}."
    )

    print(f"Human escalation requests: {escalation_count}")


if __name__ == "__main__":
    main()
